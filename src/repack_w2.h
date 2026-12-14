#ifndef MIMO_REPACK_W2_H
#define MIMO_REPACK_W2_H

// mimo_int2_aff_v1 专家 (u2 + s fp16@g128 + b fp16@g32) -> 310P W2A8 affine kernel 布局 (host 侧, 加载期)
// 语义: w = u*s + b (u∈0..3); kernel y_g = (s*sx/4^j)*(C0 - 128*C1) + Σ_j B_j*(sx*Sxj)
//   C0 = mmad(xu, 平面), C1 = mmad(全1向量, 平面) = Σu*4^j (片上现算, 不存 W2 平面 -> 片上严格 2.625 bpw;
//   C0-128*C1 = Σ u*4^j*(xu-128) 整数 |<4M| 在 f32 精确, 比存 f32 W2 的相消路径更准)
// gu 布局 (k=6144, 4 组/sp): 每 sp [4t][NI][512B 包字节] + meta [s fp16 4组*NI*32B][B fp16 4组*4j*NI*32B]
//   包字节 (t*NI+ni)*512 + 32r+2n+p = Σ_j u(组 4sp+j, k=t*32+p*16+r) << 2j
// down 布局 (每芯 k 切片 256 = 2 组, 半组 64k mmad): 每 sp(=专家) 每块 [2t][NI][512B] + meta [s 2组][B 2组*4j]
//   包字节 平面 j = (组 j/2, 半 j%2), 字节 (t*NI+ni)*512 + 32r+2n+p = Σ_j u(组 gi=j/2, k = gi*128 + (j%2)*64 + t*32+p*16+r) << 2j
// s/b fp16 次正规钳 0 (设备向量 Cast 会 flush, host 钳死保证一致; |w| < 6e-5 可忽略)
#include <cstdint>
#include <cstring>

namespace {
namespace RepackW2 {

inline float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t u;
    if (e == 0) u = s; // 次正规按 0 (与钳 0 一致)
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline uint16_t clamp_sub(uint16_t h) { return (h & 0x7C00) == 0 ? (uint16_t)0 : h; } // 次正规/0 -> +0

inline int crumb(const uint8_t* u2row, int kk) { return (u2row[kk >> 2] >> (2 * (kk & 3))) & 3; } // 低位在前

// gu: 16 行 (块内组号 ni) 写入 w2 布局块 dst (覆盖全部 SP 个 sp); 行数据直接取 checkpoint 字节
// u2 [16][k/4], s [16][k/128] fp16, b [16][k/32] fp16 (调用方已指向 16 行切片, 行距即张量行距)
inline void pack_w2gu_16rows(int k, int NI, int ni, const uint8_t* u2, uint64_t u2_rb, const uint16_t* s, uint64_t s_rw, const uint16_t* b, uint64_t b_rw, uint8_t* dst) {
    int KS = k / 128, SP = KS / 4, nfr = 4 * NI;
    uint64_t spb = (uint64_t)nfr * 512 + (uint64_t)NI * 640;
    for (int sp = 0; sp < SP; sp++) {
        uint8_t* pk = dst + (uint64_t)sp * spb;
        for (int t = 0; t < 4; t++)
            for (int r = 0; r < 16; r++)
                for (int n0 = 0; n0 < 16; n0++) {
                    const uint8_t* ur = u2 + (uint64_t)n0 * u2_rb;
                    int kk = 4 * sp * 128 + t * 32 + r; // p=0; p=1 为 +16
                    pk[(uint64_t)(t * NI + ni) * 512 + 32 * r + 2 * n0] = (uint8_t)(crumb(ur, kk) | crumb(ur, kk + 128) << 2 | crumb(ur, kk + 256) << 4 | crumb(ur, kk + 384) << 6);
                    pk[(uint64_t)(t * NI + ni) * 512 + 32 * r + 2 * n0 + 1] = (uint8_t)(crumb(ur, kk + 16) | crumb(ur, kk + 144) << 2 | crumb(ur, kk + 272) << 4 | crumb(ur, kk + 400) << 6);
                }
        uint16_t* mt = (uint16_t*)(pk + (uint64_t)nfr * 512);
        uint16_t* mb = (uint16_t*)(pk + (uint64_t)nfr * 512 + (uint64_t)NI * 128);
        for (int gi = 0; gi < 4; gi++)
            for (int n0 = 0; n0 < 16; n0++) {
                int g = 4 * sp + gi;
                mt[(uint64_t)gi * NI * 16 + ni * 16 + n0] = clamp_sub(s[(uint64_t)n0 * s_rw + g]);
                for (int j = 0; j < 4; j++) mb[(uint64_t)gi * 4 * NI * 16 + (uint64_t)j * NI * 16 + ni * 16 + n0] = clamp_sub(b[(uint64_t)n0 * b_rw + g * 4 + j]);
            }
    }
}

// down: 16 行写入半组布局块 dst (单 sp = 本芯 256 k 切片, 2 组 x 2 半); col0 = 本芯列起点 (c*256)
inline void pack_w2down_16rows(int NI, int ni, int col0, const uint8_t* u2, uint64_t u2_rb, const uint16_t* s, uint64_t s_rw, const uint16_t* b, uint64_t b_rw, uint8_t* dst) {
    int nfr = 2 * NI;
    for (int t = 0; t < 2; t++)
        for (int r = 0; r < 16; r++)
            for (int n0 = 0; n0 < 16; n0++)
                for (int p = 0; p < 2; p++) {
                    const uint8_t* ur = u2 + (uint64_t)n0 * u2_rb;
                    int kh = t * 32 + p * 16 + r; // 半组内 k (0..63)
                    dst[(uint64_t)(t * NI + ni) * 512 + 32 * r + 2 * n0 + p] =
                        (uint8_t)(crumb(ur, col0 + kh) | crumb(ur, col0 + 64 + kh) << 2 | crumb(ur, col0 + 128 + kh) << 4 | crumb(ur, col0 + 192 + kh) << 6);
                }
    uint16_t* mt = (uint16_t*)(dst + (uint64_t)nfr * 512);
    uint16_t* mb = (uint16_t*)(dst + (uint64_t)nfr * 512 + (uint64_t)NI * 64);
    for (int gi = 0; gi < 2; gi++)
        for (int n0 = 0; n0 < 16; n0++) {
            int gcol = col0 + gi * 128; // 本组全局列起点
            mt[(uint64_t)gi * NI * 16 + ni * 16 + n0] = clamp_sub(s[(uint64_t)n0 * s_rw + gcol / 128]);
            for (int j = 0; j < 4; j++) mb[(uint64_t)gi * 4 * NI * 16 + (uint64_t)j * NI * 16 + ni * 16 + n0] = clamp_sub(b[(uint64_t)n0 * b_rw + gcol / 32 + j]);
        }
}

} // namespace RepackW2
} // namespace

#endif
