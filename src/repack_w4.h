#ifndef MIMO_REPACK_W4_H
#define MIMO_REPACK_W4_H

// mimo_int4_g128_v3 专家 (u4 对称, gate/up s fp16@g128, down s fp16@g64) -> 310P W4A8 kernel 布局 (host 侧, 加载期)
// 语义: w = s*(nib-8), nib∈0..15 (源字节低 nibble 在前); 布局与公式见 notes/w4_12chip.md §2
// gu (k=6144): sp = 相邻两组 (2x128k), SP=24, NI = 本芯行数/16 ∈ {8,12}
//   每 sp [4t][NI][512B] + meta [s fp16 [2组][NI][16行]]; 包字节 (t*NI+ni)*512+32r+2n+p = lo:nib(组2sp, k=t*32+p*16+r) | hi:nib(组2sp+1, 同k)<<4
// down (k = 本芯列宽 w, 64 段 solo 自配对): 每段每块 (256行) [NI=16][512B] + meta [s64 fp16 [NI][16行]]
//   包字节 ni*512+32r+2n+p = lo:nib(段内 k=p*16+r) | hi:nib(段内 k=32+p*16+r)<<4
// s fp16 次正规钳 0 (设备向量 Cast 会 flush, host 钳死保证一致)
#include <cstdint>
#include <cstring>

namespace {
namespace RepackW4 {

const uint64_t SPB_DN4 = 16 * 512 + 512; // 8704
inline uint64_t spb_gu4(int NI) { return (uint64_t)NI * 4 * 512 + (uint64_t)NI * 64; } // NI=12: 25344, NI=8: 16896
inline uint64_t gu_bytes4(int w) { return 2 * 24 * spb_gu4(w / 16); } // 1216512 / 811008
inline uint64_t dn_bytes4(int w) { return 24ull * (w / 64) * SPB_DN4; } // 626688 / 417792
inline uint64_t exp_bytes4(int w) { return gu_bytes4(w) + dn_bytes4(w); } // 1843200 / 1228800

inline uint16_t clamp_sub(uint16_t h) { return (h & 0x7C00) == 0 ? (uint16_t)0 : h; } // 次正规/0 -> +0

inline int nib4(const uint8_t* u4row, int kk) { return (u4row[kk >> 1] >> (4 * (kk & 1))) & 0xF; } // 低 nibble 在前

// gu: 16 行 (块内组号 ni) 写入 w4 布局块 dst (覆盖全部 SP=k/256 个 sp)
// u4 [16][k/2] (行距 u4_rb 字节), s [16][k/128] fp16 (行距 s_rw 元素); NI = 本芯行数/16
inline void pack_w4gu_16rows(int k, int NI, int ni, const uint8_t* u4, uint64_t u4_rb, const uint16_t* s, uint64_t s_rw, uint8_t* dst) {
    int SP = k / 256;
    uint64_t spb = spb_gu4(NI), nfrb = (uint64_t)NI * 4 * 512;
    for (int sp = 0; sp < SP; sp++) {
        uint8_t* pk = dst + (uint64_t)sp * spb;
        for (int t = 0; t < 4; t++)
            for (int r = 0; r < 16; r++)
                for (int n0 = 0; n0 < 16; n0++) {
                    const uint8_t* ur = u4 + (uint64_t)n0 * u4_rb;
                    int kk = sp * 256 + t * 32 + r; // p=0; p=1 为 +16
                    pk[(uint64_t)(t * NI + ni) * 512 + 32 * r + 2 * n0] = (uint8_t)(nib4(ur, kk) | nib4(ur, kk + 128) << 4);
                    pk[(uint64_t)(t * NI + ni) * 512 + 32 * r + 2 * n0 + 1] = (uint8_t)(nib4(ur, kk + 16) | nib4(ur, kk + 144) << 4);
                }
        uint16_t* mt = (uint16_t*)(pk + nfrb);
        for (int gi = 0; gi < 2; gi++)
            for (int n0 = 0; n0 < 16; n0++) mt[(uint64_t)gi * NI * 16 + ni * 16 + n0] = clamp_sub(s[(uint64_t)n0 * s_rw + 2 * sp + gi]);
    }
}

// down: 16 行 (块内组号 ni) 写入本块全部 u 个段 sp; col0 = 本芯列起点 (64 整倍数), u = 列宽/64
// u4 [16][2048/2] (行距 u4_rb), s64 [16][2048/64] fp16 (行距 s_rw 元素); dst = 本块基址 (块 = u*SPB_DN4)
inline void pack_w4down_16rows(int ni, int col0, int u, const uint8_t* u4, uint64_t u4_rb, const uint16_t* s64, uint64_t s_rw, uint8_t* dst) {
    for (int seg = 0; seg < u; seg++) {
        uint8_t* pk = dst + (uint64_t)seg * SPB_DN4;
        for (int r = 0; r < 16; r++)
            for (int n0 = 0; n0 < 16; n0++)
                for (int p = 0; p < 2; p++) {
                    const uint8_t* ur = u4 + (uint64_t)n0 * u4_rb;
                    int kh = col0 + seg * 64 + p * 16 + r;
                    pk[(uint64_t)ni * 512 + 32 * r + 2 * n0 + p] = (uint8_t)(nib4(ur, kh) | nib4(ur, kh + 32) << 4);
                }
        uint16_t* mt = (uint16_t*)(pk + 16 * 512);
        for (int n0 = 0; n0 < 16; n0++) mt[ni * 16 + n0] = clamp_sub(s64[(uint64_t)n0 * s_rw + (col0 + seg * 64) / 64]);
    }
}

} // namespace RepackW4
} // namespace

#endif
