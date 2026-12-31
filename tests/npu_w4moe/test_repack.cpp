// repack_w4.h CPU 单测: 随机 u4+s 源 -> pack -> 按 notes/w4_12chip.md §2 的布局文字独立解包 -> 与直接反量化逐位对比
// 纯 CPU, 无 ACL 依赖: g++ -O2 -o test_repack test_repack.cpp && ./test_repack
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "../../src/repack_w4.h"

using std::vector;

uint64_t G_rng = 0x1234abcd9876ull;
uint32_t rnd() { G_rng = G_rng * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(G_rng >> 33); }

float h2f(uint16_t h) { // fp16 -> f32 (次正规按 0, 与 clamp_sub 语义一致)
    uint32_t sg = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t u = e == 0 ? sg : (sg | ((e + 112) << 23) | (m << 13));
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int G_fail = 0;
void expect(bool ok, const char* what, int a, int b) {
    if (ok) return;
    if (G_fail < 10) fprintf(stderr, "❌ %s 不一致 @(%d,%d)\n", what, a, b);
    G_fail++;
}

void test_gu(int w) { // 本芯 w 行 (NI = w/16), k=6144
    int k = 6144, NI = w / 16;
    vector<uint8_t> u4((uint64_t)w * k / 2);
    vector<uint16_t> s((uint64_t)w * (k / 128));
    for (auto& v : u4) v = (uint8_t)rnd();
    for (auto& v : s) v = (uint16_t)(rnd() & 0x7FFF); // 含次正规/0 样本
    for (int i = 0; i < 50; i++) s[rnd() % s.size()] = (uint16_t)(rnd() & 0x03FF); // 强次正规
    uint64_t spb = RepackW4::spb_gu4(NI);
    vector<uint8_t> dst((uint64_t)(k / 256) * spb);
    for (int ni = 0; ni < NI; ni++)
        RepackW4::pack_w4gu_16rows(k, NI, ni, u4.data() + (uint64_t)ni * 16 * (k / 2), k / 2, s.data() + (uint64_t)ni * 16 * (k / 128), k / 128, dst.data());
    for (int row = 0; row < w; row++)
        for (int kk = 0; kk < k; kk++) { // 独立解包: 布局文字 -> (nib, s) -> w
            int sp = kk / 256, g = (kk % 256) / 128, kg = kk % 128;
            int t = kg / 32, p = (kg % 32) / 16, r = kg % 16, ni = row / 16, n0 = row % 16;
            uint8_t by = dst[(uint64_t)sp * spb + (uint64_t)(t * NI + ni) * 512 + 32 * r + 2 * n0 + p];
            int nib = g == 0 ? (by & 0xF) : (by >> 4);
            uint16_t sv = ((uint16_t*)(dst.data() + (uint64_t)sp * spb + (uint64_t)NI * 4 * 512))[(uint64_t)g * NI * 16 + ni * 16 + n0];
            float wq = h2f(sv) * (float)(nib - 8);
            int nib_ref = (u4[(uint64_t)row * (k / 2) + kk / 2] >> (4 * (kk & 1))) & 0xF;
            float wref = h2f(RepackW4::clamp_sub(s[(uint64_t)row * (k / 128) + kk / 128])) * (float)(nib_ref - 8);
            expect(nib == nib_ref && wq == wref, "gu", row, kk);
        }
    printf("%s gu w=%d (NI=%d)\n", G_fail ? "❌" : "✅", w, NI);
}

void test_down(int w, int col0) { // down 一个 256 行块, 本芯列 [col0, col0+w)
    int kfull = 2048, u = w / 64;
    vector<uint8_t> u4(256ull * kfull / 2);
    vector<uint16_t> s(256ull * (kfull / 64));
    for (auto& v : u4) v = (uint8_t)rnd();
    for (auto& v : s) v = (uint16_t)(rnd() & 0x7FFF);
    for (int i = 0; i < 50; i++) s[rnd() % s.size()] = (uint16_t)(rnd() & 0x03FF);
    vector<uint8_t> dst((uint64_t)u * RepackW4::SPB_DN4);
    for (int ni = 0; ni < 16; ni++)
        RepackW4::pack_w4down_16rows(ni, col0, u, u4.data() + (uint64_t)ni * 16 * (kfull / 2), kfull / 2, s.data() + (uint64_t)ni * 16 * (kfull / 64), kfull / 64, dst.data());
    for (int row = 0; row < 256; row++)
        for (int kk = col0; kk < col0 + w; kk++) {
            int seg = (kk - col0) / 64, kh = (kk - col0) % 64;
            int hi = kh / 32, p = (kh % 32) / 16, r = kh % 16, ni = row / 16, n0 = row % 16;
            uint8_t by = dst[(uint64_t)seg * RepackW4::SPB_DN4 + (uint64_t)ni * 512 + 32 * r + 2 * n0 + p];
            int nib = hi ? (by >> 4) : (by & 0xF);
            uint16_t sv = ((uint16_t*)(dst.data() + (uint64_t)seg * RepackW4::SPB_DN4 + 16 * 512))[ni * 16 + n0];
            float wq = h2f(sv) * (float)(nib - 8);
            int nib_ref = (u4[(uint64_t)row * (kfull / 2) + kk / 2] >> (4 * (kk & 1))) & 0xF;
            float wref = h2f(RepackW4::clamp_sub(s[(uint64_t)row * (kfull / 64) + kk / 64])) * (float)(nib_ref - 8);
            expect(nib == nib_ref && wq == wref, "down", row, kk);
        }
    printf("%s down w=%d col0=%d\n", G_fail ? "❌" : "✅", w, col0);
}

int main() {
    test_gu(192);
    test_gu(128);
    test_down(192, 0);
    test_down(192, 320); // 64 对齐但非 128 对齐的列起点
    test_down(128, 1920);
    if (G_fail) { fprintf(stderr, "❌ 共 %d 处不一致\n", G_fail); return 1; }
    printf("✅ repack_w4 全部通过\n");
    return 0;
}
