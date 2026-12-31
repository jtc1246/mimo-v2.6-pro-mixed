// 单芯 W4A8 prefill 链压测: k_pf_gu4 -> k_pf_down4, 满 chunk T=4096, 不均匀专家 token 数 (含 mod-16 尾巴)
// 正确性 = 抽样 token 的 y 对拍 f64 参考 (权重按 repack 语义反量化, h 过 f16 与 kernel 对齐) + 跨迭代逐字节确定性
// 用法: pf_test_w4 [iters=10] [dev=0]
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_pf_gu4.h"
#include "aclrtlaunch_k_pf_down4.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "repack_w4.h"

void ck(aclError st, const char* what) {
    if (st != ACL_SUCCESS) {
        std::fprintf(stderr, "❌ %s 失败, aclError=%d\n", what, (int)st);
        std::_Exit(2);
    }
}

uint64_t G_rng = 20261231;
uint64_t rng() {
    uint64_t z = (G_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
double rnd01() { return (rng() >> 11) * (1.0 / 9007199254740992.0); }

uint16_t f2h(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000, e = (u >> 23) & 0xFF, mnt = u & 0x7FFFFF;
    if (e == 0) return (uint16_t)s;
    int ne = (int)e - 127 + 15;
    if (ne <= 0) return (uint16_t)s;
    if (ne >= 31) return (uint16_t)(s | 0x7BFF);
    uint32_t mant = mnt >> 13, rest = mnt & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (mant & 1))) mant++;
    return (uint16_t)(s | ((uint32_t)(ne << 10) + mant));
}
float h2f(uint16_t h) {
    uint32_t sg = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t u;
    if (e == 0) { // 次正规按真实值还原 (xpool 随机数不含, h 过 clamp 后可含; 参考用精确值)
        if (!m) u = sg;
        else {
            int sh = 0;
            while (!(m & 0x400)) { m <<= 1; sh++; }
            u = sg | ((uint32_t)(113 - sh) << 23) | ((m & 0x3FF) << 13);
        }
    } else u = sg | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

const int D = 6144, NE = 8, KS = 48, T = 4096, NEXP = 384, MC = 64;
const int WID[NE] = {192, 128, 192, 192, 128, 192, 128, 192};

struct Mat { std::vector<uint8_t> u4; std::vector<uint16_t> s; int n, k, gsz; };
Mat rand_mat(int n, int k, int gsz) {
    Mat m;
    m.n = n; m.k = k; m.gsz = gsz;
    m.u4.resize((size_t)n * (k / 2));
    m.s.resize((size_t)n * (k / gsz));
    for (auto& v : m.u4) v = (uint8_t)(rng() & 0xFF);
    for (auto& v : m.s) v = f2h((float)(0.002 + 0.004 * rnd01()));
    return m;
}
int nib(const Mat& m, int row, int kk) { return (m.u4[(size_t)row * (m.k / 2) + kk / 2] >> (4 * (kk & 1))) & 0xF; }
double wq(const Mat& m, int row, int kk) { return (double)h2f(RepackW4::clamp_sub(m.s[(size_t)row * (m.k / m.gsz) + kk / m.gsz])) * (nib(m, row, kk) - 8); }

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 10;
    int dev = argc > 2 ? atoi(argv[2]) : 0;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(dev), "SetDevice");
    aclrtStream stream = nullptr;
    ck(aclrtCreateStream(&stream), "CreateStream");
    // 专家与打包 (同 moe_test_w4 布局: blob 内按 ebase 连续)
    std::vector<Mat> gate(NE), up(NE), down(NE);
    uint64_t ebase[NE + 1] = {0};
    for (int e = 0; e < NE; e++) ebase[e + 1] = ebase[e] + RepackW4::exp_bytes4(WID[e]);
    std::vector<uint8_t> blob(ebase[NE]);
    for (int e = 0; e < NE; e++) {
        int w = WID[e], NI = w / 16, u = w / 64;
        gate[e] = rand_mat(w, D, 128);
        up[e] = rand_mat(w, D, 128);
        down[e] = rand_mat(D, w, 64);
        uint8_t* base = blob.data() + ebase[e];
        uint64_t gub = 24 * RepackW4::spb_gu4(NI);
        for (int ni = 0; ni < NI; ni++) {
            RepackW4::pack_w4gu_16rows(D, NI, ni, gate[e].u4.data() + (size_t)ni * 16 * (D / 2), D / 2, gate[e].s.data() + (size_t)ni * 16 * KS, KS, base);
            RepackW4::pack_w4gu_16rows(D, NI, ni, up[e].u4.data() + (size_t)ni * 16 * (D / 2), D / 2, up[e].s.data() + (size_t)ni * 16 * KS, KS, base + gub);
        }
        for (int core = 0; core < 8; core++)
            for (int b = 0; b < 3; b++)
                for (int ni = 0; ni < 16; ni++) {
                    int r0 = core * 768 + b * 256 + ni * 16;
                    RepackW4::pack_w4down_16rows(ni, 0, u, down[e].u4.data() + (size_t)r0 * (w / 2), w / 2, down[e].s.data() + (size_t)r0 * (w / 64), w / 64, base + 2 * gub + ((size_t)core * 3 + b) * u * RepackW4::SPB_DN4);
                }
    }
    // xpool / etab / tix / wrt / hoff / wtab
    std::vector<uint16_t> xpool((size_t)T * D);
    for (auto& v : xpool) v = f2h((float)(rnd01() * 2 - 1));
    int ecnt[NE];
    for (int e = 0; e < NE; e++) ecnt[e] = T - e * 37 - (e & 1) * 11; // 不均匀 + mod-16 尾巴
    std::vector<int32_t> etab(NEXP * 2, 0), tix, hoff(NEXP, 0);
    std::vector<float> wrt;
    for (int e = 0; e < NE; e++) {
        etab[e * 2] = ecnt[e];
        etab[e * 2 + 1] = (int32_t)tix.size();
        for (int t = 0; t < ecnt[e]; t++) { tix.push_back(t); wrt.push_back((float)(0.05 + 0.25 * rnd01())); }
    }
    tix.resize(tix.size() + 8, 0);
    wrt.resize(wrt.size() + 8, 0);
    uint32_t cur = 0;
    for (int e = 0; e < NEXP; e++) {
        hoff[e] = (int32_t)cur;
        int cnt = e < NE ? ecnt[e] : 0;
        for (int m0 = 0; m0 < cnt; m0 += MC) {
            int mc = cnt - m0 < MC ? cnt - m0 : MC;
            cur += (uint32_t)((mc + 15) / 16) * 6144;
        }
    }
    if (cur > (32u << 20)) { std::fprintf(stderr, "❌ hp 预算 %u 超 32MB\n", cur); return 1; }
    std::vector<uint8_t> wtab((size_t)NEXP * 12 + 32, 0);
    for (int e = 0; e < NE; e++) {
        ((int64_t*)wtab.data())[e] = (int64_t)ebase[e];
        ((int32_t*)(wtab.data() + NEXP * 8))[e] = WID[e];
    }
    ((int64_t*)(wtab.data() + NEXP * 12))[0] = (int64_t)1 << 62; // holeb = 不触发
    // 设备缓冲 (布局对齐 npu.h: scr 每核 PF_SCR=942080, hp 32MB, y f32 [T][D], y16 [T][D])
    const uint64_t PF_SCR = 48ull * 4 * 4096 + 64ull * 512 * 4 + 12ull * 4 * 512;
    void *d_w, *d_x, *d_scr, *d_hp, *d_y, *d_y16, *d_et, *d_tix, *d_wrt, *d_hof, *d_wt, *d_flag;
    ck(aclrtMalloc(&d_w, blob.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mW");
    ck(aclrtMalloc(&d_x, xpool.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mX");
    ck(aclrtMalloc(&d_scr, 8 * PF_SCR, ACL_MEM_MALLOC_HUGE_FIRST), "mS");
    ck(aclrtMalloc(&d_hp, 32ull << 20, ACL_MEM_MALLOC_HUGE_FIRST), "mHp");
    ck(aclrtMalloc(&d_y, (uint64_t)T * D * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mY");
    ck(aclrtMalloc(&d_y16, (uint64_t)T * D * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mY16");
    ck(aclrtMalloc(&d_et, etab.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mEt");
    ck(aclrtMalloc(&d_tix, tix.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mTi");
    ck(aclrtMalloc(&d_wrt, wrt.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mWr");
    ck(aclrtMalloc(&d_hof, hoff.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mHo");
    ck(aclrtMalloc(&d_wt, wtab.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mWt");
    ck(aclrtMalloc(&d_flag, 4096, ACL_MEM_MALLOC_HUGE_FIRST), "mF");
    ck(aclrtMemcpy(d_w, blob.size(), blob.data(), blob.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hW");
    ck(aclrtMemcpy(d_x, xpool.size() * 2, xpool.data(), xpool.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hX");
    ck(aclrtMemcpy(d_et, etab.size() * 4, etab.data(), etab.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hEt");
    ck(aclrtMemcpy(d_tix, tix.size() * 4, tix.data(), tix.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hTi");
    ck(aclrtMemcpy(d_wrt, wrt.size() * 4, wrt.data(), wrt.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hWr");
    ck(aclrtMemcpy(d_hof, hoff.size() * 4, hoff.data(), hoff.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hHo");
    ck(aclrtMemcpy(d_wt, wtab.size(), wtab.data(), wtab.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hWt");
    ck(aclrtMemset(d_flag, 4096, 0, 4096), "mF0");
    std::vector<float> y0((size_t)T * D);
    double tsum = 0;
    for (int it = 0; it < iters; it++) {
        auto t0 = std::chrono::steady_clock::now();
        ck(ACLRT_LAUNCH_KERNEL(k_pf_gu4)(8, stream, d_w, d_et, d_hof, d_tix, d_wrt, d_x, d_scr, d_hp, d_wt, 0, T, d_flag, 0, 0), "gu4");
        ck(ACLRT_LAUNCH_KERNEL(k_pf_down4)(8, stream, d_w, d_et, d_hof, d_tix, d_hp, d_y, d_y16, d_wt, 0, T, d_flag, 0, 0), "down4");
        ck(aclrtSynchronizeStream(stream), "sync");
        tsum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> y((size_t)T * D);
        ck(aclrtMemcpy(y.data(), y.size() * 4, d_y, y.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dY");
        if (it == 0) y0 = y;
        else if (memcmp(y0.data(), y.data(), y.size() * 4)) { std::fprintf(stderr, "❌ 迭代 %d 输出与迭代 0 不一致 (非确定性/越界写)\n", it); return 1; }
        std::fprintf(stderr, "\r🔁 迭代 %d/%d", it + 1, iters);
    }
    std::fprintf(stderr, "\n");
    { // 抽样 4 个 token 对拍 f64 参考 (h 过 f16 对齐 kernel 存储)
        int samp[4] = {0, 1777, (int)(ecnt[NE - 1] - 1), T - 1}; // T-1 只被专家 0 命中附近
        double emax = 0, mag = 0;
        for (int si = 0; si < 4; si++) {
            int t = samp[si];
            std::vector<double> yref(D, 0.0);
            for (int e = 0; e < NE; e++) {
                if (t >= ecnt[e]) continue;
                int w = WID[e];
                std::vector<double> h(w);
                for (int r = 0; r < w; r++) {
                    double g = 0, uu = 0;
                    for (int kk = 0; kk < D; kk++) {
                        double xv = h2f(xpool[(size_t)t * D + kk]);
                        g += wq(gate[e], r, kk) * xv;
                        uu += wq(up[e], r, kk) * xv;
                    }
                    double hv = g / (1.0 + std::exp(-g)) * uu * (double)wrt[(size_t)etab[e * 2 + 1] + t]; // tix 顺序 = token 序, 条目下标即 t
                    h[r] = h2f(f2h((float)std::min(std::max(hv, -65504.0), 65504.0))); // 过 f16 (对齐 kernel hp 存储)
                }
                for (int r2 = 0; r2 < D; r2++) {
                    double acc = 0;
                    for (int kk = 0; kk < w; kk++) acc += wq(down[e], r2, kk) * h[kk];
                    yref[r2] += acc;
                }
            }
            for (int r2 = 0; r2 < D; r2++) {
                mag = std::max(mag, std::fabs(yref[r2]));
                emax = std::max(emax, std::fabs((double)y0[(size_t)t * D + r2] - yref[r2]));
            }
        }
        std::printf("📊 抽样 y 对拍: 最大绝对误差 %.3g (参考最大值 %.3g, 相对 %.3g)\n", emax, mag, emax / mag);
        std::printf("⏱️ 平均每链 %.1f ms (%d 次迭代, 全部确定性一致)\n", tsum / iters * 1e3, iters);
        bool ok = emax / mag < 2e-2;
        std::printf(ok ? "✅ 单芯 W4 prefill 链压测通过\n" : "❌ 对拍失败\n");
        std::fflush(stdout);
        std::_Exit(ok ? 0 : 1);
    }
}
