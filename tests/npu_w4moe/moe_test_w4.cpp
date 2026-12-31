// 单芯 W4A8 对称专家链单测: k_gemm_w4gu2 (8 核各一专家, 列宽 192/128 混合) -> k_gemm_w4sp (down 64 段组合 gemv)
// 随机专家 (checkpoint u4+s 字节格式) + 随机 x; gu y / down y 对拍 f64 参考; hrep/haux 与 host 复算对比
// 用法: moe_test_w4 [iters]
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_gemm_w4gu2.h"
#include "aclrtlaunch_k_gemm_w4sp.h"
#include "repack_w4.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
    uint32_t u = e == 0 ? sg : (sg | ((e + 112) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

const int D = 6144, NE = 8, KS = 48;
const int WID[NE] = {192, 128, 192, 192, 128, 192, 128, 192}; // 混合列宽 (Σ/64 = 21 槽)

struct Mat { std::vector<uint8_t> u4; std::vector<uint16_t> s; int n, k, gsz; };

Mat rand_mat(int n, int k, int gsz) { // gsz = scale 组大小 (gu 128 / down 64)
    Mat m;
    m.n = n; m.k = k; m.gsz = gsz;
    m.u4.resize((size_t)n * (k / 2));
    m.s.resize((size_t)n * (k / gsz));
    for (auto& v : m.u4) v = (uint8_t)(rng() & 0xFF);
    for (auto& v : m.s) v = f2h((float)(0.002 + 0.004 * rnd01()));
    return m;
}
int nib(const Mat& m, int row, int kk) { return (m.u4[(size_t)row * (m.k / 2) + kk / 2] >> (4 * (kk & 1))) & 0xF; }
float sv(const Mat& m, int row, int kk) { return h2f(RepackW4::clamp_sub(m.s[(size_t)row * (m.k / m.gsz) + kk / m.gsz])); }

// 参考: 一行 W4 对称点积 (kernel 算术 f64 镜像, 按激活组粒度 agsz (gu 128 / down 64) 累加)
double ref_row(const Mat& m, int row, const uint8_t* xu, const float* sx, int agsz) {
    double acc = 0;
    for (int g = 0; g < m.k / agsz; g++) {
        int64_t c = 0, q = 0;
        for (int i = 0; i < agsz; i++) {
            c += (int64_t)nib(m, row, g * agsz + i) * ((int)xu[g * agsz + i] - 128);
            q += (int)xu[g * agsz + i] - 128;
        }
        // 组内 scale 恒定 (gu: agsz=gsz=128; down: agsz=gsz=64)
        double s = sv(m, row, g * agsz);
        acc += s * (double)sx[g] * (double)c - 8.0 * s * (double)sx[g] * (double)q;
    }
    return acc;
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 0;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    aclrtStream stream = nullptr;
    ck(aclrtCreateStream(&stream), "CreateStream");
    // 随机专家 + 打包 (gu: w 行 x 6144, s g128; down: 6144 x w 切片, s g64, 切片内 col0=0)
    std::vector<Mat> gate(NE), up(NE), down(NE);
    uint64_t ebytes[NE], ebase[NE + 1] = {0};
    int sbase[NE + 1] = {0};
    for (int e = 0; e < NE; e++) {
        ebytes[e] = RepackW4::exp_bytes4(WID[e]);
        ebase[e + 1] = ebase[e] + ebytes[e];
        sbase[e + 1] = sbase[e] + WID[e] / 64;
    }
    std::vector<uint8_t> blob(ebase[NE]);
    for (int e = 0; e < NE; e++) {
        int w = WID[e], NI = w / 16, u = w / 64;
        gate[e] = rand_mat(w, D, 128);
        up[e] = rand_mat(w, D, 128);
        down[e] = rand_mat(D, w, 64);
        uint8_t* base = blob.data() + ebase[e];
        uint64_t gub = 24 * RepackW4::spb_gu4(NI);
        for (int ni = 0; ni < NI; ni++) {
            const Mat& g = gate[e];
            RepackW4::pack_w4gu_16rows(D, NI, ni, g.u4.data() + (size_t)ni * 16 * (D / 2), D / 2, g.s.data() + (size_t)ni * 16 * KS, KS, base);
            const Mat& p = up[e];
            RepackW4::pack_w4gu_16rows(D, NI, ni, p.u4.data() + (size_t)ni * 16 * (D / 2), D / 2, p.s.data() + (size_t)ni * 16 * KS, KS, base + gub);
        }
        for (int core = 0; core < 8; core++)
            for (int b = 0; b < 3; b++)
                for (int ni = 0; ni < 16; ni++) {
                    int r0 = core * 768 + b * 256 + ni * 16;
                    const Mat& d = down[e];
                    RepackW4::pack_w4down_16rows(ni, 0, u, d.u4.data() + (size_t)r0 * (w / 2), w / 2, d.s.data() + (size_t)r0 * (w / 64), w / 64, base + 2 * gub + ((size_t)core * 3 + b) * u * RepackW4::SPB_DN4);
                }
    }
    // x 量化 (与引擎 CPU qx8 同语义) + xrep + 5 平面 xaux
    std::vector<float> x(D);
    for (auto& v : x) v = (float)(rnd01() * 4 - 2);
    std::vector<uint8_t> xu(D);
    std::vector<float> sx(KS);
    int Sxj[KS][4] = {};
    for (int g = 0; g < KS; g++) {
        float amax = 1e-30f;
        for (int i = 0; i < 128; i++) amax = std::max(amax, std::fabs(x[g * 128 + i]));
        sx[g] = amax * (1.0f / 127.0f);
        float inv = 127.0f / amax;
        for (int i = 0; i < 128; i++) {
            int qv = (int)lrintf(x[g * 128 + i] * inv);
            xu[g * 128 + i] = (uint8_t)(qv + 128);
            Sxj[g][i / 32] += qv;
        }
    }
    std::vector<uint8_t> xrep(D + 1024, 0);
    std::memcpy(xrep.data(), xu.data(), D);
    std::memset(&xrep[D], 1, 768);
    std::vector<float> xaux((size_t)5 * KS * 8);
    for (int g = 0; g < KS; g++)
        for (int d2 = 0; d2 < 8; d2++) {
            xaux[(size_t)g * 8 + d2] = sx[g];
            for (int j = 0; j < 4; j++) xaux[(size_t)(1 + j) * KS * 8 + g * 8 + d2] = sx[g] * (float)Sxj[g][j];
        }
    float wv[NE];
    for (int e = 0; e < NE; e++) wv[e] = (float)(0.05 + 0.25 * rnd01());
    int64_t tblg[NE], tbld[NE];
    int32_t wid32[NE];
    for (int e = 0; e < NE; e++) {
        tblg[e] = (int64_t)ebase[e];
        tbld[e] = (int64_t)(ebase[e] + RepackW4::gu_bytes4(WID[e]));
        wid32[e] = WID[e];
    }
    int S = sbase[NE]; // 总槽数 (21)
    // 设备缓冲
    void *d_w, *d_x, *d_a, *d_y, *d_wv, *d_hall, *d_hrep, *d_haux, *d_tblg, *d_tbld, *d_wid, *d_dy, *d_flag;
    ck(aclrtMalloc(&d_w, blob.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mW");
    ck(aclrtMalloc(&d_x, xrep.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mX");
    ck(aclrtMalloc(&d_a, xaux.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mA");
    ck(aclrtMalloc(&d_y, (size_t)NE * 512 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mY");
    ck(aclrtMalloc(&d_wv, 32, ACL_MEM_MALLOC_HUGE_FIRST), "mWv");
    ck(aclrtMalloc(&d_hall, 2048 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mH");
    ck(aclrtMalloc(&d_hrep, 32 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), "mHr");
    ck(aclrtMalloc(&d_haux, 3 * 24 * 8 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mHa");
    ck(aclrtMalloc(&d_tblg, 64, ACL_MEM_MALLOC_HUGE_FIRST), "mTg");
    ck(aclrtMalloc(&d_tbld, 64, ACL_MEM_MALLOC_HUGE_FIRST), "mTd");
    ck(aclrtMalloc(&d_wid, 32, ACL_MEM_MALLOC_HUGE_FIRST), "mWi");
    ck(aclrtMalloc(&d_dy, (size_t)D * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mDy");
    ck(aclrtMalloc(&d_flag, 4096, ACL_MEM_MALLOC_HUGE_FIRST), "mF");
    ck(aclrtMemcpy(d_w, blob.size(), blob.data(), blob.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hW");
    ck(aclrtMemcpy(d_x, xrep.size(), xrep.data(), xrep.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hX");
    ck(aclrtMemcpy(d_a, xaux.size() * 4, xaux.data(), xaux.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hA");
    ck(aclrtMemcpy(d_wv, 32, wv, 32, ACL_MEMCPY_HOST_TO_DEVICE), "hWv");
    ck(aclrtMemcpy(d_tblg, 64, tblg, 64, ACL_MEMCPY_HOST_TO_DEVICE), "hTg");
    ck(aclrtMemcpy(d_tbld, 64, tbld, 64, ACL_MEMCPY_HOST_TO_DEVICE), "hTd");
    ck(aclrtMemcpy(d_wid, 32, wid32, 32, ACL_MEMCPY_HOST_TO_DEVICE), "hWi");
    ck(aclrtMemset(d_flag, 4096, 0, 4096), "mF0");
    {
        std::vector<uint8_t> hr(32 * 1024, 0);
        for (int f = 0; f < 64; f++) std::memset(&hr[(size_t)f * 512 + 32], 1, 32); // 每 fractal 行1 全 1
        ck(aclrtMemcpy(d_hrep, hr.size(), hr.data(), hr.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hrep ones");
    }
    // 运行链
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4gu2)(8, stream, d_w, d_tblg, d_wid, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, D, d_flag, 0, 0), "gu");
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4sp)(8, stream, d_w, d_tbld, d_wid, d_hrep, d_haux, d_dy, D, d_flag, 0, 0), "sp");
    ck(aclrtSynchronizeStream(stream), "sync");
    std::vector<float> y((size_t)NE * 512), hall(2048), haux(3 * 24 * 8), dy(D);
    std::vector<uint8_t> hrep(32 * 1024);
    ck(aclrtMemcpy(y.data(), y.size() * 4, d_y, y.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dY");
    ck(aclrtMemcpy(hall.data(), 2048 * 4, d_hall, 2048 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dH");
    ck(aclrtMemcpy(hrep.data(), hrep.size(), d_hrep, hrep.size(), ACL_MEMCPY_DEVICE_TO_HOST), "dHr");
    ck(aclrtMemcpy(haux.data(), haux.size() * 4, d_haux, haux.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dHa");
    ck(aclrtMemcpy(dy.data(), D * 4, d_dy, D * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dDy");
    // ① gu y 对拍 (调试布局 [8][512]: gate @0..w, up @256..256+w)
    double gmag = 0, gerr = 0;
    for (int e = 0; e < NE; e++)
        for (int r = 0; r < 2 * WID[e]; r++) {
            const Mat& m = r < WID[e] ? gate[e] : up[e];
            double ref = ref_row(m, r < WID[e] ? r : r - WID[e], xu.data(), sx.data(), 128);
            double got = y[(size_t)e * 512 + (r < WID[e] ? r : 256 + r - WID[e])];
            gmag = std::max(gmag, std::fabs(ref));
            gerr = std::max(gerr, std::fabs(got - ref));
        }
    std::printf("📊 gu: 最大绝对误差 %.3g (参考最大值 %.3g, 相对 %.3g)\n", gerr, gmag, gerr / gmag);
    // ② hall vs host silu; ③ hrep/haux 从 hall 复算 (per-64 量化)
    double hmag = 0, herr = 0;
    std::vector<double> href(2048);
    for (int e = 0; e < NE; e++)
        for (int r = 0; r < WID[e]; r++) {
            double g = y[(size_t)e * 512 + r], u = y[(size_t)e * 512 + 256 + r];
            href[(size_t)sbase[e] * 64 + r] = g / (1.0 + std::exp(-g)) * u * wv[e];
            hmag = std::max(hmag, std::fabs(href[(size_t)sbase[e] * 64 + r]));
            herr = std::max(herr, std::fabs((double)hall[(size_t)sbase[e] * 64 + r] - href[(size_t)sbase[e] * 64 + r]));
        }
    std::printf("📊 hall vs host silu: 最大绝对误差 %.3g (max %.3g, 相对 %.3g)\n", herr, hmag, herr / hmag);
    int hrep_bad = 0;
    double haux_err = 0;
    std::vector<uint8_t> hu((size_t)S * 64);
    std::vector<float> sx2(S);
    int Sq[24][2] = {};
    for (int sl = 0; sl < S; sl++) { // host 从 hall 复算 per-64 量化 (f32 语义与 kernel 一致)
        float amax = 1e-30f;
        for (int i = 0; i < 64; i++) amax = std::max(amax, std::fabs(hall[sl * 64 + i]));
        sx2[sl] = amax * (1.0f / 127.0f);
        float inv = 127.0f / amax;
        for (int i = 0; i < 64; i++) {
            int qv = (int)lrintf(hall[sl * 64 + i] * inv);
            hu[(size_t)sl * 64 + i] = (uint8_t)(qv + 128);
            Sq[sl][i / 32] += qv;
        }
    }
    for (int sl = 0; sl < S; sl++) {
        for (int i = 0; i < 64; i++) hrep_bad += hrep[(size_t)sl * 1024 + (i / 32) * 512 + (i % 32)] != hu[(size_t)sl * 64 + i];
        double expv[3] = {sx2[sl], -8.0 * sx2[sl] * Sq[sl][0], -8.0 * sx2[sl] * Sq[sl][1]};
        for (int pl = 0; pl < 3; pl++) {
            double got = haux[(size_t)pl * 24 * 8 + sl * 8];
            double scale = std::max(std::fabs(expv[pl]), (double)sx2[sl] * 512);
            haux_err = std::max(haux_err, std::fabs(got - expv[pl]) / scale);
        }
    }
    std::printf("📊 hrep 坏字节 %d / %d, haux 最大相对差 %.3g\n", hrep_bad, S * 64, haux_err);
    // ④ down y 对拍 (从 kernel 的 hu/sx2, 激活组粒度 64)
    double dmag = 0, derr = 0;
    for (int r = 0; r < D; r++) {
        double ref = 0;
        for (int e = 0; e < NE; e++) ref += ref_row(down[e], r, hu.data() + (size_t)sbase[e] * 64, sx2.data() + sbase[e], 64);
        dmag = std::max(dmag, std::fabs(ref));
        derr = std::max(derr, std::fabs((double)dy[r] - ref));
    }
    std::printf("📊 down: 最大绝对误差 %.3g (参考最大值 %.3g, 相对 %.3g)\n", derr, dmag, derr / dmag);
    bool ok = gerr / gmag < 1e-4 && hrep_bad == 0 && haux_err < 1e-5 && derr / dmag < 1e-4;
    if (iters > 0) { // 带宽: 4 份 blob 轮换防缓存
        void* d_ws[4] = {d_w};
        for (int c = 1; c < 4; c++) {
            ck(aclrtMalloc(&d_ws[c], blob.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mWc");
            ck(aclrtMemcpy(d_ws[c], blob.size(), blob.data(), blob.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hWc");
        }
        for (int i = 0; i < 4; i++) {
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4gu2)(8, stream, d_ws[i & 3], d_tblg, d_wid, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, D, d_flag, 0, 0), "warm g");
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4sp)(8, stream, d_ws[i & 3], d_tbld, d_wid, d_hrep, d_haux, d_dy, D, d_flag, 0, 0), "warm s");
        }
        ck(aclrtSynchronizeStream(stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) {
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4gu2)(8, stream, d_ws[i & 3], d_tblg, d_wid, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, D, d_flag, 0, 0), "g");
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4sp)(8, stream, d_ws[i & 3], d_tbld, d_wid, d_hrep, d_haux, d_dy, D, d_flag, 0, 0), "s");
        }
        ck(aclrtSynchronizeStream(stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4gu2)(8, stream, d_ws[i & 3], d_tblg, d_wid, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, D, d_flag, 0, 0), "g2");
        ck(aclrtSynchronizeStream(stream), "sync");
        double dtg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / iters;
        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4sp)(8, stream, d_ws[i & 3], d_tbld, d_wid, d_hrep, d_haux, d_dy, D, d_flag, 0, 0), "s2");
        ck(aclrtSynchronizeStream(stream), "sync");
        double dtd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / iters;
        std::printf("⏱️ 整链 %.1f µs (gu %.1f + down %.1f), 权重 %.2f MB -> %.1f GB/s\n", dt * 1e6, dtg * 1e6, dtd * 1e6, (double)blob.size() / 1e6, (double)blob.size() / dt / 1e9);
    }
    std::printf(ok ? "✅ 单芯 W4A8 专家链对拍通过\n" : "❌ 对拍失败\n");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
}
