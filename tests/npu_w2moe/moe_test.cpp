// 单芯 W2A8 affine 专家链单测: k_gemm_w2gu2 (8 核各一专家, 融合 silu+qx8 尾部) -> k_gemm_w2sp (down 组合 gemv)
// 随机专家 (checkpoint 字节格式) + 随机 x; gu y 与 down y 对拍 f64 参考; hrep 与 host 复算逐字节一致; haux 对拍
// 用法: moe_test [iters]
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_gemm_w2gu2.h"
#include "aclrtlaunch_k_gemm_w2sp.h"
#include "repack_w2.h"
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

uint64_t G_rng = 20261214;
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

const int D = 6144, FFE = 2048, NE = 8, ROWS = 256, KS = 48;
const uint64_t SPB_GU = 43008, GU_BLK = 12 * SPB_GU, EXP_GU = 2 * GU_BLK; // 516096 / 1032192
const uint64_t SPB_DN = 21504, EXP_DN = 8 * 3 * SPB_DN, EXP_B = EXP_GU + EXP_DN; // 516096 / 1548288 = 2.625 bpw

struct Mat { std::vector<uint8_t> u2; std::vector<uint16_t> s, b; int n, k; };

Mat rand_mat(int n, int k) {
    Mat m;
    m.n = n; m.k = k;
    m.u2.resize((size_t)n * (k / 4));
    m.s.resize((size_t)n * (k / 128));
    m.b.resize((size_t)n * (k / 32));
    for (auto& v : m.u2) v = (uint8_t)(rng() & 0xFF);
    for (auto& v : m.s) v = f2h((float)(0.002 + 0.004 * rnd01()));
    for (auto& v : m.b) v = f2h((float)(0.004 * (rnd01() - 0.5)));
    return m;
}

// 参考: 一行 w2 affine 点积 (kernel 算术的 f64 镜像: C0-128*C1 = Σ u*(xu-128) 整数精确)
double ref_row(const Mat& m, int row, const uint8_t* xu, const float* sx, const int (*Sxj)[4], int col0, int kk) {
    double acc = 0;
    const uint8_t* ur = m.u2.data() + (size_t)row * (m.k / 4);
    for (int g = 0; g < kk / 128; g++) {
        int gc = (col0 + g * 128) / 128;
        float sv = RepackW2::h2f(RepackW2::clamp_sub(m.s[(size_t)row * (m.k / 128) + gc]));
        int64_t c = 0;
        for (int i = 0; i < 128; i++) c += (int64_t)RepackW2::crumb(ur, col0 + g * 128 + i) * ((int)xu[g * 128 + i] - 128);
        acc += (double)sv * sx[g] * (double)c;
        for (int j = 0; j < 4; j++) {
            uint16_t bh = RepackW2::clamp_sub(m.b[(size_t)row * (m.k / 32) + (col0 + g * 128) / 32 + j]);
            acc += (double)RepackW2::h2f(bh) * ((double)sx[g] * Sxj[g][j]);
        }
    }
    return acc;
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 0;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    aclrtStream stream = nullptr;
    ck(aclrtCreateStream(&stream), "CreateStream");
    // 随机专家 + 打包
    std::vector<Mat> gate(NE), up(NE), down(NE);
    std::vector<uint8_t> blob((size_t)NE * EXP_B);
    for (int e = 0; e < NE; e++) {
        gate[e] = rand_mat(ROWS, D);
        up[e] = rand_mat(ROWS, D);
        down[e] = rand_mat(D, 256); // 本芯 k 切片直接生成 256 宽
        uint8_t* base = blob.data() + (size_t)e * EXP_B;
        for (int ni = 0; ni < 16; ni++) {
            const Mat& g = gate[e];
            RepackW2::pack_w2gu_16rows(D, 16, ni, g.u2.data() + (size_t)ni * 16 * (D / 4), D / 4, g.s.data() + (size_t)ni * 16 * KS, KS, g.b.data() + (size_t)ni * 16 * (D / 32), D / 32, base);
            const Mat& u = up[e];
            RepackW2::pack_w2gu_16rows(D, 16, ni, u.u2.data() + (size_t)ni * 16 * (D / 4), D / 4, u.s.data() + (size_t)ni * 16 * KS, KS, u.b.data() + (size_t)ni * 16 * (D / 32), D / 32, base + GU_BLK);
        }
        for (int core = 0; core < 8; core++)
            for (int b = 0; b < 3; b++)
                for (int ni = 0; ni < 16; ni++) {
                    int r0 = core * 768 + b * 256 + ni * 16;
                    const Mat& d = down[e];
                    RepackW2::pack_w2down_16rows(16, ni, 0, d.u2.data() + (size_t)r0 * 64, 64, d.s.data() + (size_t)r0 * 2, 2, d.b.data() + (size_t)r0 * 8, 8, base + EXP_GU + ((size_t)core * 3 + b) * SPB_DN);
                }
    }
    // x 量化 (与引擎 CPU qx8 同语义) + xrep + 6 平面 xaux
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
    std::memcpy(xrep.data(), xu.data(), D); // 紧凑 [KS][128B]
    std::memset(&xrep[D], 1, 768); // 全 1 区 (m=2 行1 散射源)
    std::vector<float> xaux((size_t)5 * KS * 8);
    for (int g = 0; g < KS; g++)
        for (int d2 = 0; d2 < 8; d2++) {
            xaux[(size_t)g * 8 + d2] = sx[g];
            for (int j = 0; j < 4; j++) xaux[(size_t)(1 + j) * KS * 8 + g * 8 + d2] = sx[g] * (float)Sxj[g][j];
        }
    float wv[NE];
    for (int e = 0; e < NE; e++) wv[e] = (float)(0.05 + 0.25 * rnd01());
    int64_t tblg[NE], tbld[NE];
    for (int e = 0; e < NE; e++) { tblg[e] = (int64_t)((uint64_t)e * EXP_B); tbld[e] = (int64_t)((uint64_t)e * EXP_B + EXP_GU); }
    // 设备缓冲
    void *d_w, *d_x, *d_a, *d_y, *d_wv, *d_hall, *d_hrep, *d_haux, *d_tblg, *d_tbld, *d_dy, *d_flag;
    ck(aclrtMalloc(&d_w, blob.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mW");
    ck(aclrtMalloc(&d_x, xrep.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mX");
    ck(aclrtMalloc(&d_a, xaux.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mA");
    ck(aclrtMalloc(&d_y, (size_t)NE * 512 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mY");
    ck(aclrtMalloc(&d_wv, 32, ACL_MEM_MALLOC_HUGE_FIRST), "mWv");
    ck(aclrtMalloc(&d_hall, 2048 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mH");
    ck(aclrtMalloc(&d_hrep, 32 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), "mHr");
    ck(aclrtMalloc(&d_haux, 5 * 16 * 8 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mHa");
    ck(aclrtMalloc(&d_tblg, 64, ACL_MEM_MALLOC_HUGE_FIRST), "mTg");
    ck(aclrtMalloc(&d_tbld, 64, ACL_MEM_MALLOC_HUGE_FIRST), "mTd");
    ck(aclrtMalloc(&d_dy, (size_t)D * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mDy");
    ck(aclrtMalloc(&d_flag, 4096, ACL_MEM_MALLOC_HUGE_FIRST), "mF");
    ck(aclrtMemcpy(d_w, blob.size(), blob.data(), blob.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hW");
    ck(aclrtMemcpy(d_x, xrep.size(), xrep.data(), xrep.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hX");
    ck(aclrtMemcpy(d_a, xaux.size() * 4, xaux.data(), xaux.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hA");
    ck(aclrtMemcpy(d_wv, 32, wv, 32, ACL_MEMCPY_HOST_TO_DEVICE), "hWv");
    ck(aclrtMemcpy(d_tblg, 64, tblg, 64, ACL_MEMCPY_HOST_TO_DEVICE), "hTg");
    ck(aclrtMemcpy(d_tbld, 64, tbld, 64, ACL_MEMCPY_HOST_TO_DEVICE), "hTd");
    ck(aclrtMemset(d_flag, 4096, 0, 4096), "mF0");
    {
        std::vector<uint8_t> hr(32 * 1024, 0);
        for (int f = 0; f < 64; f++) std::memset(&hr[(size_t)f * 512 + 32], 1, 32); // 每 fractal 行1 全 1 (host 初始化一次)
        ck(aclrtMemcpy(d_hrep, hr.size(), hr.data(), hr.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hrep ones");
    }
    // 运行链
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2gu2)(8, stream, d_w, d_tblg, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, 512, D, d_flag, 0, 0), "gu");
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2sp)(8, stream, d_w, d_tbld, d_hrep, d_haux, d_dy, D, FFE, d_flag, 0, 0), "sp");
    ck(aclrtSynchronizeStream(stream), "sync");
    std::vector<float> y((size_t)NE * 512), hall(2048), haux(5 * 16 * 8), dy(D);
    std::vector<uint8_t> hrep(32 * 1024);
    ck(aclrtMemcpy(y.data(), y.size() * 4, d_y, y.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dY");
    ck(aclrtMemcpy(hall.data(), 2048 * 4, d_hall, 2048 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dH");
    ck(aclrtMemcpy(hrep.data(), hrep.size(), d_hrep, hrep.size(), ACL_MEMCPY_DEVICE_TO_HOST), "dHr");
    ck(aclrtMemcpy(haux.data(), haux.size() * 4, d_haux, haux.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dHa");
    ck(aclrtMemcpy(dy.data(), D * 4, d_dy, D * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dDy");
    // ① gu y 对拍
    double gmag = 0, gerr = 0;
    std::vector<double> href(2048); // 顺带算 silu 参考
    for (int e = 0; e < NE; e++) {
        for (int r = 0; r < 512; r++) {
            const Mat& m = r < 256 ? gate[e] : up[e];
            double ref = ref_row(m, r & 255, xu.data(), sx.data(), Sxj, 0, D);
            gmag = std::max(gmag, std::fabs(ref));
            gerr = std::max(gerr, std::fabs(y[(size_t)e * 512 + r] - ref));
        }
        for (int r = 0; r < 256; r++) { // silu 参考用 kernel 自己的 g/u (y), 只验 silu 链量级
            double g = y[(size_t)e * 512 + r], u = y[(size_t)e * 512 + 256 + r];
            href[(size_t)e * 256 + r] = g / (1.0 + std::exp(-g)) * u * wv[e];
        }
    }
    std::printf("📊 gu: 最大绝对误差 %.3g (参考最大值 %.3g, 相对 %.3g)\n", gerr, gmag, gerr / gmag);
    // ② hall vs host silu (loose, Exp ULP 差) ; ③ hrep/haux 从 hall 复算逐字节
    double hmag = 0, herr = 0;
    for (int i = 0; i < 2048; i++) {
        hmag = std::max(hmag, std::fabs(href[i]));
        herr = std::max(herr, std::fabs((double)hall[i] - href[i]));
    }
    std::printf("📊 hall vs host silu: 最大绝对误差 %.3g (max %.3g, 相对 %.3g)\n", herr, hmag, herr / hmag);
    int hrep_bad = 0;
    double haux_err = 0;
    std::vector<uint8_t> hu(2048);
    std::vector<float> sx2(16);
    int Sxj2[16][4] = {};
    for (int g = 0; g < 16; g++) { // host 从 hall 复算量化 (f32 语义与 kernel 一致)
        float amax = 1e-30f;
        for (int i = 0; i < 128; i++) amax = std::max(amax, std::fabs(hall[g * 128 + i]));
        sx2[g] = amax * (1.0f / 127.0f);
        float inv = 127.0f / amax;
        for (int i = 0; i < 128; i++) {
            int qv = (int)lrintf(hall[g * 128 + i] * inv);
            hu[g * 128 + i] = (uint8_t)(qv + 128);
            Sxj2[g][i / 32] += qv;
        }
    }
    for (int e = 0; e < NE; e++)
        for (int q = 0; q < 4; q++)
            for (int i = 0; i < 64; i++) hrep_bad += hrep[(size_t)(e * 4 + q) * 1024 + (i / 32) * 512 + (i % 32)] != hu[(size_t)e * 256 + q * 64 + i]; // 槽 = 2 fractal 的行0
    for (int g = 0; g < 16; g++) {
        double expv[5] = {sx2[g], (double)sx2[g] * Sxj2[g][0], (double)sx2[g] * Sxj2[g][1], (double)sx2[g] * Sxj2[g][2], (double)sx2[g] * Sxj2[g][3]};
        for (int pl = 0; pl < 5; pl++) {
            double got = haux[(size_t)pl * 128 + g * 8];
            double scale = std::max(std::fabs(expv[pl]), (double)sx2[g] * 128); // Sxj 可能近零, 分母保底 sx*128
            haux_err = std::max(haux_err, std::fabs(got - expv[pl]) / scale);
        }
    }
    std::printf("📊 hrep 坏字节 %d / 2048, haux 最大相对差 %.3g\n", hrep_bad, haux_err);
    // ④ down y 对拍 (从 kernel 的 hu/sx2/Sxj2)
    double dmag = 0, derr = 0;
    for (int r = 0; r < D; r++) {
        double ref = 0;
        for (int e = 0; e < NE; e++) ref += ref_row(down[e], r, hu.data() + (size_t)e * 256, sx2.data() + e * 2, &Sxj2[e * 2], 0, 256);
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
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2gu2)(8, stream, d_ws[i & 3], d_tblg, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, 512, D, d_flag, 0, 0), "warm g");
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2sp)(8, stream, d_ws[i & 3], d_tbld, d_hrep, d_haux, d_dy, D, FFE, d_flag, 0, 0), "warm s");
        }
        ck(aclrtSynchronizeStream(stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) {
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2gu2)(8, stream, d_ws[i & 3], d_tblg, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, 512, D, d_flag, 0, 0), "g");
            ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2sp)(8, stream, d_ws[i & 3], d_tbld, d_hrep, d_haux, d_dy, D, FFE, d_flag, 0, 0), "s");
        }
        ck(aclrtSynchronizeStream(stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        auto t1 = std::chrono::steady_clock::now(); // gu 单独
        for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2gu2)(8, stream, d_ws[i & 3], d_tblg, d_x, d_a, d_y, d_wv, d_hall, d_hrep, d_haux, 512, D, d_flag, 0, 0), "g2");
        ck(aclrtSynchronizeStream(stream), "sync");
        double dtg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / iters;
        auto t2 = std::chrono::steady_clock::now(); // down 单独
        for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2sp)(8, stream, d_ws[i & 3], d_tbld, d_hrep, d_haux, d_dy, D, FFE, d_flag, 0, 0), "s2");
        ck(aclrtSynchronizeStream(stream), "sync");
        double dtd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / iters;
        double wweights = (double)NE * (2.0 * 256 * D + (double)D * 256);
        std::printf("⏱️ 整链 %.1f µs (gu %.1f + down %.1f), 权重 %.2f MB -> %.1f GB/s, %.1f Gw/s\n", dt * 1e6, dtg * 1e6, dtd * 1e6, NE * (double)EXP_B / 1e6, NE * (double)EXP_B / dt / 1e9, wweights / dt / 1e9);
    }
    std::printf(ok ? "✅ 单芯 W2A8 专家链对拍通过\n" : "❌ 对拍失败\n");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
}
