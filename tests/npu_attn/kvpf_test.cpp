// k_kvpf (split-KV prefill 大 m 注意力) 对拍: 阶梯因果掩码 / 跨内批在线 rescale / 死列垃圾路径 / 多 tile 核间轮转
// 参考 = 逐 (头, tile) 模拟设备策略 (64-key 内批在线 softmax, P 过 f16 且 vsc 折进 P) f64 累加; 用法: kvpf_test [N T iters]
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_kvpf.h"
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

uint64_t G_rng = 20261219;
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
    if (ne <= 0) { // 次正规 RNE (310P 的 f16 Mul/Cast 实测保留次正规, 参考必须跟上)
        if (ne < -10) return (uint16_t)s;
        uint32_t full = mnt | 0x800000;
        int shift = 14 - ne;
        uint32_t mant = full >> shift, rest = full & ((1u << shift) - 1), halfv = 1u << (shift - 1);
        if (rest > halfv || (rest == halfv && (mant & 1))) mant++;
        return (uint16_t)(s | mant);
    }
    if (ne >= 31) return (uint16_t)(s | 0x7BFF);
    uint32_t mant = mnt >> 13, rest = mnt & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (mant & 1))) mant++;
    return (uint16_t)(s | ((uint32_t)(ne << 10) + mant));
}
float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, mt = h & 0x3FF;
    uint32_t u;
    if (e == 0) {
        if (!mt) u = s;
        else {
            int sh = 0;
            while (!(mt & 0x400)) { mt <<= 1; sh++; }
            u = s | ((uint32_t)(113 - sh) << 23) | ((mt & 0x3FF) << 13);
        }
    } else u = s | ((e + 112) << 23) | (mt << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

const int NKV = 8, HD = 192, VD = 128, KB = 64;
int G_sdump = 0;
aclrtStream G_stream = nullptr;

// 一组对拍: N 个 key, T 个 token (补齐到 8), bnd 由调用方给 (长度 = 补齐后), iters>0 只测吞吐
void run_case(const char* name, int64_t N, int T, const std::vector<int>& bndv, int iters) {
    int Tp = (T + 7) / 8 * 8, ntile = Tp / 8;
    int64_t cap = N ? (N + 1023) / 1024 * 1024 : 1024;
    std::vector<int8_t> K((size_t)NKV * cap * HD, 0), V((size_t)NKV * cap * VD, 0);
    std::vector<uint16_t> ksc((size_t)NKV * cap, 0), vsc((size_t)NKV * cap, 0);
    std::vector<int8_t> qi((size_t)NKV * Tp * 16 * HD);
    std::vector<uint16_t> qsc((size_t)NKV * Tp * 16);
    for (int h = 0; h < NKV; h++)
        for (int64_t k = 0; k < N; k++) {
            for (int j = 0; j < HD; j++) K[((size_t)h * cap + k) * HD + j] = G_sdump == 2 ? (int8_t)(j == (int)k ? 1 : 0) : (int8_t)((int)(rng() % 255) - 127);
            for (int v = 0; v < VD; v++) V[((size_t)h * cap + k) * VD + v] = (int8_t)((int)(rng() % 255) - 127);
            ksc[(size_t)h * cap + k] = f2h((float)(0.02 + 0.02 * rnd01()));
            vsc[(size_t)h * cap + k] = f2h((float)(0.015 + 0.015 * rnd01()));
        }
    if (G_sdump == 3) { // q 单位阵: S[r][q] 应 = K[r][q]
        std::memset(qi.data(), 0, qi.size());
        for (size_t row = 0; row < (size_t)NKV * Tp * 16; row++) qi[row * HD + (row % (Tp * 16)) % HD] = 1; // 行 row 在 dim (row%128... 简化: 行内 1 在 dim=行号%192
    } else for (auto& v : qi) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : qsc) v = f2h((float)(0.0012 + 0.0006 * rnd01()));
    // 设备平面: K fractal 序 (行主序源 -> ((key/16)*6+kk/32)*512 + (key%16)*32 + kk%32)
    std::vector<int8_t> kp((size_t)NKV * cap * HD, 0);
    for (int h = 0; h < NKV; h++)
        for (int64_t key = 0; key < N; key++)
            for (int kk = 0; kk < HD; kk++) kp[(size_t)h * cap * HD + ((key / 16) * 6 + kk / 32) * 512 + (key % 16) * 32 + kk % 32] = K[((size_t)h * cap + key) * HD + kk];
    // q 面板: per (h, tile) 48 fractal [K1=6][N1=8] + qsc[128]
    std::vector<uint8_t> qp((size_t)NKV * ntile * 24832, 0);
    for (int h = 0; h < NKV; h++)
        for (int j = 0; j < ntile; j++) {
            uint8_t* pb = qp.data() + ((size_t)h * ntile + j) * 24832;
            for (int f = 0; f < 6; f++)
                for (int tt = 0; tt < 8; tt++)
                    for (int r = 0; r < 16; r++)
                        for (int nn = 0; nn < 16; nn++)
                            for (int p = 0; p < 2; p++) pb[(size_t)(tt * 6 + f) * 512 + 32 * r + 2 * nn + p] = (uint8_t)qi[((size_t)h * Tp * 16 + (size_t)(j * 8 + tt) * 16 + nn) * HD + f * 32 + p * 16 + r];
            std::memcpy(pb + 24576, &qsc[(size_t)h * Tp * 16 + (size_t)j * 128], 256);
        }
    std::vector<int32_t> bnd(Tp, 0);
    for (int t = 0; t < (int)bndv.size() && t < Tp; t++) bnd[t] = bndv[t];
    size_t posz = (size_t)NKV * ntile * 16384, pmlsz = (size_t)NKV * ntile * 256;
    void *dk, *dks, *dv, *dvs, *dqp, *dbnd, *dpo, *dpml, *dflag;
    ck(aclrtMalloc(&dk, kp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mk");
    ck(aclrtMalloc(&dks, ksc.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mks");
    ck(aclrtMalloc(&dv, V.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mv");
    ck(aclrtMalloc(&dvs, vsc.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mvs");
    ck(aclrtMalloc(&dqp, qp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mqp");
    ck(aclrtMalloc(&dbnd, bnd.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mbnd");
    ck(aclrtMalloc(&dpo, posz * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpo");
    ck(aclrtMemset(dpo, posz * 4, 0x7A, posz * 4), "zpo"); // 非零底纹: 未写出的槽会暴露
    ck(aclrtMalloc(&dpml, pmlsz * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpml");
    ck(aclrtMalloc(&dflag, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), "mf");
    ck(aclrtMemset(dflag, 4096, 0, 4096), "zf");
    ck(aclrtMemcpy(dk, kp.size(), kp.data(), kp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hk");
    ck(aclrtMemcpy(dks, ksc.size() * 2, ksc.data(), ksc.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hks");
    ck(aclrtMemcpy(dv, V.size(), V.data(), V.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hv");
    ck(aclrtMemcpy(dvs, vsc.size() * 2, vsc.data(), vsc.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hvs");
    ck(aclrtMemcpy(dqp, qp.size(), qp.data(), qp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hqp");
    ck(aclrtMemcpy(dbnd, bnd.size() * 4, bnd.data(), bnd.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hbnd");
    if (iters > 0) {
        ck(ACLRT_LAUNCH_KERNEL(k_kvpf)(8, G_stream, dk, dks, dv, dvs, dqp, dbnd, dpo, dpml, ntile, (int32_t)cap, 0, dflag, 0, 0), "warm");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++)
            ck(ACLRT_LAUNCH_KERNEL(k_kvpf)(8, G_stream, dk, dks, dv, dvs, dqp, dbnd, dpo, dpml, ntile, (int32_t)cap, 0, dflag, 0, 0), "t");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        double flop = 0;
        for (int t = 0; t < Tp; t++) flop += (double)bnd[t] * NKV * 16 * (HD + VD) * 2;
        std::printf("⏱️ %s N=%lld T=%d: %.3f ms | %.2f TFLOPS/芯\n", name, (long long)N, T, dt * 1e3, flop / dt / 1e12);
        std::fflush(stdout);
    } else {
        ck(ACLRT_LAUNCH_KERNEL(k_kvpf)(8, G_stream, dk, dks, dv, dvs, dqp, dbnd, dpo, dpml, ntile, (int32_t)cap, G_sdump, dflag, 0, 0), "k");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        std::vector<float> pov(posz), pmlv(pmlsz);
        ck(aclrtMemcpy(pov.data(), posz * 4, dpo, posz * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpo");
        if (G_sdump == 5) { // P dump 对拍: pov 前 4096 f32 = 8192 half, 分块 [tt][64 key][16 q]
            const uint16_t* ph = (const uint16_t*)pov.data();
            int bad5 = 0;
            for (int r = 0; r < KB; r++)
                for (int q = 0; q < 128; q++) {
                    int tt = q / 16, nn = q % 16;
                    double nM = -3e38; // 单批: nM = 列 max
                    const int8_t* qr = &qi[((size_t)0 * Tp * 16 + (size_t)tt * 16 + nn) * HD];
                    double sv[KB];
                    for (int r2 = 0; r2 < KB; r2++) {
                        if (r2 >= bnd[tt]) { sv[r2] = -3e38; continue; }
                        const int8_t* kr = &K[(size_t)(0 * cap + r2) * HD];
                        int32_t acc = 0;
                        for (int d = 0; d < HD; d++) acc += (int32_t)kr[d] * qr[d];
                        sv[r2] = (double)((float)((float)acc * h2f(qsc[(size_t)q])) * h2f(ksc[(size_t)r2]));
                        if (sv[r2] > nM) nM = sv[r2];
                    }
                    if (nM < -1e38) nM = -3e38;
                    float p16 = h2f(f2h((float)std::exp(sv[r] - nM)));
                    uint16_t pv = f2h(p16 * h2f(vsc[(size_t)r]));
                    uint16_t got = ph[(size_t)(q / 16) * 1024 + (size_t)r * 16 + q % 16];
                    if (got != pv && bad5++ < 10) std::printf("  🔎 P[r=%d][q=%d] got %04x (%.6f) ref %04x (%.6f) (p16 %.6f vsc %.6f)\n", r, q, got, h2f(got), pv, h2f(pv), p16, h2f(vsc[(size_t)r]));
                }
            std::printf("%s P dump 对拍 (%d 错)\n", bad5 ? "❌" : "✅", bad5);
            std::fflush(stdout);
            std::_Exit(bad5 ? 1 : 0);
        }
        if (G_sdump == 9) { // kvdec 复刻几何探针: pov [256 key][16 q] 行主序, 有效 rows<64
            int bad9 = 0;
            for (int r = 0; r < KB; r++)
                for (int q = 0; q < 16; q++) {
                    const int8_t* kr = &K[(size_t)(0 * cap + r) * HD];
                    const int8_t* qr = &qi[((size_t)0 * Tp * 16 + (size_t)q) * HD];
                    int32_t acc = 0;
                    for (int d = 0; d < HD; d++) acc += (int32_t)kr[d] * qr[d];
                    if (pov[(size_t)r * 16 + q] != (float)acc && bad9++ < 8) std::printf("  🔎 probe9 S[%d][%d] got %.0f ref %d\n", r, q, pov[(size_t)r * 16 + q], acc);
                }
            std::printf("%s probe9 kvdec 复刻几何 (%d 错)\n", bad9 ? "❌" : "✅", bad9);
            std::fflush(stdout);
            std::_Exit(bad9 ? 1 : 0);
        }
        if (G_sdump) { // 原始 S^T 诊断 (it=0 b=0, h=0 j=0 的 [64 key][128 q] 未缩放)
            std::vector<float> rs((size_t)KB * 128);
            for (int r = 0; r < KB; r++)
                for (int q = 0; q < 128; q++) {
                    int tt = q / 16, nn = q % 16;
                    const int8_t* kr = &K[(size_t)(0 * cap + r) * HD];
                    const int8_t* qr = &qi[((size_t)0 * Tp * 16 + (size_t)tt * 16 + nn) * HD];
                    int32_t acc = 0;
                    for (int d = 0; d < HD; d++) acc += (int32_t)kr[d] * qr[d];
                    rs[(size_t)(q / 16) * 1024 + (size_t)r * 16 + q % 16] = (float)acc; // 分块布局 [tt][64][16]
                }
            int bad = 0;
            for (int r = 0; r < KB && bad < 8; r++)
                for (int q = 0; q < 128 && bad < 8; q++)
                    if (pov[(size_t)r * 128 + q] != rs[(size_t)r * 128 + q]) {
                        std::printf("  🔎 S^T[%d][%d] got %.0f ref %.0f\n", r, q, pov[(size_t)r * 128 + q], rs[(size_t)r * 128 + q]);
                        bad++;
                    }
            if (bad && G_sdump == 3) { // 单位 q 透视 A: S[r][q] 应 = K[r][q%192]
                for (int r = 0; r < 4; r++)
                    for (int q = 0; q < 4; q++) {
                        float g = pov[(size_t)(q / 16) * 1024 + (size_t)r * 16 + q % 16];
                        std::printf("  🔬 S[r=%d][q=%d] got %.0f, 期望 K[%d][%d]=%d\n", r, q, g, r, q % HD, (int)K[(size_t)r * HD + q % HD]);
                    }
                std::fflush(stdout);
                std::_Exit(1);
            }
            if (bad && G_sdump == 2) { // 单位 K 透视: 搜索 got 值出现在 qi 的哪个位置
                for (int r = 0; r < 4; r++)
                    for (int q = 0; q < 4; q++) {
                        float g = pov[(size_t)(q / 16) * 1024 + (size_t)r * 16 + q % 16];
                        std::printf("  🔬 S[r=%d][q=%d] got %.0f, 期望 q[%d][%d]=%d\n", r, q, g, q, r, (int)qi[((size_t)0 * Tp * 16 + (size_t)(q / 16) * 16 + q % 16) * HD + r]);
                    }
                std::fflush(stdout);
                std::_Exit(1);
            }
            if (bad) { // 找列置换: 设备列 qd 与哪个参考列全行一致
                for (int qd = 0; qd < 128; qd += 1) {
                    int hit = -1;
                    for (int qr2 = 0; qr2 < 128; qr2++) {
                        bool same = true;
                        for (int r = 0; r < KB; r++)
                            if (pov[(size_t)r * 128 + qd] != rs[(size_t)r * 128 + qr2]) { same = false; break; }
                        if (same) { hit = qr2; break; }
                    }
                    if (qd < 20 || hit != qd) std::printf("  🔎 设备列 %d = 参考列 %d\n", qd, hit);
                }
                std::fflush(stdout);
                std::_Exit(1);
            }
            std::printf("✅ S^T 原始对拍一致\n");
            std::fflush(stdout);
            std::_Exit(0);
        }
        ck(aclrtMemcpy(pmlv.data(), pmlsz * 4, dpml, pmlsz * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpml");
        double oerr = 0, omag = 0, lerr = 0, merr = 0;
        int dbg = 0;
        for (int h = 0; h < NKV; h++)
            for (int j = 0; j < ntile; j++) {
                size_t pb = (size_t)h * ntile + j;
                int kmax = 0;
                for (int tt = 0; tt < 8; tt++) kmax = std::max(kmax, bnd[j * 8 + tt]);
                int nkb = (kmax + KB - 1) / KB;
                std::vector<double> M(128, -3e38), L(128, 0.0), o((size_t)VD * 128, 0.0);
                for (int b = 0; b < nkb; b++) {
                    int k0 = b * KB;
                    double S[KB][128];
                    for (int r = 0; r < KB; r++)
                        for (int q = 0; q < 128; q++) {
                            int tt = q / 16, nn = q % 16;
                            if (k0 + r >= bnd[j * 8 + tt]) { S[r][q] = -3e38; continue; }
                            const int8_t* kr = &K[((size_t)h * cap + k0 + r) * HD];
                            const int8_t* qr = &qi[((size_t)h * Tp * 16 + (size_t)(j * 8 + tt) * 16 + nn) * HD];
                            int32_t acc = 0;
                            for (int d = 0; d < HD; d++) acc += (int32_t)kr[d] * qr[d];
                            S[r][q] = (double)((float)((float)acc * h2f(qsc[(size_t)h * Tp * 16 + (size_t)j * 128 + q])) * h2f(ksc[(size_t)h * cap + k0 + r]));
                        }
                    for (int q = 0; q < 128; q++) {
                        double bm = -3e38;
                        for (int r = 0; r < KB; r++) bm = std::max(bm, S[r][q]);
                        double nM = std::max(M[q], bm), fo = std::exp(M[q] - nM), Lb = 0;
                        for (int v = 0; v < VD; v++) o[(size_t)v * 128 + q] *= fo;
                        for (int r = 0; r < KB; r++) {
                            double e = std::exp(S[r][q] - nM);
                            Lb += e;
                            float p16 = h2f(f2h((float)e));
                            float pv = h2f(f2h(p16 * h2f(vsc[(size_t)h * cap + k0 + r]))); // f16 乘 (vsc 折进 P)
                            if (pv != 0.0f)
                                for (int v = 0; v < VD; v++) o[(size_t)v * 128 + q] += (double)pv * (double)V[((size_t)h * cap + k0 + r) * VD + v];
                        }
                        L[q] = L[q] * fo + Lb;
                        M[q] = nM;
                    }
                }
                for (int q = 0; q < 128; q++) {
                    double gm = pmlv[pb * 256 + q], gl = pmlv[pb * 256 + 128 + q];
                    merr = std::max(merr, std::fabs(gm - M[q]) / std::max(std::fabs(M[q]), 1.0));
                    if (L[q] > 0) lerr = std::max(lerr, std::fabs(gl - L[q]) / L[q]);
                    else if (gl != 0) lerr = 1e9;
                    for (int v = 0; v < VD; v++) {
                        double got = pov[pb * 16384 + (size_t)(q / 16) * 2048 + (size_t)v * 16 + q % 16]; // o 分块 [tt][128 v][16 q]
                        double e = std::fabs(got - o[(size_t)v * 128 + q]);
                        oerr = std::max(oerr, e);
                        omag = std::max(omag, std::fabs(o[(size_t)v * 128 + q]));
                        if (e > 0.05 * (std::fabs(o[(size_t)v * 128 + q]) + 1) && dbg++ < 6)
                            std::printf("  ❗ h=%d j=%d v=%d q=%d got %.5f ref %.5f (M got %.4f ref %.4f, L got %.4f ref %.4f)\n", h, j, v, q, got, o[(size_t)v * 128 + q], pmlv[pb * 256 + q], M[q], pmlv[pb * 256 + 128 + q], L[q]);
                    }
                }
            }
        double orel = omag > 0 ? oerr / omag : oerr;
        bool ok = merr < 1e-5 && lerr < 2e-3 && orel < 3e-3;
        std::printf("%s %s N=%lld T=%d: M 相对 %.3g, L 相对 %.3g, o 绝对 %.3g (量级 %.3g, 相对 %.3g)\n", ok ? "✅" : "❌", name, (long long)N, T, merr, lerr, oerr, omag, orel);
        if (!ok) { std::fflush(stdout); std::_Exit(1); }
    }
    aclrtFree(dk); aclrtFree(dks); aclrtFree(dv); aclrtFree(dvs); aclrtFree(dqp); aclrtFree(dbnd); aclrtFree(dpo); aclrtFree(dpml); aclrtFree(dflag);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    int64_t N = argc > 1 ? atoll(argv[1]) : 40960;
    int T = argc > 2 ? atoi(argv[2]) : 512;
    int iters = argc > 3 ? atoi(argv[3]) : 5;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    ck(aclrtCreateStream(&G_stream), "CreateStream");
    if (getenv("KVPF_SDUMP")) G_sdump = atoi(getenv("KVPF_SDUMP"));
    if (getenv("KVPF_ONE")) { // 单例: N T [阶梯步长 st] (st=0 全量)
        long n1 = 0; int t1 = 8, st = 0;
        sscanf(getenv("KVPF_ONE"), "%ld %d %d", &n1, &t1, &st);
        std::vector<int> b(t1);
        for (int t = 0; t < t1; t++) b[t] = st ? std::min<int>((int)n1, 30 + t * st) : (int)n1;
        run_case("单例", n1, t1, b, 0);
        std::printf("✅ 单例完成\n");
        std::_Exit(0);
    }
    if (G_sdump) {
        std::vector<int> b(8, 64);
        run_case("Sdump", 64, 8, b, 0);
    }
    {
        std::vector<int> b(16);
        for (int t = 0; t < 16; t++) b[t] = std::min<int>(200, t * 13); // 含 bnd=0 死列 + 阶梯
        run_case("阶梯+死列", 200, 16, b, 0);
    }
    {
        std::vector<int> b(40);
        for (int t = 0; t < 40; t++) b[t] = std::min<int>(1357, 30 + t * 34); // 多 1024 组, 跨内批阶梯
        run_case("多组阶梯", 1357, 40, b, 0);
    }
    {
        std::vector<int> b(12);
        for (int t = 0; t < 12; t++) b[t] = std::min<int>(500, 100 + t * 37); // T 非 8 倍数 (补 4 个 pad)
        run_case("pad尾", 500, 12, b, 0);
    }
    {
        std::vector<int> b(24, 777); // 全量注意力 (无掩码)
        run_case("全量", 777, 24, b, 0);
    }
    {
        std::vector<int> b(8, 0); // 全死 (本芯无 key)
        run_case("全死", 64, 8, b, 0);
    }
    {
        std::vector<int> b(T, (int)N);
        run_case("吞吐", N, T, b, iters);
    }
    std::printf("✅ kvpf 探针完成\n");
    std::fflush(stdout);
    std::_Exit(0);
}
