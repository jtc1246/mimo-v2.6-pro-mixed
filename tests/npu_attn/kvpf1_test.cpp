// k_kvpf1 (按维度拆的单头 prefill 注意力) 对拍: 片上因果界 / 跨内批在线 rescale / pad 死列 / V 宽 vw / 多 tile 核间轮转
// 参考 = 逐 tile 模拟设备策略 (64-key 内批在线 softmax, P 过 f16 且 vsc 折进 P) f64 累加; 用法: kvpf1_test [N T vw iters]
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_kvpf1.h"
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

uint64_t G_rng = 20261221;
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
    if (ne <= 0) { // 次正规 RNE (310P f16 链路保留次正规)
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

const int HD = 192, KB = 64;
aclrtStream G_stream = nullptr;

// 一组对拍: 历史 pos0 行 + 本 chunk T 行 (N = pos0 + T 总 key 数), V 宽 vw; iters>0 只测吞吐
void run_case(const char* name, int pos0, int T, int vw, int iters) {
    int N = pos0 + T, ntile = (T + 7) / 8;
    int64_t cap = (N + 1023) / 1024 * 1024;
    std::vector<int8_t> K((size_t)N * HD), V((size_t)N * vw);
    std::vector<uint16_t> ksc(N), vsc(N);
    std::vector<int8_t> qi((size_t)ntile * 128 * HD);
    std::vector<uint16_t> qsc((size_t)ntile * 128);
    for (auto& v : K) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : V) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : qi) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : ksc) v = f2h((float)(0.02 + 0.02 * rnd01()));
    for (auto& v : vsc) v = f2h((float)(0.015 + 0.015 * rnd01()));
    for (auto& v : qsc) v = f2h((float)(0.0012 + 0.0006 * rnd01()));
    std::vector<int8_t> kp((size_t)cap * HD, 0), vp((size_t)cap * vw, 0);
    std::vector<uint16_t> kscp((size_t)cap, 0), vscp((size_t)cap, 0);
    for (int key = 0; key < N; key++) {
        for (int kk = 0; kk < HD; kk++) kp[((size_t)(key / 16) * 6 + kk / 32) * 512 + (key % 16) * 32 + kk % 32] = K[(size_t)key * HD + kk];
        std::memcpy(&vp[(size_t)key * vw], &V[(size_t)key * vw], vw);
        kscp[key] = ksc[key];
        vscp[key] = vsc[key];
    }
    // q 面板: per tile 8 个 decode 格式子面板 ([N1][K1] 序) + qsc[128]
    std::vector<uint8_t> qp((size_t)ntile * 24832, 0);
    for (int j = 0; j < ntile; j++) {
        uint8_t* pb = qp.data() + (size_t)j * 24832;
        for (int tt = 0; tt < 8; tt++)
            for (int f = 0; f < 6; f++)
                for (int r = 0; r < 16; r++)
                    for (int nn = 0; nn < 16; nn++)
                        for (int p = 0; p < 2; p++) pb[(size_t)(tt * 6 + f) * 512 + 32 * r + 2 * nn + p] = (uint8_t)qi[((size_t)(j * 8 + tt) * 16 + nn) * HD + f * 32 + p * 16 + r];
        std::memcpy(pb + 24576, &qsc[(size_t)j * 128], 256);
    }
    size_t posz = (size_t)ntile * 8 * vw * 16, pmlsz = (size_t)ntile * 256;
    void *dk, *dks, *dv, *dvs, *dqp, *dpo, *dpml, *dflag;
    ck(aclrtMalloc(&dk, kp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mk");
    ck(aclrtMalloc(&dks, kscp.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mks");
    ck(aclrtMalloc(&dv, vp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mv");
    ck(aclrtMalloc(&dvs, vscp.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mvs");
    ck(aclrtMalloc(&dqp, qp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mqp");
    ck(aclrtMalloc(&dpo, posz * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpo");
    ck(aclrtMemset(dpo, posz * 4, 0x7A, posz * 4), "zpo");
    ck(aclrtMalloc(&dpml, pmlsz * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpml");
    ck(aclrtMalloc(&dflag, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), "mf");
    ck(aclrtMemset(dflag, 4096, 0, 4096), "zf");
    ck(aclrtMemcpy(dk, kp.size(), kp.data(), kp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hk");
    ck(aclrtMemcpy(dks, kscp.size() * 2, kscp.data(), kscp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hks");
    ck(aclrtMemcpy(dv, vp.size(), vp.data(), vp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hv");
    ck(aclrtMemcpy(dvs, vscp.size() * 2, vscp.data(), vscp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hvs");
    ck(aclrtMemcpy(dqp, qp.size(), qp.data(), qp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hqp");
    if (iters > 0) {
        ck(ACLRT_LAUNCH_KERNEL(k_kvpf1)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, ntile, T, pos0, (int32_t)cap, vw, dflag, 0, 0), "warm");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++)
            ck(ACLRT_LAUNCH_KERNEL(k_kvpf1)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, ntile, T, pos0, (int32_t)cap, vw, dflag, 0, 0), "t");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        double flop = 0;
        for (int t = 0; t < T; t++) flop += (double)(pos0 + t + 1) * 16 * (HD + vw) * 2;
        std::printf("⏱️ %s pos0=%d T=%d vw=%d: %.3f ms | %.2f TFLOPS/芯\n", name, pos0, T, vw, dt * 1e3, flop / dt / 1e12);
        std::fflush(stdout);
    } else {
        ck(ACLRT_LAUNCH_KERNEL(k_kvpf1)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, ntile, T, pos0, (int32_t)cap, vw, dflag, 0, 0), "k");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        std::vector<float> pov(posz), pmlv(pmlsz);
        ck(aclrtMemcpy(pov.data(), posz * 4, dpo, posz * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpo");
        ck(aclrtMemcpy(pmlv.data(), pmlsz * 4, dpml, pmlsz * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpml");
        double oerr = 0, omag = 0, lerr = 0, merr = 0;
        int dbg = 0;
        for (int j = 0; j < ntile; j++) {
            int kmax = 0, nbv[8];
            for (int tt = 0; tt < 8; tt++) {
                int t = j * 8 + tt;
                nbv[tt] = t < T ? pos0 + t + 1 : 0;
                kmax = std::max(kmax, nbv[tt]);
            }
            int nkb = (kmax + KB - 1) / KB;
            std::vector<double> M(128, -3e38), L(128, 0.0), o((size_t)8 * vw * 16, 0.0); // o 分块 [tt][vw][16]
            for (int b = 0; b < nkb; b++) {
                int k0 = b * KB;
                double S[KB][128];
                for (int r = 0; r < KB; r++)
                    for (int q = 0; q < 128; q++) {
                        int tt = q / 16, nn = q % 16;
                        if (k0 + r >= nbv[tt]) { S[r][q] = -3e38; continue; }
                        const int8_t* kr = &K[(size_t)(k0 + r) * HD];
                        const int8_t* qr = &qi[((size_t)(j * 8 + tt) * 16 + nn) * HD];
                        int32_t acc = 0;
                        for (int d = 0; d < HD; d++) acc += (int32_t)kr[d] * qr[d];
                        S[r][q] = (double)((float)((float)acc * h2f(qsc[(size_t)j * 128 + q])) * h2f(ksc[k0 + r]));
                    }
                for (int q = 0; q < 128; q++) {
                    int tt = q / 16, nn = q % 16;
                    double bm = -3e38;
                    for (int r = 0; r < KB; r++) bm = std::max(bm, S[r][q]);
                    double nM = std::max(M[q], bm), fo = std::exp(M[q] - nM), Lb = 0;
                    for (int v = 0; v < vw; v++) o[(size_t)tt * vw * 16 + (size_t)v * 16 + nn] *= fo;
                    for (int r = 0; r < KB; r++) {
                        double e = std::exp(S[r][q] - nM);
                        Lb += e;
                        if (k0 + r >= N) continue; // 设备平面 cap 补零 (V=0), 参考数组到 N 为止 (死列 P=1 也会扫到这里)
                        float p16 = h2f(f2h((float)e));
                        float pv = h2f(f2h(p16 * h2f(vsc[k0 + r])));
                        if (pv != 0.0f)
                            for (int v = 0; v < vw; v++) o[(size_t)tt * vw * 16 + (size_t)v * 16 + nn] += (double)pv * (double)V[(size_t)(k0 + r) * vw + v];
                    }
                    L[q] = L[q] * fo + Lb;
                    M[q] = nM;
                }
            }
            for (int q = 0; q < 128; q++) {
                int tt = q / 16, nn = q % 16;
                double gm = pmlv[(size_t)j * 256 + q], gl = pmlv[(size_t)j * 256 + 128 + q];
                merr = std::max(merr, std::fabs(gm - M[q]) / std::max(std::fabs(M[q]), 1.0));
                if (L[q] > 0) lerr = std::max(lerr, std::fabs(gl - L[q]) / L[q]);
                else if (gl != 0) lerr = 1e9;
                for (int v = 0; v < vw; v++) {
                    double ref = o[(size_t)tt * vw * 16 + (size_t)v * 16 + nn];
                    double got = pov[(size_t)j * 8 * vw * 16 + (size_t)tt * vw * 16 + (size_t)v * 16 + nn];
                    double e = std::fabs(got - ref);
                    oerr = std::max(oerr, e);
                    omag = std::max(omag, std::fabs(ref));
                    if (e > 0.05 * (std::fabs(ref) + 1) && dbg++ < 6)
                        std::printf("  ❗ j=%d q=%d v=%d got %.5f ref %.5f (M got %.4f ref %.4f, L got %.4f ref %.4f)\n", j, q, v, got, ref, gm, M[q], gl, L[q]);
                }
            }
        }
        double orel = omag > 0 ? oerr / omag : oerr;
        bool ok = merr < 1e-5 && lerr < 2e-3 && orel < 3e-3;
        std::printf("%s %s pos0=%d T=%d vw=%d: M 相对 %.3g, L 相对 %.3g, o 绝对 %.3g (量级 %.3g, 相对 %.3g)\n", ok ? "✅" : "❌", name, pos0, T, vw, merr, lerr, oerr, omag, orel);
        if (!ok) { std::fflush(stdout); std::_Exit(1); }
    }
    aclrtFree(dk); aclrtFree(dks); aclrtFree(dv); aclrtFree(dvs); aclrtFree(dqp); aclrtFree(dpo); aclrtFree(dpml); aclrtFree(dflag);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 40960;
    int T = argc > 2 ? atoi(argv[2]) : 512;
    int vw = argc > 3 ? atoi(argv[3]) : 128;
    int iters = argc > 4 ? atoi(argv[4]) : 5;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    ck(aclrtCreateStream(&G_stream), "CreateStream");
    run_case("从零小段", 0, 40, 128, 0); // 含首 token (界=1) + pad (T 非 8 倍数)
    run_case("带历史", 333, 100, 128, 0); // 跨 64 批边界的历史 + 阶梯
    run_case("切片16", 500, 60, 16, 0);
    run_case("切片32", 100, 12, 32, 0);
    run_case("切片64", 1500, 24, 64, 0); // 跨 1024 组
    run_case("吞吐", N - T, T, vw, iters);
    std::printf("✅ kvpf1 探针完成\n");
    std::fflush(stdout);
    std::_Exit(0);
}
