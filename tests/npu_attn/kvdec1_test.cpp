// k_kvdec1 + k_kvmrg1 (按维度拆的单头 decode 扫描) 对拍: V 宽 vw (16/32/64/128) / 跨批 rescale / 尾批掩码 / 插入 / 空核 / 零行
// 参考 = 逐核模拟设备策略 (批序在线 softmax, P/V 过 f16) f64 累加, 再模拟芯内归并; 用法: kvdec1_test [nper_time iters vw]
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_kvdec1.h"
#include "aclrtlaunch_k_kvmrg1.h"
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

uint64_t G_rng = 20261220;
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

const int HD = 192, NH = 16, BK = 1024;
aclrtStream G_stream = nullptr;

void run_case(int64_t nrows, bool ins, int vw, int iters) {
    int64_t cap = nrows ? (nrows + BK - 1) / BK * BK : BK;
    std::vector<int8_t> K((size_t)nrows * HD), V((size_t)nrows * vw), qi((size_t)NH * HD);
    std::vector<uint16_t> ksc((size_t)(nrows ? nrows : 1)), vsc(ksc.size()), qsc(NH);
    for (auto& v : K) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : V) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : qi) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : ksc) v = f2h((float)(0.02 + 0.02 * rnd01()));
    for (auto& v : vsc) v = f2h((float)(0.015 + 0.015 * rnd01()));
    for (auto& v : qsc) v = f2h((float)(0.0012 + 0.0006 * rnd01()));
    int64_t nplane = ins ? nrows - 1 : nrows;
    std::vector<int8_t> kp((size_t)cap * HD, 0), vp((size_t)cap * vw, 0);
    std::vector<uint16_t> kscp((size_t)cap, 0), vscp((size_t)cap, 0);
    for (int64_t key = 0; key < nplane; key++) {
        for (int kk = 0; kk < HD; kk++) kp[((size_t)(key / 16) * 6 + kk / 32) * 512 + (key % 16) * 32 + kk % 32] = K[(size_t)key * HD + kk];
        std::memcpy(&vp[(size_t)key * vw], &V[(size_t)key * vw], vw);
        kscp[key] = ksc[key];
        vscp[key] = vsc[key];
    }
    // qpkt: [3072 面板][32 qsc][插入行 @3104: 192 K + 32B scales + vw V @224]
    std::vector<uint8_t> qpkt(3104 + 352, 0);
    for (int f = 0; f < 6; f++)
        for (int r = 0; r < 16; r++)
            for (int nn = 0; nn < NH; nn++)
                for (int p = 0; p < 2; p++) qpkt[f * 512 + 32 * r + 2 * nn + p] = (uint8_t)qi[(size_t)nn * HD + f * 32 + p * 16 + r];
    std::memcpy(qpkt.data() + 3072, qsc.data(), 32);
    if (ins) {
        int64_t key = nrows - 1;
        std::memcpy(qpkt.data() + 3104, &K[(size_t)key * HD], HD);
        std::memcpy(qpkt.data() + 3104 + 192, &ksc[key], 2);
        std::memcpy(qpkt.data() + 3104 + 194, &vsc[key], 2);
        std::memcpy(qpkt.data() + 3104 + 224, &V[(size_t)key * vw], vw);
    }
    void *dk, *dks, *dv, *dvs, *dqp, *dpo, *dpml, *dout, *doml, *dflag;
    ck(aclrtMalloc(&dk, kp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mk");
    ck(aclrtMalloc(&dks, kscp.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mks");
    ck(aclrtMalloc(&dv, vp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mv");
    ck(aclrtMalloc(&dvs, vscp.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mvs");
    ck(aclrtMalloc(&dqp, qpkt.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mqp");
    ck(aclrtMalloc(&dpo, (size_t)8 * vw * 16 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpo");
    ck(aclrtMemset(dpo, (size_t)8 * vw * 16 * 4, 0, (size_t)8 * vw * 16 * 4), "zpo");
    ck(aclrtMalloc(&dpml, 8 * 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpml");
    ck(aclrtMemset(dpml, 8 * 32 * 4, 0, 8 * 32 * 4), "zpml");
    ck(aclrtMalloc(&dout, (size_t)vw * 16 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mout");
    ck(aclrtMalloc(&doml, 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "moml");
    ck(aclrtMalloc(&dflag, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), "mf");
    ck(aclrtMemset(dflag, 4096, 0, 4096), "zf");
    ck(aclrtMemcpy(dk, kp.size(), kp.data(), kp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hk");
    ck(aclrtMemcpy(dks, kscp.size() * 2, kscp.data(), kscp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hks");
    ck(aclrtMemcpy(dv, vp.size(), vp.data(), vp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hv");
    ck(aclrtMemcpy(dvs, vscp.size() * 2, vscp.data(), vscp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hvs");
    ck(aclrtMemcpy(dqp, qpkt.size(), qpkt.data(), qpkt.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hqp");
    if (iters > 0) {
        ck(ACLRT_LAUNCH_KERNEL(k_kvdec1)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, (int32_t)nrows, (int32_t)cap, -1, vw, dflag, 0, 0), "warm");
        ck(ACLRT_LAUNCH_KERNEL(k_kvmrg1)(8, G_stream, dpo, dpml, dout, doml, vw, dflag, 0), "warmm");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) {
            ck(ACLRT_LAUNCH_KERNEL(k_kvdec1)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, (int32_t)nrows, (int32_t)cap, -1, vw, dflag, 0, 0), "t");
            ck(ACLRT_LAUNCH_KERNEL(k_kvmrg1)(8, G_stream, dpo, dpml, dout, doml, vw, dflag, 0), "tm");
        }
        ck(aclrtSynchronizeStream(G_stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        double bytes = (double)nrows * (HD + vw + 4);
        std::printf("⏱️ nrows=%lld vw=%d (单头全链+归并): %.3f ms | %.1f GB/s/芯\n", (long long)nrows, vw, dt * 1e3, bytes / dt / 1e9);
        std::fflush(stdout);
    } else {
        ck(ACLRT_LAUNCH_KERNEL(k_kvdec1)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, (int32_t)nrows, (int32_t)cap, ins ? (int32_t)(nrows - 1) : -1, vw, dflag, 0, 0), "k");
        ck(ACLRT_LAUNCH_KERNEL(k_kvmrg1)(8, G_stream, dpo, dpml, dout, doml, vw, dflag, 0), "km");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        std::vector<float> o((size_t)vw * 16), oml(32), pov((size_t)8 * vw * 16), pmlv(8 * 32);
        ck(aclrtMemcpy(o.data(), o.size() * 4, dout, o.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "do");
        ck(aclrtMemcpy(oml.data(), oml.size() * 4, doml, oml.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "doml");
        ck(aclrtMemcpy(pov.data(), pov.size() * 4, dpo, pov.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpo");
        ck(aclrtMemcpy(pmlv.data(), pmlv.size() * 4, dpml, pmlv.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpml");
        double oerr = 0, omag = 0, lerr = 0, merr = 0, poerr = 0, pomag = 0;
        int pdbg = 0;
        int64_t nbat = (nrows + BK - 1) / BK;
        std::vector<double> oF((size_t)vw * NH, 0.0);
        std::vector<std::vector<double>> oc(8, std::vector<double>((size_t)vw * NH, 0.0));
        std::vector<double> coreM(8 * NH, -3e38), coreL(8 * NH, 0.0);
        for (int c = 0; c < 8; c++) {
            int64_t cb0 = nbat * c / 8, cb1 = nbat * (c + 1) / 8;
            std::vector<double> M(NH, -3e38), L(NH, 0.0);
            for (int64_t b = cb0; b < cb1; b++) {
                int64_t kb = b * BK, nk = std::min((int64_t)BK, nrows - kb);
                std::vector<float> S(nk * NH);
                for (int64_t k = 0; k < nk; k++)
                    for (int hh = 0; hh < NH; hh++) {
                        int32_t acc = 0;
                        for (int j = 0; j < HD; j++) acc += (int32_t)K[(size_t)(kb + k) * HD + j] * qi[(size_t)hh * HD + j];
                        S[k * NH + hh] = (float)acc * h2f(ksc[kb + k]) * h2f(qsc[hh]);
                    }
                for (int hh = 0; hh < NH; hh++) {
                    double bm = -3e38;
                    for (int64_t k = 0; k < nk; k++) bm = std::max(bm, (double)S[k * NH + hh]);
                    double nM = std::max(M[hh], bm), fo = std::exp(M[hh] - nM), Lb = 0;
                    for (int v = 0; v < vw; v++) oc[c][(size_t)v * NH + hh] *= fo;
                    for (int64_t k = 0; k < nk; k++) {
                        float p16 = h2f(f2h((float)std::exp(S[k * NH + hh] - nM)));
                        Lb += std::exp((double)S[k * NH + hh] - nM);
                        for (int v = 0; v < vw; v++) {
                            float v16 = h2f(f2h((float)V[(size_t)(kb + k) * vw + v] * h2f(vsc[kb + k])));
                            oc[c][(size_t)v * NH + hh] += (double)p16 * v16;
                        }
                    }
                    L[hh] = L[hh] * fo + Lb;
                    M[hh] = nM;
                }
            }
            for (int hh = 0; hh < NH; hh++) { coreM[c * NH + hh] = M[hh]; coreL[c * NH + hh] = L[hh]; }
            for (int v = 0; v < vw; v++)
                for (int hh = 0; hh < NH; hh++) {
                    double got = pov[(size_t)c * vw * 16 + (size_t)v * NH + hh];
                    double e = std::fabs(got - oc[c][(size_t)v * NH + hh]);
                    poerr = std::max(poerr, e);
                    pomag = std::max(pomag, std::fabs(oc[c][(size_t)v * NH + hh]));
                    if (e > 0.05 * (std::fabs(oc[c][(size_t)v * NH + hh]) + 1) && pdbg++ < 6)
                        std::printf("  ❗ po c=%d v=%d hh=%d got %.4f ref %.4f\n", c, v, hh, got, oc[c][(size_t)v * NH + hh]);
                }
        }
        for (int hh = 0; hh < NH; hh++) { // 芯内归并参考
            double mstar = -3e38;
            for (int c = 0; c < 8; c++) mstar = std::max(mstar, coreM[c * NH + hh]);
            double lfin = 0;
            for (int c = 0; c < 8; c++) {
                double f = std::exp(coreM[c * NH + hh] - mstar);
                lfin += coreL[c * NH + hh] * f;
                for (int v = 0; v < vw; v++) oF[(size_t)v * NH + hh] += oc[c][(size_t)v * NH + hh] * f;
            }
            double gm = oml[hh], gl = oml[16 + hh];
            if (lfin > 0) {
                merr = std::max(merr, std::fabs(gm - mstar) / std::max(std::fabs(mstar), 1.0));
                lerr = std::max(lerr, std::fabs(gl - lfin) / lfin);
            } else if (gl != 0) lerr = 1e9;
            for (int v = 0; v < vw; v++) {
                double got = o[(size_t)v * NH + hh];
                oerr = std::max(oerr, std::fabs(got - oF[(size_t)v * NH + hh]));
                omag = std::max(omag, std::fabs(oF[(size_t)v * NH + hh]));
            }
        }
        double orel = omag > 0 ? oerr / omag : oerr;
        bool ok = merr < 1e-5 && lerr < 2e-3 && orel < 3e-3 && !(nrows == 0 && (oerr > 0 || lerr > 0));
        std::printf("%s nrows=%lld ins=%d vw=%d: M 相对 %.3g, L 相对 %.3g, o 绝对 %.3g (量级 %.3g, 相对 %.3g) | 核分片 o 绝对 %.3g/量级 %.3g\n", ok ? "✅" : "❌", (long long)nrows, (int)ins, vw, merr, lerr, oerr, omag, orel, poerr, pomag);
        if (!ok) { std::fflush(stdout); std::_Exit(1); }
    }
    aclrtFree(dk); aclrtFree(dks); aclrtFree(dv); aclrtFree(dvs); aclrtFree(dqp); aclrtFree(dpo); aclrtFree(dpml); aclrtFree(dout); aclrtFree(doml); aclrtFree(dflag);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    int64_t nt = argc > 1 ? atoll(argv[1]) : 262144;
    int iters = argc > 2 ? atoi(argv[2]) : 10;
    int vwt = argc > 3 ? atoi(argv[3]) : 16;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    ck(aclrtCreateStream(&G_stream), "CreateStream");
    for (int vw : {16, 32, 64, 128}) {
        run_case(3000, false, vw, 0); // 多批 + 尾批
        run_case(3000, true, vw, 0); // 插入
        run_case(100, true, vw, 0); // 小行数 + 插入 (vw=16 走 V RMW)
    }
    run_case(1024, false, 128, 0);
    run_case(1, true, 16, 0);
    run_case(0, false, 64, 0);
    run_case(nt, false, vwt, iters); // 吞吐 (单头典型 vw)
    std::printf("✅ kvdec1 探针完成\n");
    std::fflush(stdout);
    std::_Exit(0);
}
