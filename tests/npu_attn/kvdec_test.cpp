// k_kvdec + k_kvmrg (split-KV decode 扫描产品版) 对拍: 8 头 / 跨批在线 rescale / 尾批掩码 / 当前行插入 / 空核 / 零行
// 参考 = 逐核模拟设备策略 (批序在线 softmax, P/V 过 f16) f64 累加, 再模拟芯内归并; 用法: kvdec_test [nper_time iters]
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_kvdec.h"
#include "aclrtlaunch_k_kvmrg.h"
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

uint64_t G_rng = 20261218;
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

const int NKV = 8, HD = 192, VD = 128, NH = 16, BK = 1024;
aclrtStream G_stream = nullptr;

// 一组几何对拍: nrows 行 (cap = 1024 对齐), ins = 是否把最后一行走插入路径 (平面只写前 nrows-1 行)
void run_case(int64_t nrows, bool ins, int iters) {
    int64_t cap = nrows ? (nrows + BK - 1) / BK * BK : BK;
    // 原始数据 [8头][nrows]
    std::vector<int8_t> K((size_t)NKV * nrows * HD), V((size_t)NKV * nrows * VD), qi((size_t)NKV * NH * HD);
    std::vector<uint16_t> ksc((size_t)NKV * (nrows ? nrows : 1)), vsc(ksc.size()), qsc((size_t)NKV * NH);
    for (auto& v : K) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : V) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : qi) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : ksc) v = f2h((float)(0.02 + 0.02 * rnd01()));
    for (auto& v : vsc) v = f2h((float)(0.015 + 0.015 * rnd01()));
    for (auto& v : qsc) v = f2h((float)(0.0012 + 0.0006 * rnd01()));
    int64_t nplane = ins ? nrows - 1 : nrows; // 平面里已有的行数 (插入行不在)
    // 设备平面打包: K fractal 序 per head
    std::vector<int8_t> kp((size_t)NKV * cap * HD, 0), vp((size_t)NKV * cap * VD, 0);
    std::vector<uint16_t> kscp((size_t)NKV * cap, 0), vscp((size_t)NKV * cap, 0);
    for (int h = 0; h < NKV; h++)
        for (int64_t key = 0; key < nplane; key++) {
            for (int kk = 0; kk < HD; kk++) kp[(size_t)h * cap * HD + ((key / 16) * 6 + kk / 32) * 512 + (key % 16) * 32 + kk % 32] = K[((size_t)h * nrows + key) * HD + kk];
            std::memcpy(&vp[((size_t)h * cap + key) * VD], &V[((size_t)h * nrows + key) * VD], VD);
            kscp[(size_t)h * cap + key] = ksc[(size_t)h * nrows + key];
            vscp[(size_t)h * cap + key] = vsc[(size_t)h * nrows + key];
        }
    // qpkt: [8头][3072 探针转置打包 + 32B qsc] + 可选行 2592B
    std::vector<uint8_t> qpkt(24832 + 2592, 0);
    for (int h = 0; h < NKV; h++) {
        uint8_t* qb = qpkt.data() + (size_t)h * 3104;
        for (int f = 0; f < 6; f++)
            for (int r = 0; r < 16; r++)
                for (int nn = 0; nn < NH; nn++)
                    for (int p = 0; p < 2; p++) qb[f * 512 + 32 * r + 2 * nn + p] = (uint8_t)qi[((size_t)h * NH + nn) * HD + f * 32 + p * 16 + r];
        std::memcpy(qb + 3072, &qsc[(size_t)h * NH], 32);
    }
    if (ins) {
        uint8_t* row = qpkt.data() + 24832;
        int64_t key = nrows - 1;
        for (int h = 0; h < NKV; h++) {
            std::memcpy(row + h * HD, &K[((size_t)h * nrows + key) * HD], HD);
            std::memcpy(row + 1536 + h * 2, &ksc[(size_t)h * nrows + key], 2);
            std::memcpy(row + 1568 + h * VD, &V[((size_t)h * nrows + key) * VD], VD);
            std::memcpy(row + 1552 + h * 2, &vsc[(size_t)h * nrows + key], 2);
        }
    }
    void *dk, *dks, *dv, *dvs, *dqp, *dpo, *dpml, *dout, *doml, *dflag;
    ck(aclrtMalloc(&dk, kp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mk");
    ck(aclrtMalloc(&dks, kscp.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mks");
    ck(aclrtMalloc(&dv, vp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mv");
    ck(aclrtMalloc(&dvs, vscp.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mvs");
    ck(aclrtMalloc(&dqp, qpkt.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mqp");
    ck(aclrtMalloc(&dpo, (size_t)64 * 2048 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpo");
    ck(aclrtMemset(dpo, (size_t)64 * 2048 * 4, 0, (size_t)64 * 2048 * 4), "zpo");
    ck(aclrtMalloc(&dpml, (size_t)64 * 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mpml");
    ck(aclrtMemset(dpml, (size_t)64 * 32 * 4, 0, (size_t)64 * 32 * 4), "zpml");
    ck(aclrtMalloc(&dout, (size_t)8 * 2048 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mout");
    ck(aclrtMalloc(&doml, (size_t)8 * 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "moml");
    ck(aclrtMalloc(&dflag, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), "mf");
    ck(aclrtMemset(dflag, 4096, 0, 4096), "zf");
    ck(aclrtMemcpy(dk, kp.size(), kp.data(), kp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hk");
    ck(aclrtMemcpy(dks, kscp.size() * 2, kscp.data(), kscp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hks");
    ck(aclrtMemcpy(dv, vp.size(), vp.data(), vp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hv");
    ck(aclrtMemcpy(dvs, vscp.size() * 2, vscp.data(), vscp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hvs");
    ck(aclrtMemcpy(dqp, qpkt.size(), qpkt.data(), qpkt.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hqp");
    if (iters > 0) { // 吞吐模式
        ck(ACLRT_LAUNCH_KERNEL(k_kvdec)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, (int32_t)nrows, (int32_t)cap, -1, dflag, 0, 0), "warm");
        ck(ACLRT_LAUNCH_KERNEL(k_kvmrg)(8, G_stream, dpo, dpml, dout, doml, dflag, 0), "warmm");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) {
            ck(ACLRT_LAUNCH_KERNEL(k_kvdec)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, (int32_t)nrows, (int32_t)cap, -1, dflag, 0, 0), "t");
            ck(ACLRT_LAUNCH_KERNEL(k_kvmrg)(8, G_stream, dpo, dpml, dout, doml, dflag, 0), "tm");
        }
        ck(aclrtSynchronizeStream(G_stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        double bytes = (double)nrows * NKV * (HD + VD + 4);
        std::printf("⏱️ nrows=%lld (8头全链+芯内归并): %.3f ms | %.1f GB/s/芯\n", (long long)nrows, dt * 1e3, bytes / dt / 1e9);
        std::fflush(stdout);
    } else { // 对拍
        ck(ACLRT_LAUNCH_KERNEL(k_kvdec)(8, G_stream, dk, dks, dv, dvs, dqp, dpo, dpml, (int32_t)nrows, (int32_t)cap, ins ? (int32_t)(nrows - 1) : -1, dflag, 0, 0), "k");
        ck(ACLRT_LAUNCH_KERNEL(k_kvmrg)(8, G_stream, dpo, dpml, dout, doml, dflag, 0), "km");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        std::vector<float> o(8 * 2048), oml(8 * 32), pov(64 * 2048), pmlv(64 * 32);
        ck(aclrtMemcpy(o.data(), o.size() * 4, dout, o.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "do");
        ck(aclrtMemcpy(oml.data(), oml.size() * 4, doml, oml.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "doml");
        ck(aclrtMemcpy(pov.data(), pov.size() * 4, dpo, pov.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpo");
        ck(aclrtMemcpy(pmlv.data(), pmlv.size() * 4, dpml, pmlv.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dpml");
        double poerr = 0, pomag = 0; // kvdec 核分片 o 的独立对拍 (区分 kvdec/kvmrg)
        int pdbg = 0;
        // 参考: 逐核模拟设备策略 -> 核间归并
        double oerr = 0, omag = 0, lerr = 0, merr = 0;
        int64_t nbat = (nrows + BK - 1) / BK;
        for (int h = 0; h < NKV; h++) {
            std::vector<double> oF(VD * NH, 0.0);
            std::vector<double> Ms(8, -3e38), Ls(8, 0.0);
            std::vector<std::vector<double>> oc(8, std::vector<double>(VD * NH, 0.0));
            for (int c = 0; c < 8; c++) {
                int64_t cb0 = nbat * c / 8, cb1 = nbat * (c + 1) / 8;
                std::vector<double> M(NH, -3e38), L(NH, 0.0);
                for (int64_t b = cb0; b < cb1; b++) {
                    int64_t kb = b * BK, nk = std::min((int64_t)BK, nrows - kb);
                    std::vector<float> S(nk * NH);
                    for (int64_t k = 0; k < nk; k++)
                        for (int hh = 0; hh < NH; hh++) {
                            int32_t acc = 0;
                            for (int j = 0; j < HD; j++) acc += (int32_t)K[((size_t)h * nrows + kb + k) * HD + j] * qi[((size_t)h * NH + hh) * HD + j];
                            S[k * NH + hh] = (float)acc * h2f(ksc[(size_t)h * nrows + kb + k]) * h2f(qsc[(size_t)h * NH + hh]);
                        }
                    for (int hh = 0; hh < NH; hh++) {
                        double bm = -3e38;
                        for (int64_t k = 0; k < nk; k++) bm = std::max(bm, (double)S[k * NH + hh]);
                        double nM = std::max(M[hh], bm), fo = std::exp(M[hh] - nM), Lb = 0;
                        for (int v = 0; v < VD; v++) oc[c][v * NH + hh] *= fo;
                        for (int64_t k = 0; k < nk; k++) {
                            float p16 = h2f(f2h((float)std::exp(S[k * NH + hh] - nM)));
                            Lb += std::exp((double)S[k * NH + hh] - nM);
                            for (int v = 0; v < VD; v++) {
                                float v16 = h2f(f2h((float)V[((size_t)h * nrows + kb + k) * VD + v] * h2f(vsc[(size_t)h * nrows + kb + k])));
                                oc[c][v * NH + hh] += (double)p16 * v16; // mmad f16 乘积 f32 累加
                            }
                        }
                        L[hh] = L[hh] * fo + Lb;
                        M[hh] = nM;
                    }
                }
                (void)Ms;
                (void)Ls;
                static thread_local std::vector<double> coreM, coreL;
                if (c == 0) { coreM.assign(8 * NH, -3e38); coreL.assign(8 * NH, 0.0); }
                for (int hh = 0; hh < NH; hh++) { coreM[c * NH + hh] = M[hh]; coreL[c * NH + hh] = L[hh]; }
                for (int v = 0; v < VD; v++) // 核分片 o 独立对拍
                    for (int hh = 0; hh < NH; hh++) {
                        double got = pov[((size_t)c * 8 + h) * 2048 + v * NH + hh];
                        double e = std::fabs(got - oc[c][v * NH + hh]);
                        poerr = std::max(poerr, e);
                        pomag = std::max(pomag, std::fabs(oc[c][v * NH + hh]));
                        if (e > 0.05 * (std::fabs(oc[c][v * NH + hh]) + 1) && pdbg++ < 6)
                            std::printf("  ❗ po c=%d h=%d v=%d hh=%d got %.4f ref %.4f (M got %.4f ref %.4f)\n", c, h, v, hh, got, oc[c][v * NH + hh], pmlv[((size_t)c * 8 + h) * 32 + hh], M[hh]);
                    }
                if (c == 7) { // 归并 8 核
                    for (int hh = 0; hh < NH; hh++) {
                        double mstar = -3e38;
                        for (int cc = 0; cc < 8; cc++) mstar = std::max(mstar, coreM[cc * NH + hh]);
                        double lf = 0;
                        for (int cc = 0; cc < 8; cc++) {
                            double f = std::exp(coreM[cc * NH + hh] - mstar);
                            lf += coreL[cc * NH + hh] * f;
                            for (int v = 0; v < VD; v++) oF[v * NH + hh] += oc[cc][v * NH + hh] * f;
                        }
                        double gm = oml[h * 32 + hh], gl = oml[h * 32 + 16 + hh];
                        if (lf > 0) {
                            merr = std::max(merr, std::fabs(gm - mstar) / std::max(std::fabs(mstar), 1.0));
                            lerr = std::max(lerr, std::fabs(gl - lf) / lf);
                        } else if (gl != 0) lerr = 1e9;
                        for (int v = 0; v < VD; v++) {
                            double got = o[h * 2048 + v * NH + hh];
                            oerr = std::max(oerr, std::fabs(got - oF[v * NH + hh]));
                            omag = std::max(omag, std::fabs(oF[v * NH + hh]));
                            static int odbg = 0;
                            if (std::fabs(got - oF[v * NH + hh]) > 0.05 * (std::fabs(oF[v * NH + hh]) + 1) && odbg++ < 6)
                                std::printf("  ❗ mrg h=%d v=%d hh=%d got %.4f ref %.4f (po7 %.4f)\n", h, v, hh, got, oF[v * NH + hh], pov[(size_t)(7 * 8 + h) * 2048 + v * NH + hh]);
                        }
                    }
                }
            }
        }
        double orel = omag > 0 ? oerr / omag : oerr;
        bool ok = merr < 1e-5 && lerr < 2e-3 && orel < 3e-3 && !(nrows == 0 && (oerr > 0 || lerr > 0));
        std::printf("%s nrows=%lld ins=%d: bm 相对 %.3g, L 相对 %.3g, o 绝对 %.3g (量级 %.3g, 相对 %.3g) | kvdec 核分片 o 绝对 %.3g/量级 %.3g\n", ok ? "✅" : "❌", (long long)nrows, (int)ins, merr, lerr, oerr, omag, orel, poerr, pomag);
        if (!ok) { std::fflush(stdout); std::_Exit(1); }
    }
    aclrtFree(dk); aclrtFree(dks); aclrtFree(dv); aclrtFree(dvs); aclrtFree(dqp); aclrtFree(dpo); aclrtFree(dpml); aclrtFree(dout); aclrtFree(doml); aclrtFree(dflag);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    int64_t nt = argc > 1 ? atoll(argv[1]) : 65536;
    int iters = argc > 2 ? atoi(argv[2]) : 10;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    ck(aclrtCreateStream(&G_stream), "CreateStream");
    run_case(1024, false, 0); // 单批整批
    run_case(3000, false, 0); // 多批 + 尾批 (跨批 rescale)
    run_case(3000, true, 0); // 当前行插入
    run_case(100, false, 0); // 小行数 (核 0-6 空转)
    run_case(100, true, 0);
    run_case(1, true, 0); // 极小: 唯一一行走插入
    run_case(0, false, 0); // 零行 (L=0 输出)
    run_case(nt, false, iters); // 吞吐
    std::printf("✅ 探针完成\n");
    std::fflush(stdout);
    std::_Exit(0);
}
