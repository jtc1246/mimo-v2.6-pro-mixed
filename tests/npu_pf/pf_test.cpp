// 单芯 prefill fp16 专家链单测: k_pf_gu (行聚集+打包+W2->fp16 gemm+silu 入 hp 池) -> k_pf_down (行切 gemm + 原子散射 + y16)
// 随机专家 (checkpoint 字节格式, repack_w2 打包) + 随机 x 池 + 随机 token->专家分配 (含多 chunk / 尾部 padding / 单 token 专家)
// 对拍: ① hp 池 vs host 镜像 (f64 gemm + 镜像 half 反量化 + f32 silu 链, 宽松容差) ② down y vs 以 kernel 实际 hp 为输入的 f64 参考 (紧) ③ y16 vs y
// 用法: pf_test [iters T nexp verify]  (iters>0 测整链耗时; nexp = 分配池专家数, 默认 12+1; verify=0 跳过对拍只测速)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_pf_gu.h"
#include "aclrtlaunch_k_pf_down.h"
#include "repack_w2.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

void ck(aclError st, const char* what) {
    if (st != ACL_SUCCESS) {
        std::fprintf(stderr, "❌ %s 失败, aclError=%d\n", what, (int)st);
        std::_Exit(2);
    }
}

uint64_t G_rng = 20261215;
uint64_t rng() {
    uint64_t z = (G_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
double rnd01() { return (rng() >> 11) * (1.0 / 9007199254740992.0); }

uint16_t f2h(float f) { // f32 -> fp16 RNE (次正规钳 0, 与设备 Cast/repack 钳 0 语义一致)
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

const int D = 6144, ROWS = 256, KS = 48, T_DEF = 96, TOPK = 8, NEXP = 384, PF_MC = 64, PF_T = 1024;
int NE_BLOB = 32, NE_POOL = 12; // blob 专家槽数 / 分配池大小 (nexp 参数同时抬高两者)
const uint64_t SPB_GU = 43008, GU_BLK = 12 * SPB_GU, EXP_GU = 2 * GU_BLK;
const uint64_t SPB_DN = 21504, EXP_DN = 8 * 3 * SPB_DN, EXP_B = EXP_GU + EXP_DN;
const uint64_t PF_XP = 48ull * 4 * 4096, PF_YG = 64ull * 512 * 4, PF_SCR = PF_XP + PF_YG;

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

// 镜像 half 反量化: w = half(half(u * s) + b) 的 f32 值 (u*s 的 f32 积精确, RNE 一次 = 设备 half 乘; 加法同)
float wmir(const Mat& m, int row, int k) {
    int u = (m.u2[(size_t)row * (m.k / 4) + k / 4] >> (2 * (k & 3))) & 3;
    float sv = RepackW2::h2f(RepackW2::clamp_sub(m.s[(size_t)row * (m.k / 128) + k / 128]));
    float bv = RepackW2::h2f(RepackW2::clamp_sub(m.b[(size_t)row * (m.k / 32) + k / 32]));
    float us = RepackW2::h2f(f2h((float)u * sv));
    return RepackW2::h2f(f2h(us + bv));
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 0;
    int T = argc > 2 ? atoi(argv[2]) : T_DEF;
    if (argc > 3 && atoi(argv[3]) > 0) { NE_POOL = atoi(argv[3]); NE_BLOB = NE_POOL < 384 ? NE_POOL + 1 : 384; }
    int verify = argc > 4 ? atoi(argv[4]) : 1;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    aclrtStream stream = nullptr;
    ck(aclrtCreateStream(&stream), "CreateStream");
    // 随机专家 (0..11 高频 + 30 单 token) + 打包 (32 槽 blob)
    std::vector<Mat> gate(NE_BLOB), up(NE_BLOB), down(NE_BLOB);
    std::vector<uint8_t> blob((size_t)NE_BLOB * EXP_B);
    {
        std::vector<std::thread> ths;
        for (int th = 0; th < 16; th++) ths.emplace_back([&, th] {
            for (int e = th; e < NE_BLOB; e += 16) {
                uint64_t sav = G_rng; // 每专家独立随机流 (种子按专家号派生, 线程安全)
                (void)sav;
                uint64_t local = 777 + e * 1315423911ull;
                auto lrng = [&local] {
                    uint64_t z = (local += 0x9e3779b97f4a7c15ULL);
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    return z ^ (z >> 31);
                };
                auto l01 = [&] { return (lrng() >> 11) * (1.0 / 9007199254740992.0); };
                auto lmat = [&](int n, int k) {
                    Mat m;
                    m.n = n; m.k = k;
                    m.u2.resize((size_t)n * (k / 4));
                    m.s.resize((size_t)n * (k / 128));
                    m.b.resize((size_t)n * (k / 32));
                    for (auto& v : m.u2) v = (uint8_t)(lrng() & 0xFF);
                    for (auto& v : m.s) v = f2h((float)(0.002 + 0.004 * l01()));
                    for (auto& v : m.b) v = f2h((float)(0.004 * (l01() - 0.5)));
                    return m;
                };
                gate[e] = lmat(ROWS, D);
                up[e] = lmat(ROWS, D);
                down[e] = lmat(D, 256);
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
        });
        for (auto& t : ths) t.join();
    }
    // x 池 fp16 + token->专家分配 (每 token 8 个不同专家, 高频池 {0..11}; token 0 的槽 7 换成专家 30)
    std::vector<uint16_t> xpool((size_t)T * D);
    for (auto& v : xpool) v = f2h((float)(rnd01() * 4 - 2));
    std::vector<int> sel((size_t)T * TOPK);
    std::vector<float> selw((size_t)T * TOPK);
    std::vector<int> pool0(NE_POOL);
    for (int i = 0; i < NE_POOL; i++) pool0[i] = i;
    for (int t = 0; t < T; t++) {
        std::vector<int> pool = pool0;
        for (int i = 0; i < 8; i++) std::swap(pool[i], pool[i + rng() % (NE_POOL - i)]);
        for (int i = 0; i < 8; i++) { sel[t * TOPK + i] = pool[i]; selw[t * TOPK + i] = (float)(0.05 + 0.25 * rnd01()); }
        if (t == 0 && NE_BLOB > NE_POOL) sel[7] = NE_POOL; // 单 token 专家
    }
    // meta: etab/tix/wrt/hoff (与引擎 host 同构)
    std::vector<int32_t> etab(NEXP * 2, 0), tix((size_t)PF_T * 8 + 8, 0), hoff(NEXP, 0);
    std::vector<float> wrt((size_t)PF_T * 8 + 8, 0.0f);
    std::vector<int> ecnt(NEXP, 0);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < TOPK; i++) ecnt[sel[t * TOPK + i]]++;
    {
        int off = 0;
        for (int e = 0; e < NEXP; e++) { etab[e * 2] = ecnt[e]; etab[e * 2 + 1] = off; off += ecnt[e]; }
        uint32_t cur = 0;
        for (int e = 0; e < NEXP; e++) {
            hoff[e] = (int32_t)cur;
            for (int m0 = 0; m0 < ecnt[e]; m0 += PF_MC) {
                int mc = ecnt[e] - m0 < PF_MC ? ecnt[e] - m0 : PF_MC;
                cur += (uint32_t)((mc + 15) / 16) * 8192;
            }
        }
        std::vector<int> ewr(NEXP);
        for (int e = 0; e < NEXP; e++) ewr[e] = etab[e * 2 + 1];
        for (int t = 0; t < T; t++)
            for (int i = 0; i < TOPK; i++) {
                int e = sel[t * TOPK + i];
                tix[ewr[e]] = t;
                wrt[ewr[e]++] = selw[t * TOPK + i];
            }
    }
    // 设备缓冲
    void *d_w, *d_etab, *d_hoff, *d_tix, *d_wrt, *d_xpool, *d_scr, *d_hp, *d_y, *d_y16, *d_flag;
    ck(aclrtMalloc(&d_w, blob.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mW");
    ck(aclrtMalloc(&d_etab, etab.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mE");
    ck(aclrtMalloc(&d_hoff, hoff.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mHo");
    ck(aclrtMalloc(&d_tix, tix.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mTi");
    ck(aclrtMalloc(&d_wrt, wrt.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mWr");
    ck(aclrtMalloc(&d_xpool, xpool.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mX");
    ck(aclrtMalloc(&d_scr, 8 * PF_SCR, ACL_MEM_MALLOC_HUGE_FIRST), "mS");
    ck(aclrtMalloc(&d_hp, 32ull << 20, ACL_MEM_MALLOC_HUGE_FIRST), "mHp");
    ck(aclrtMalloc(&d_y, (size_t)T * D * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mY");
    ck(aclrtMalloc(&d_y16, (size_t)T * D * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mY16");
    ck(aclrtMalloc(&d_flag, 4096, ACL_MEM_MALLOC_HUGE_FIRST), "mF");
    ck(aclrtMemcpy(d_w, blob.size(), blob.data(), blob.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hW");
    ck(aclrtMemcpy(d_etab, etab.size() * 4, etab.data(), etab.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hE");
    ck(aclrtMemcpy(d_hoff, hoff.size() * 4, hoff.data(), hoff.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hHo");
    ck(aclrtMemcpy(d_tix, tix.size() * 4, tix.data(), tix.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hTi");
    ck(aclrtMemcpy(d_wrt, wrt.size() * 4, wrt.data(), wrt.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "hWr");
    ck(aclrtMemcpy(d_xpool, xpool.size() * 2, xpool.data(), xpool.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hX");
    ck(aclrtMemset(d_flag, 4096, 0, 4096), "mF0");
    ck(aclrtMemset(d_hp, 32ull << 20, 0, 32ull << 20), "mHp0");
    // 运行链 (layer=0, hole 取大 = 无洞)
    ck(ACLRT_LAUNCH_KERNEL(k_pf_gu)(8, stream, d_w, d_etab, d_hoff, d_tix, d_wrt, d_xpool, d_scr, d_hp, 0, T, 1 << 30, d_flag, 0, 0), "gu");
    ck(ACLRT_LAUNCH_KERNEL(k_pf_down)(8, stream, d_w, d_etab, d_hoff, d_tix, d_hp, d_y, d_y16, 0, T, 1 << 30, d_flag, 0, 0), "down");
    ck(aclrtSynchronizeStream(stream), "sync");
    std::vector<uint16_t> hp((32ull << 20) / 2);
    std::vector<float> y((size_t)T * D);
    std::vector<uint16_t> y16((size_t)T * D);
    ck(aclrtMemcpy(hp.data(), hp.size() * 2, d_hp, hp.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "dHp");
    ck(aclrtMemcpy(y.data(), y.size() * 4, d_y, y.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dY");
    ck(aclrtMemcpy(y16.data(), y16.size() * 2, d_y16, y16.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "dY16");
    // hp 元素定位: 专家 e 的第 idx 个 token, k in [0,256): 分片 [kc 2][M1][8ki][16m][16k]
    auto hp_at = [&](int e, int idx, int k) -> uint16_t {
        uint64_t off = (uint64_t)(uint32_t)hoff[e];
        int m0 = idx / PF_MC * PF_MC;
        for (int c = 0; c < m0; c += PF_MC) {
            int mc = ecnt[e] - c < PF_MC ? ecnt[e] - c : PF_MC;
            off += (uint64_t)((mc + 15) / 16) * 8192;
        }
        int r = idx - m0, mc = ecnt[e] - m0 < PF_MC ? ecnt[e] - m0 : PF_MC, M1 = (mc + 15) / 16;
        uint64_t ele = off / 2 + (((uint64_t)(k / 128) * M1 + r / 16) * 8 + (k % 128) / 16) * 256 + (uint64_t)(r % 16) * 16 + k % 16;
        return hp[ele];
    };
    // ① hp vs host 镜像参考 (f64 gemm + f32 silu 链)
    double hp_err = 0, hp_mag = 0;
    if (verify) {
        std::vector<std::thread> ths;
        std::vector<double> terr(16, 0), tmag(16, 0);
        for (int th = 0; th < 16; th++) ths.emplace_back([&, th] {
            for (int e = 0; e < NEXP; e++) {
                if (!ecnt[e]) continue;
                for (int idx = th; idx < ecnt[e]; idx += 16) {
                    int t = tix[etab[e * 2 + 1] + idx];
                    float w = wrt[etab[e * 2 + 1] + idx];
                    const uint16_t* xh = xpool.data() + (size_t)t * D;
                    for (int r = 0; r < 256; r++) {
                        double g = 0, u = 0;
                        for (int k = 0; k < D; k++) {
                            double xv = RepackW2::h2f(xh[k]);
                            g += (double)wmir(gate[e], r, k) * xv;
                            u += (double)wmir(up[e], r, k) * xv;
                        }
                        float gf = (float)g, uf = (float)u;
                        float hv = gf / (1.0f + std::exp(-gf)) * uf * w;
                        hv = std::min(std::max(hv, -65504.0f), 65504.0f);
                        double got = RepackW2::h2f(hp_at(e, idx, r));
                        double refh = RepackW2::h2f(f2h(hv));
                        terr[th] = std::max(terr[th], std::fabs(got - refh));
                        tmag[th] = std::max(tmag[th], std::fabs(refh));
                    }
                }
            }
        });
        for (auto& t : ths) t.join();
        for (int i = 0; i < 16; i++) { hp_err = std::max(hp_err, terr[i]); hp_mag = std::max(hp_mag, tmag[i]); }
    }
    if (verify) std::printf("📊 hp (gu+silu): 最大绝对误差 %.3g (参考最大 %.3g, 相对 %.3g)\n", hp_err, hp_mag, hp_err / hp_mag);
    // ② down y vs 以 kernel hp 为输入的 f64 参考
    double y_err = 0, y_mag = 0, y16_err = 0;
    if (verify) {
        std::vector<std::thread> ths;
        std::vector<double> terr(16, 0), tmag(16, 0), t16(16, 0);
        for (int th = 0; th < 16; th++) ths.emplace_back([&, th] {
            std::vector<float> hrow(256);
            for (int t = th; t < T; t += 16) {
                std::vector<double> ref(D, 0.0);
                for (int i = 0; i < TOPK; i++) {
                    int e = sel[t * TOPK + i];
                    int idx = -1; // t 在专家 e 的 tix 列表位置
                    for (int q = 0; q < ecnt[e]; q++) if (tix[etab[e * 2 + 1] + q] == t) { idx = q; break; }
                    for (int k = 0; k < 256; k++) hrow[k] = RepackW2::h2f(hp_at(e, idx, k));
                    for (int col = 0; col < D; col++) {
                        double acc = 0;
                        for (int k = 0; k < 256; k++) acc += (double)wmir(down[e], col, k) * hrow[k];
                        ref[col] += acc;
                    }
                }
                for (int col = 0; col < D; col++) {
                    double got = y[(size_t)t * D + col];
                    terr[th] = std::max(terr[th], std::fabs(got - ref[col]));
                    tmag[th] = std::max(tmag[th], std::fabs(ref[col]));
                    double g16 = RepackW2::h2f(y16[(size_t)t * D + col]);
                    t16[th] = std::max(t16[th], std::fabs(g16 - got) / std::max(std::fabs(got), 1.0));
                }
            }
        });
        for (auto& t : ths) t.join();
        for (int i = 0; i < 16; i++) { y_err = std::max(y_err, terr[i]); y_mag = std::max(y_mag, tmag[i]); y16_err = std::max(y16_err, t16[i]); }
    }
    if (verify) std::printf("📊 down y: 最大绝对误差 %.3g (参考最大 %.3g, 相对 %.3g); y16 相对差 %.3g\n", y_err, y_mag, y_err / y_mag, y16_err);
    bool ok = !verify || (hp_err / hp_mag < 2e-3 && y_err / y_mag < 2e-4 && y16_err < 1e-3);
    if (iters > 0) { // 整链耗时 (单芯)
        for (int i = 0; i < 2; i++) {
            ck(ACLRT_LAUNCH_KERNEL(k_pf_gu)(8, stream, d_w, d_etab, d_hoff, d_tix, d_wrt, d_xpool, d_scr, d_hp, 0, T, 1 << 30, d_flag, 0, 0), "wg");
            ck(ACLRT_LAUNCH_KERNEL(k_pf_down)(8, stream, d_w, d_etab, d_hoff, d_tix, d_hp, d_y, d_y16, 0, T, 1 << 30, d_flag, 0, 0), "wd");
        }
        ck(aclrtSynchronizeStream(stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) {
            ck(ACLRT_LAUNCH_KERNEL(k_pf_gu)(8, stream, d_w, d_etab, d_hoff, d_tix, d_wrt, d_xpool, d_scr, d_hp, 0, T, 1 << 30, d_flag, 0, 0), "g");
            ck(ACLRT_LAUNCH_KERNEL(k_pf_down)(8, stream, d_w, d_etab, d_hoff, d_tix, d_hp, d_y, d_y16, 0, T, 1 << 30, d_flag, 0, 0), "d");
        }
        ck(aclrtSynchronizeStream(stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        auto t1 = std::chrono::steady_clock::now(); // gu 单独
        for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_pf_gu)(8, stream, d_w, d_etab, d_hoff, d_tix, d_wrt, d_xpool, d_scr, d_hp, 0, T, 1 << 30, d_flag, 0, 0), "g2");
        ck(aclrtSynchronizeStream(stream), "sync");
        double dtg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / iters;
        auto t2 = std::chrono::steady_clock::now(); // down 单独
        for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_pf_down)(8, stream, d_w, d_etab, d_hoff, d_tix, d_hp, d_y, d_y16, 0, T, 1 << 30, d_flag, 0, 0), "d2");
        ck(aclrtSynchronizeStream(stream), "sync");
        double dtd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / iters;
        std::printf("⏱️ 整链 %.2f ms (gu %.2f + down %.2f; T=%d, %d 命中, 池 %d 专家, 权重 %.0f MB)\n", dt * 1e3, dtg * 1e3, dtd * 1e3, T, T * TOPK, NE_POOL, (double)NE_POOL * EXP_B / 1e6);
    }
    std::printf(ok ? "✅ prefill fp16 专家链对拍通过\n" : "❌ 对拍失败\n");
    std::fflush(stdout);
    std::_Exit(ok ? 0 : 1);
}
