// 310P decode 注意力形状探针 host: 随机 int8 KV (K 行 fractal 打包 + q L0B 转置打包), 单批对拍 + 多批吞吐
// 用法: attn_test [nper_verify nper_time iters abl]  (nper 为每核 key 数, 1024 倍数; abl 见 kernel 注释)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_adec.h"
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

uint64_t G_rng = 20261216;
uint64_t rng() {
    uint64_t z = (G_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
double rnd01() { return (rng() >> 11) * (1.0 / 9007199254740992.0); }

uint16_t f2h(float f) { // f32 -> fp16 RNE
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

const int CORES = 8, HD = 192, VD = 128, NH = 16, BK = 1024;

struct Bufs { // host 侧原始数据 (未打包)
    std::vector<int8_t> K, V, qi; // K [n][192], V [n][128], q [16][192]
    std::vector<uint16_t> ksc, vsc, qsc; // f16
    int64_t n;
};

Bufs gen(int64_t n) {
    Bufs b;
    b.n = n;
    b.K.resize(n * HD);
    b.V.resize(n * VD);
    b.qi.resize(NH * HD);
    b.ksc.resize(n);
    b.vsc.resize(n);
    b.qsc.resize(NH);
    for (auto& v : b.K) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : b.V) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : b.qi) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : b.ksc) v = f2h((float)(0.02 + 0.02 * rnd01()));
    for (auto& v : b.vsc) v = f2h((float)(0.015 + 0.015 * rnd01()));
    for (auto& v : b.qsc) v = f2h((float)(0.0012 + 0.0006 * rnd01()));
    return b;
}

// K fractal 打包: offset(key,kk) = ((key/16)*6 + kk/32)*512 + (key%16)*32 + kk%32
std::vector<int8_t> pack_k(const Bufs& b) {
    std::vector<int8_t> out(b.n * HD);
    for (int64_t key = 0; key < b.n; key++)
        for (int kk = 0; kk < HD; kk++) out[((key / 16) * 6 + kk / 32) * 512 + (key % 16) * 32 + kk % 32] = b.K[key * HD + kk];
    return out;
}

// q L0B 打包 (转置装载源): frac f 内 byte(32r+2n+p) = q[n][f*32+p*16+r]
std::vector<int8_t> pack_q(const Bufs& b) {
    std::vector<int8_t> out(6 * 512);
    for (int f = 0; f < 6; f++)
        for (int r = 0; r < 16; r++)
            for (int nn = 0; nn < NH; nn++)
                for (int p = 0; p < 2; p++) out[f * 512 + 32 * r + 2 * nn + p] = b.qi[nn * HD + f * 32 + p * 16 + r];
    return out;
}

int main(int argc, char** argv) {
    int64_t nv = argc > 1 ? atoll(argv[1]) : 1024; // 每核 verify key 数 (单批=1024 时可精确对拍)
    int64_t nt = argc > 2 ? atoll(argv[2]) : 131072; // 每核 timing key 数
    int iters = argc > 3 ? atoi(argv[3]) : 5;
    int abl_only = argc > 4 ? atoi(argv[4]) : -1; // >=0 时只跑该 abl 的 timing
    int dbgpv = argc > 5 ? atoi(argv[5]) : 0; // 1/2 = PV 诊断 (P 全 1 + 结构化 V); 3 = host 喂 P 单位列直接读 L0A 内容
    int kprobe = argc > 6 ? atoi(argv[6]) : 0; // dbgpv=3 时探测的 k 基点 (0..240)
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    aclrtStream stream = nullptr;
    ck(aclrtCreateStream(&stream), "CreateStream");
    // ---- 对拍 (nper=nv, 单批语义) ----
    {
        int64_t n = nv * CORES;
        Bufs b = gen(n);
        if (dbgpv == 1 || dbgpv == 2) { // P 全 1 (q=0 -> S=0 -> exp(0)=1), vsc=1; 模式1: 值=1+k%7; 模式2: 值=1+(k%1024)/128
            for (auto& v : b.qi) v = 0;
            for (int64_t k = 0; k < n; k++)
                for (int v = 0; v < VD; v++) b.V[k * VD + v] = (int8_t)(v == (int)(k % 128) ? (dbgpv == 1 ? 1 + k % 7 : 1 + (k % 1024) / 128) : 0);
            for (auto& v : b.vsc) v = f2h(1.0f);
        }
        if (dbgpv == 5) { // 尖峰: q 全头同向量 u, K 仅 k* 行 = u -> P 尖峰在 k*, o ≈ V[σ(k*)] (读出 S^T 的 key 排列)
            int ks = kprobe % 1000;
            for (int h = 0; h < 16; h++)
                for (int j = 0; j < HD; j++) b.qi[h * HD + j] = b.qi[j]; // 全头 = 头 0
            for (int64_t k = 0; k < n; k++)
                for (int j = 0; j < HD; j++) b.K[k * HD + j] = (k % 1024 == ks) ? b.qi[j] : 0;
            for (auto& v : b.ksc) v = f2h(0.01f);
            for (auto& v : b.qsc) v = f2h(0.01f);
            for (int64_t k = 0; k < n; k++)
                for (int v = 0; v < VD; v++) b.V[k * VD + v] = (int8_t)(k % 91 - 45 + v % 7);
            for (auto& v : b.vsc) v = f2h(1.0f);
        }
        if (dbgpv == 7) // 只保留子批 kprobe 的 V, 其余清零 (隔离单个子批的 PV 贡献)
            for (int64_t k = 0; k < n; k++)
                if ((int)((k % 1024) / 256) != kprobe)
                    for (int v = 0; v < VD; v++) b.V[k * VD + v] = 0;
        auto kp = pack_k(b);
        auto qp = pack_q(b);
        void *dk, *dks, *dq, *dqs, *dv, *dvs, *dout, *dml;
        ck(aclrtMalloc(&dk, kp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mk");
        ck(aclrtMalloc(&dks, n * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mks");
        ck(aclrtMalloc(&dq, qp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mq");
        ck(aclrtMalloc(&dqs, 64 + 32768, ACL_MEM_MALLOC_HUGE_FIRST), "mqs");
        if (dbgpv == 5 && kprobe >= 4000) { // 覆盖面板: k* 行全 16 列 = 1 (与 softmax 输出位型一致)
            std::vector<uint16_t> pp(1024 * 16, 0);
            for (int h = 0; h < 16; h++) pp[(kprobe % 1000) * 16 + h] = f2h(1.0f);
            ck(aclrtMemcpy((char*)dqs + 64, pp.size() * 2, pp.data(), pp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hpp5");
        }
        if (dbgpv == 6) { // 同 dbg3 的面板+V, 但 abl 可指定
            for (int64_t k = 0; k < n; k++)
                for (int v = 0; v < VD; v++) b.V[k * VD + v] = (int8_t)(k % 101 - 50);
            for (auto& v : b.vsc) v = f2h(1.0f);
            std::vector<uint16_t> pp(1024 * 16, 0);
            for (int h = 0; h < 16; h++) pp[(kprobe % 1000 + h) * 16 + h] = f2h(1.0f);
            ck(aclrtMemcpy((char*)dqs + 64, pp.size() * 2, pp.data(), pp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hpp6");
        }
        if (dbgpv >= 3 && dbgpv != 7) { // P 面板; 模式3: V=k 身份; 模式4: V=v 身份; 模式5+kprobe>=3000: V=全1 (量 P 列质量)
            for (int64_t k = 0; k < n; k++)
                for (int v = 0; v < VD; v++) b.V[k * VD + v] = (int8_t)(dbgpv == 3 ? k % 101 - 50 : (dbgpv == 5 && kprobe >= 3000 ? 1 : v - 50));
            for (auto& v : b.vsc) v = f2h(1.0f);
            std::vector<uint16_t> pp(1024 * 16, 0);
            for (int h = 0; h < 16; h++) pp[(kprobe % 1000 + h) * 16 + h] = f2h(1.0f);
            ck(aclrtMemcpy((char*)dqs + 64, pp.size() * 2, pp.data(), pp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hpp");
        }
        ck(aclrtMalloc(&dv, b.V.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mv");
        ck(aclrtMalloc(&dvs, n * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mvs");
        ck(aclrtMalloc(&dout, CORES * 128 * 16 * 4 + 4096, ACL_MEM_MALLOC_HUGE_FIRST), "mo");
        ck(aclrtMalloc(&dml, CORES * 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mml");
        ck(aclrtMemcpy(dk, kp.size(), kp.data(), kp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hk");
        ck(aclrtMemcpy(dks, n * 2, b.ksc.data(), n * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hks");
        ck(aclrtMemcpy(dq, qp.size(), qp.data(), qp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hq");
        ck(aclrtMemcpy(dqs, 32, b.qsc.data(), 32, ACL_MEMCPY_HOST_TO_DEVICE), "hqs");
        ck(aclrtMemcpy(dv, b.V.size(), b.V.data(), b.V.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hv");
        ck(aclrtMemcpy(dvs, n * 2, b.vsc.data(), n * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hvs");
        int abl0 = (dbgpv >= 3 && dbgpv != 5 && dbgpv != 7) ? (1 | 2 | 16 | (kprobe >= 1000 ? 32 : 0) | (kprobe >= 2000 ? 64 : 0)) : 0;
        if (dbgpv == 5 && kprobe >= 2000) abl0 = 64 | ((kprobe % 1000) << 8);
        if (dbgpv == 5 && kprobe >= 1000 && kprobe < 2000) abl0 = 128; // 弹跳实验
        if (dbgpv == 5 && kprobe >= 3000 && kprobe < 4000) abl0 = 0; // V=1 量 P 质量
        if (dbgpv == 5 && kprobe >= 4000) abl0 = 16; // 面板=softmax 同款内容 (k* 行全 1)
        if (dbgpv == 6) abl0 = 16 | (kprobe / 1000); // 二分: kprobe = A*1000+base, abl = 16|A
        ck(ACLRT_LAUNCH_KERNEL(k_adec)(CORES, stream, dk, dks, dq, dqs, dv, dvs, dout, dml, (int32_t)nv, abl0), "k");
        ck(aclrtSynchronizeStream(stream), "sync");
        std::vector<float> o(CORES * 128 * 16), ml(CORES * 32);
        ck(aclrtMemcpy(o.data(), o.size() * 4, dout, o.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "do");
        ck(aclrtMemcpy(ml.data(), ml.size() * 4, dml, ml.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dml");
        if (dbgpv == 6) { // o[v][h] 应 = V[base+h] = (base+h)%101-50
            std::vector<float> o6(CORES * 128 * 16);
            ck(aclrtMemcpy(o6.data(), o6.size() * 4, dout, o6.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "do6");
            int base = kprobe % 1000;
            std::printf("abl=%d base=%d: got o[0][0..3] = %.1f %.1f %.1f %.1f (期望 %d %d %d %d)\n", 16 | (kprobe / 1000), base,
                        o6[0], o6[1], o6[2], o6[3], base % 101 - 50, (base + 1) % 101 - 50, (base + 2) % 101 - 50, (base + 3) % 101 - 50);
            std::fflush(stdout);
            std::_Exit(3);
        }
        if (dbgpv == 5) { // o[:,0] ≈ V[σ]: 读出 σ
            std::vector<float> o2(CORES * 128 * 16);
            ck(aclrtMemcpy(o2.data(), o2.size() * 4, dout, o2.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "do");
            std::vector<float> ml2(CORES * 32);
            ck(aclrtMemcpy(ml2.data(), ml2.size() * 4, dml, ml2.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dml5");
            std::printf("bm[0..3] = %.3f %.3f %.3f %.3f, L[0..3] = %.1f %.1f %.1f %.1f\n", ml2[0], ml2[1], ml2[2], ml2[3], ml2[16], ml2[17], ml2[18], ml2[19]);
            if (kprobe >= 1000 && kprobe < 2000) { // 弹跳后读回 GM (dqs+64) 内容
                std::vector<uint16_t> gb(1024 * 16);
                ck(aclrtMemcpy(gb.data(), gb.size() * 2, (char*)dqs + 64, gb.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "dgb");
                int nz = 0, bi = -1;
                float bv = -1;
                for (int i = 0; i < (int)gb.size(); i++) {
                    float x = h2f(gb[i]);
                    if (gb[i]) nz++;
                    if (x > bv) { bv = x; bi = i; }
                }
                std::printf("弹跳 GM: 非零 %d, max %.4f @ 行 %d h=%d\n", nz, bv, bi / 16, bi % 16);
            }
            if (kprobe >= 2000 && kprobe < 3000) { // go 尾部 2KB = pf 窗口 (64 行)
                std::vector<float> ex(1024);
                ck(aclrtMemcpy(ex.data(), 4096, (char*)dout + CORES * 128 * 16 * 4, 4096, ACL_MEMCPY_DEVICE_TO_HOST), "dex");
                const uint16_t* raw = (const uint16_t*)ex.data();
                int base = (kprobe % 1000) & ~63, bi = -1, nz = 0;
                float bv = -1, mn = 1e30f;
                for (int i = 0; i < 1024; i++) {
                    float x = h2f(raw[i]);
                    if (x > bv) { bv = x; bi = i; }
                    if (x < mn) mn = x;
                    if (raw[i] != 0) nz++;
                }
                std::printf("pf 窗口 [%d..%d): max %.4f @ 行 %d h=%d; min %g; 非零 %d/1024; 行%d h0..3 位型: %04x %04x %04x %04x\n",
                            base, base + 64, bv, base + bi / 16, bi % 16, mn, nz, base + 36, raw[36 * 16], raw[36 * 16 + 1], raw[36 * 16 + 2], raw[36 * 16 + 3]);
                std::fflush(stdout);
                std::_Exit(3);
            }
            int sig = ((int)std::lround(o2[0]) + 45 + 91000) % 91;
            std::printf("k*=%d: o[v=0][0]=%.2f -> σ%%91=%d (期望 %d); o[v=1..5][0]: %.1f %.1f %.1f %.1f %.1f (应递增 v%%7)\n", kprobe % 1000, o2[0], sig, (kprobe % 1000) % 91, o2[16], o2[32], o2[48], o2[64], o2[80]);
            std::fflush(stdout);
            std::_Exit(3);
        }
        if (dbgpv >= 3 && dbgpv != 7) { // o[v][h] 应 = V[kprobe+h][v]: 模式3 表值=来源 k̂%101, 模式4 表值=来源 v̂
            std::vector<float> o2(CORES * 128 * 16);
            ck(aclrtMemcpy(o2.data(), o2.size() * 4, dout, o2.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "do");
            std::printf("模式%d kprobe=%d: 期望 k̂=%d..%d / v̂=行号\n", dbgpv, kprobe, kprobe % 1000, kprobe % 1000 + 15);
            if (kprobe >= 2000) { // abl64 诊断: go 前 2KB = L1 wb=3 块原始 half, 期望 [kb][16k][16v] kb=0..1, 块 (3, kb): V[16kb+r][48+c]
                const uint16_t* raw = (const uint16_t*)o2.data();
                int badc = 0;
                for (int kb2 = 0; kb2 < 2; kb2++)
                    for (int r = 0; r < 16; r++)
                        for (int cc = 0; cc < 16; cc++) {
                            float got = h2f(raw[(kb2 * 16 + r) * 16 + cc]);
                            float ref = (float)b.V[(int64_t)(kb2 * 16 + r) * VD + 48 + cc];
                            if (std::fabs(got - ref) > 0.01 && badc++ < 8) std::printf("L1[kb=%d r=%d c=%d] got %.0f ref %.0f\n", kb2, r, cc, got, ref);
                        }
                std::printf(badc ? "❌ L1 内容错 %d 处 -> 拷贝侧问题\n" : "✅ L1 内容正确 -> LoadData 侧问题\n", badc);
                std::fflush(stdout);
                std::_Exit(3);
            }
            for (int v = 0; v < 17; v += 8) {
                std::printf("v=%3d:", v);
                for (int h = 0; h < 16; h++) {
                    int kv = (int)std::lround(o2[v * 16 + h]) + 50;
                    std::printf(" %4d", dbgpv == 3 ? ((kv % 101) + 101) % 101 : kv);
                }
                std::printf("\n");
            }
            std::fflush(stdout);
            std::_Exit(3);
        }
        if (dbgpv == 1 || dbgpv == 2) { // 期望 o[v][h] = Σ_{k≡v (mod 128)} (1+k%7), 与 h 无关
            std::vector<float> o(CORES * 128 * 16);
            std::vector<float> o2(o.size());
            ck(aclrtMemcpy(o2.data(), o2.size() * 4, dout, o2.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "do");
            int c = 0;
            std::printf("v: 期望 got(h=0) delta  (模式%d)\n", dbgpv);
            for (int v = 0; v < 128; v++) {
                double exp0 = 0;
                for (int64_t k = v; k < nv; k += 128) exp0 += dbgpv == 1 ? 1 + (int)((c * nv + k) % 7) : 1 + (int)(((c * nv + k) % 1024) / 128);
                double g = o2[(c * 128 + v) * 16];
                if (std::fabs(g - exp0) > 0.01) std::printf("%3d: %5.0f %7.1f %+6.1f\n", v, exp0, g, g - exp0);
            }
            std::fflush(stdout);
            std::_Exit(3);
        }
        double oerr = 0, omag = 0, lerr = 0, merr = 0;
        int nbad = 0;
        int nb = (int)(nv / BK); // 对拍只核最后一批的 bm/L; o 为全批累加 (nv=1024 时 = 单批)
        for (int c = 0; c < CORES; c++) {
            std::vector<float> Sf(BK * NH);
            int64_t kb = (int64_t)c * nv + (int64_t)(nb - 1) * BK;
            for (int k = 0; k < BK; k++)
                for (int h = 0; h < NH; h++) {
                    int32_t acc = 0;
                    for (int j = 0; j < HD; j++) acc += (int32_t)b.K[(kb + k) * HD + j] * b.qi[h * HD + j];
                    Sf[k * NH + h] = (float)acc * h2f(b.ksc[kb + k]) * h2f(b.qsc[h]);
                }
            for (int h = 0; h < NH; h++) {
                float bm = -3e38f;
                for (int k = 0; k < BK; k++) bm = std::max(bm, Sf[k * NH + h]);
                double L = 0;
                for (int k = 0; k < BK; k++) L += std::exp((double)(Sf[k * NH + h] - bm));
                merr = std::max(merr, (double)std::fabs(ml[c * 32 + h] - bm) / std::max(std::fabs(bm), 1.0f));
                lerr = std::max(lerr, std::fabs(ml[c * 32 + 16 + h] - L) / L);
            }
            if (nv == BK) { // o 精确对拍 (单批)
                for (int v = 0; v < VD; v++)
                    for (int h = 0; h < NH; h++) {
                        float bm = -3e38f;
                        for (int k = 0; k < BK; k++) bm = std::max(bm, Sf[k * NH + h]);
                        double ref = 0;
                        for (int k = 0; k < BK; k++) {
                            float p16 = h2f(f2h(std::exp(Sf[k * NH + h] - bm)));
                            float v16 = h2f(f2h((float)b.V[(kb + k) * VD + v] * h2f(b.vsc[kb + k])));
                            ref += (double)p16 * v16;
                        }
                        double got = o[(c * 128 + v) * 16 + h];
                        if (c == 0 && std::fabs(got - ref) > 0.05 * (std::fabs(ref) + 1) && nbad++ < 8)
                            std::printf("  ❗ c0 v=%d h=%d got %.3f ref %.3f\n", v, h, got, ref);
                        oerr = std::max(oerr, std::fabs(got - ref));
                        omag = std::max(omag, std::fabs(ref));
                    }
            }
        }
        std::printf("📊 对拍 (nper=%lld): bm 相对 %.3g, L 相对 %.3g", (long long)nv, merr, lerr);
        if (nv == BK) std::printf(", o 绝对 %.3g (量级 %.3g, 相对 %.3g)", oerr, omag, oerr / omag);
        std::printf("\n");
        bool ok = merr < 1e-5 && lerr < 1e-3 && (nv != BK || oerr / omag < 2e-3);
        std::printf(ok ? "✅ 对拍通过\n" : "❌ 对拍失败\n");
        if (!ok) { std::fflush(stdout); std::_Exit(1); }
        aclrtFree(dk); aclrtFree(dks); aclrtFree(dq); aclrtFree(dqs); aclrtFree(dv); aclrtFree(dvs); aclrtFree(dout); aclrtFree(dml);
    }
    // ---- 吞吐 (nper=nt) ----
    {
        int64_t n = nt * CORES;
        Bufs b = gen(n);
        auto kp = pack_k(b);
        auto qp = pack_q(b);
        void *dk, *dks, *dq, *dqs, *dv, *dvs, *dout, *dml;
        ck(aclrtMalloc(&dk, kp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mk");
        ck(aclrtMalloc(&dks, n * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mks");
        ck(aclrtMalloc(&dq, qp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mq");
        ck(aclrtMalloc(&dqs, 64, ACL_MEM_MALLOC_HUGE_FIRST), "mqs");
        ck(aclrtMalloc(&dv, b.V.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mv");
        ck(aclrtMalloc(&dvs, n * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mvs");
        ck(aclrtMalloc(&dout, CORES * 128 * 16 * 4 + 4096, ACL_MEM_MALLOC_HUGE_FIRST), "mo");
        ck(aclrtMalloc(&dml, CORES * 32 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mml");
        ck(aclrtMemcpy(dk, kp.size(), kp.data(), kp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hk");
        ck(aclrtMemcpy(dks, n * 2, b.ksc.data(), n * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hks");
        ck(aclrtMemcpy(dq, qp.size(), qp.data(), qp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hq");
        ck(aclrtMemcpy(dqs, 32, b.qsc.data(), 32, ACL_MEMCPY_HOST_TO_DEVICE), "hqs");
        ck(aclrtMemcpy(dv, b.V.size(), b.V.data(), b.V.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hv");
        ck(aclrtMemcpy(dvs, n * 2, b.vsc.data(), n * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hvs");
        double bytes = (double)n * (HD + VD + 4); // K+V+两个 f16 scale
        const int abls[7] = {0, 4, 2 | 4, 1 | 2 | 4, 1 | 2, 15, abl_only >= 0 ? abl_only : 0};
        const char* names[7] = {"全链", "K+QK+softmax (无V)", "K+QK (无softmax/V)", "仅K拷贝", "仅V路径", "纯骨架", "自定义"};
        for (int ai = 0; ai < 7; ai++) {
            int abl = abls[ai];
            if (abl_only >= 0 && (abl != abl_only || ai < 6)) continue;
            if (abl_only < 0 && ai == 6) continue;
            ck(ACLRT_LAUNCH_KERNEL(k_adec)(CORES, stream, dk, dks, dq, dqs, dv, dvs, dout, dml, (int32_t)nt, abl), "warm");
            ck(aclrtSynchronizeStream(stream), "sync");
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_adec)(CORES, stream, dk, dks, dq, dqs, dv, dvs, dout, dml, (int32_t)nt, abl), "t");
            ck(aclrtSynchronizeStream(stream), "sync");
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
            double gbs = bytes / dt / 1e9;
            std::printf("⏱️ abl=%2d %-22s: %7.3f ms, 全量折算 %6.1f GB/s (%.2f µs/万key/核)\n", abl, names[ai], dt * 1e3, gbs, dt * 1e6 / (nt / 1e4));
            std::fflush(stdout);
        }
    }
    std::printf("✅ 探针完成\n");
    std::fflush(stdout);
    std::_Exit(0);
}
