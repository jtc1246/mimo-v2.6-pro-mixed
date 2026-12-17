// Q8_0 权重 gemv 探针 host: 随机 int8 权重按 A-fractal 打包 + fractal 复制转置 scale + x B 面板, 对拍 + 吞吐
// 用法: w8_test [nper_verify nper_time iters]  (nper = 每核行数, 16 倍数; k 固定 6144)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_w8gv.h"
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

const int CORES = 8, K = 6144, KF = 384, G32 = 192;

int main(int argc, char** argv) {
    int64_t nv = argc > 1 ? atoll(argv[1]) : 256;
    int64_t nt = argc > 2 ? atoll(argv[2]) : 32768;
    int iters = argc > 3 ? atoi(argv[3]) : 5;
    int abl = argc > 4 ? atoi(argv[4]) : 0;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    aclrtStream stream = nullptr;
    ck(aclrtCreateStream(&stream), "CreateStream");
    for (int phase = 0; phase < 2; phase++) {
        int64_t nper = phase == 0 ? nv : nt, n = nper * CORES, nblk = n / 16;
        std::vector<int8_t> w((size_t)n * K); // 逻辑 [row][k]
        std::vector<uint16_t> scg((size_t)n); // 每行一个 scale
        std::vector<uint16_t> x(K);
        for (auto& v : w) v = (int8_t)((int)(rng() % 255) - 127);
        for (auto& v : scg) v = f2h((float)(0.01 + 0.02 * rnd01()));
        for (auto& v : x) v = f2h((float)(rnd01() * 2 - 1));
        // 打包: w fractal [blk][kf][16r][16k]; sc [blk][384kf][16r] (g 复制两次); xb [kf][16n][16k] (n=0 行)
        std::vector<int8_t> wp(w.size());
        std::vector<uint16_t> scp(scg); // [blk][16r] 即逐行
        std::vector<uint16_t> xb((size_t)KF * 256, 0);
        for (int64_t blk = 0; blk < nblk; blk++)
            for (int kf = 0; kf < KF; kf++)
                for (int r = 0; r < 16; r++)
                    for (int c = 0; c < 16; c++) wp[((blk * KF + kf) * 16 + r) * 16 + c] = w[(blk * 16 + r) * K + kf * 16 + c];
        for (int kf = 0; kf < KF; kf++)
            for (int c = 0; c < 16; c++) xb[(size_t)kf * 256 + c] = x[kf * 16 + c];
        void *dw, *dsc, *dxb, *dy;
        ck(aclrtMalloc(&dw, wp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mw");
        ck(aclrtMalloc(&dsc, scp.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "msc");
        ck(aclrtMalloc(&dxb, xb.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mxb");
        ck(aclrtMalloc(&dy, (size_t)n * 4 + 4096, ACL_MEM_MALLOC_HUGE_FIRST), "my");
        ck(aclrtMemcpy(dw, wp.size(), wp.data(), wp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hw");
        ck(aclrtMemcpy(dsc, scp.size() * 2, scp.data(), scp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hsc");
        ck(aclrtMemcpy(dxb, xb.size() * 2, xb.data(), xb.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hxb");
        if (phase == 0) { // 对拍
            ck(ACLRT_LAUNCH_KERNEL(k_w8gv)(CORES, stream, dw, dsc, dxb, dy, (int32_t)nper, 0), "k");
            ck(aclrtSynchronizeStream(stream), "sync");
            std::vector<float> y((size_t)n);
            ck(aclrtMemcpy(y.data(), y.size() * 4, dy, y.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dy");
            double err = 0, mag = 0;
            for (int64_t row = 0; row < n; row++) {
                double ref = 0;
                for (int k = 0; k < K; k++) ref += (double)w[row * K + k] * h2f(x[k]);
                ref *= (double)h2f(scg[row]); // 设备: f32 和 x f32(sc)
                double got = y[row]; // 紧凑 y
                err = std::max(err, std::fabs(got - ref));
                mag = std::max(mag, std::fabs(ref));
            }
            std::printf("📊 对拍 (n=%lld): 最大绝对误差 %.4g (量级 %.4g, 相对 %.3g)\n", (long long)n, err, mag, err / mag);
            bool ok = err / mag < 2e-3;
            std::printf(ok ? "✅ gemv 对拍通过\n" : "❌ 对拍失败\n");
            std::fflush(stdout);
            if (!ok) std::_Exit(1);
        } else { // 吞吐
            ck(ACLRT_LAUNCH_KERNEL(k_w8gv)(CORES, stream, dw, dsc, dxb, dy, (int32_t)nper, abl), "warm");
            ck(aclrtSynchronizeStream(stream), "sync");
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_w8gv)(CORES, stream, dw, dsc, dxb, dy, (int32_t)nper, abl), "t");
            ck(aclrtSynchronizeStream(stream), "sync");
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
            double real = (double)n * (K + 2); // 实际 GM 字节 (每行 W8 + 1 个 f16 scale, 8.0bpw)
            double q8 = real;
            double q4 = real / 2.0; // q4_K 折算 (按 2:1 约定)
            std::printf("⏱️ n=%lld: %.3f ms | 实际 %.1f GB/s/芯 | Q8_0 口径 %.1f | q4_K 折算 %.1f GB/s/芯 (理论 100, 达成率 %.0f%%; 8 芯折算 %.0f GB/s vs 理论 800)\n",
                        (long long)n, dt * 1e3, real / dt / 1e9, q8 / dt / 1e9, q4 / dt / 1e9, q4 / dt / 1e9, q4 / dt / 1e9 * 8);
            std::fflush(stdout);
        }
        aclrtFree(dw); aclrtFree(dsc); aclrtFree(dxb); aclrtFree(dy);
    }
    std::printf("✅ 探针完成\n");
    std::fflush(stdout);
    std::_Exit(0);
}
