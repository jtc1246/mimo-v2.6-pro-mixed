// k_w8agv (src/kernels_mimo_npu.cpp 产品版注意力 W8A16 gemv) 对拍 + 吞吐: 变 k / 不均衡块数 / 片上 x 散射 / 每行 scale
// 用法: agv_test [nper_time iters] (吞吐几何: nblk=nper_time/16 块, k=6144; 对拍组固定)
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_w8agv.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unistd.h>

void ck(aclError st, const char* what) {
    if (st != ACL_SUCCESS) {
        std::fprintf(stderr, "❌ %s 失败, aclError=%d\n", what, (int)st);
        std::_Exit(2);
    }
}

uint64_t G_rng = 20261217;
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

aclrtStream G_stream = nullptr;

// 一组几何: 随机 f32 权重 -> 每行 int8+f16 scale (同加载器语义) -> fractal 打包 -> 跑 kernel -> f64 对拍; iters>0 时只测吞吐
double run_case(int nblk, int k, int iters, bool verify, float wscale = 1.0f) {
    int n = nblk * 16, nkf = k / 16;
    std::vector<float> wf((size_t)n * k);
    for (auto& v : wf) v = (float)(rnd01() * 2 - 1) * wscale;
    std::vector<int8_t> q((size_t)n * k);
    std::vector<uint16_t> sch(n);
    for (int r = 0; r < n; r++) { // 每行: sc = amax/127 (f16 存储, 次正规下限钳住, 同加载器), q = rint(w/scf) 夹 ±127
        float amax = 1e-30f;
        for (int c = 0; c < k; c++) amax = std::max(amax, std::fabs(wf[(size_t)r * k + c]));
        float sc0 = amax / 127.0f;
        uint16_t sh = f2h(sc0 < 6.2e-5f ? 6.2e-5f : sc0);
        float scf = h2f(sh);
        sch[r] = sh;
        for (int c = 0; c < k; c++) {
            int v = (int)lrintf(wf[(size_t)r * k + c] / scf);
            q[(size_t)r * k + c] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
    }
    std::vector<int8_t> wp(q.size()); // [blk][kf][16r][16c]
    for (int blk = 0; blk < nblk; blk++)
        for (int kf = 0; kf < nkf; kf++)
            for (int r = 0; r < 16; r++)
                for (int c = 0; c < 16; c++) wp[(((size_t)blk * nkf + kf) * 16 + r) * 16 + c] = q[(size_t)(blk * 16 + r) * k + kf * 16 + c];
    std::vector<uint16_t> x(k);
    for (auto& v : x) v = f2h((float)(rnd01() * 2 - 1));
    void *dw, *dsc, *dx, *dy;
    ck(aclrtMalloc(&dw, wp.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mw");
    ck(aclrtMalloc(&dsc, (size_t)n * 2, ACL_MEM_MALLOC_HUGE_FIRST), "msc");
    ck(aclrtMalloc(&dx, (size_t)k * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mx");
    ck(aclrtMalloc(&dy, (size_t)n * 4, ACL_MEM_MALLOC_HUGE_FIRST), "my");
    ck(aclrtMemcpy(dw, wp.size(), wp.data(), wp.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hw");
    ck(aclrtMemcpy(dsc, (size_t)n * 2, sch.data(), (size_t)n * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hsc");
    ck(aclrtMemcpy(dx, (size_t)k * 2, x.data(), (size_t)k * 2, ACL_MEMCPY_HOST_TO_DEVICE), "hx");
    double gbs = 0;
    if (verify) {
        ck(ACLRT_LAUNCH_KERNEL(k_w8agv)(8, G_stream, dw, dsc, dx, dy, nblk, k, nullptr, 0, 0), "k");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        std::vector<float> y(n);
        ck(aclrtMemcpy(y.data(), (size_t)n * 4, dy, (size_t)n * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dy");
        double err = 0, mag = 0;
        for (int r = 0; r < n; r++) {
            double ref = 0;
            for (int c = 0; c < k; c++) ref += (double)q[(size_t)r * k + c] * h2f(x[c]);
            ref *= (double)h2f(sch[r]);
            err = std::max(err, std::fabs((double)y[r] - ref));
            mag = std::max(mag, std::fabs(ref));
        }
        double rel = err / (mag > 1e-30 ? mag : 1e-30);
        bool ok = rel < 2e-3;
        std::printf("%s nblk=%d k=%d: 最大绝对误差 %.4g (量级 %.4g, 相对 %.3g)\n", ok ? "✅" : "❌", nblk, k, err, mag, rel);
        if (!ok) std::_Exit(1);
    }
    if (iters > 0) {
        ck(ACLRT_LAUNCH_KERNEL(k_w8agv)(8, G_stream, dw, dsc, dx, dy, nblk, k, nullptr, 0, 0), "warm");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) ck(ACLRT_LAUNCH_KERNEL(k_w8agv)(8, G_stream, dw, dsc, dx, dy, nblk, k, nullptr, 0, 0), "t");
        ck(aclrtSynchronizeStream(G_stream), "sync");
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        gbs = (double)n * (k + 2) / dt / 1e9;
        std::printf("⏱️ nblk=%d (行 %d) k=%d: %.3f ms | %.1f GB/s/芯\n", nblk, n, k, dt * 1e3, gbs);
    }
    aclrtFree(dw); aclrtFree(dsc); aclrtFree(dx); aclrtFree(dy);
    std::fflush(stdout);
    return gbs;
}

// doorbell 模式: 预下发门铃 kernel, h2d 敲铃, memcpy 轮询 done — 分解单发 ring->done (单芯无并发干扰)
void run_doorbell(int nblk, int k, int iters) {
    int n = nblk * 16;
    void *dw, *dsc, *dx, *dy, *dflag;
    ck(aclrtMalloc(&dw, (size_t)n * k, ACL_MEM_MALLOC_HUGE_FIRST), "mw");
    ck(aclrtMalloc(&dsc, (size_t)n * 2, ACL_MEM_MALLOC_HUGE_FIRST), "msc");
    ck(aclrtMalloc(&dx, (size_t)k * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mx");
    ck(aclrtMalloc(&dy, (size_t)n * 4, ACL_MEM_MALLOC_HUGE_FIRST), "my");
    ck(aclrtMalloc(&dflag, 4096, ACL_MEM_MALLOC_NORMAL_ONLY), "mf");
    ck(aclrtMemset(dflag, 4096, 0, 4096), "zf");
    int32_t fbuf[128];
    int64_t cyc[32];
    double t_ring = 0, t_all = 0, c_sum = 0;
    for (int it = 1; it <= iters; it++) {
        ck(ACLRT_LAUNCH_KERNEL(k_w8agv)(8, G_stream, dw, dsc, dx, dy, nblk, k, dflag, it, it), "k");
        usleep(3000); // 确保 kernel 已在门铃自旋
        auto t0 = std::chrono::steady_clock::now();
        ck(aclrtMemcpy(dflag, 4, &it, 4, ACL_MEMCPY_HOST_TO_DEVICE), "ring");
        auto t1 = std::chrono::steady_clock::now();
        while (true) {
            ck(aclrtMemcpy(fbuf, 512, (char*)dflag + 64, 512, ACL_MEMCPY_DEVICE_TO_HOST), "poll");
            bool ok = true;
            for (int b = 0; b < 8; b++) if (fbuf[b * 16] < it) ok = false;
            if (ok) break;
        }
        auto t2 = std::chrono::steady_clock::now();
        ck(aclrtMemcpy(cyc, 256, (char*)dflag + 2048, 256, ACL_MEMCPY_DEVICE_TO_HOST), "cyc");
        c_sum += (double)cyc[0];
        t_ring += std::chrono::duration<double>(t1 - t0).count();
        t_all += std::chrono::duration<double>(t2 - t0).count();
        ck(aclrtSynchronizeStream(G_stream), "sync");
    }
    std::printf("🔔 doorbell nblk=%d k=%d: 敲铃h2d %.1fµs | 铃->done确认 %.1fµs (含轮询粒度) | 核0 出铃->完成 %.0f cyc\n", nblk, (int)k, t_ring / iters * 1e6, (t_all - t_ring) / iters * 1e6, c_sum / iters);
    aclrtFree(dw); aclrtFree(dsc); aclrtFree(dx); aclrtFree(dy); aclrtFree(dflag);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    int64_t nt = argc > 1 ? atoll(argv[1]) : 1536;
    int iters = argc > 2 ? atoi(argv[2]) : 100;
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    ck(aclrtCreateStream(&G_stream), "CreateStream");
    if (argc > 3 && atoi(argv[3]) == 1) { // 门铃分解模式
        run_doorbell(32, 6144, 50); // 512 行/芯 (qkv 4096 份额几何)
        run_doorbell(96, 6144, 50); // 1536 行/芯
        std::printf("✅ 探针完成\n");
        std::fflush(stdout);
        std::_Exit(0);
    }
    run_case(212, 6144, 0, true); // 全 NPU qkv 每芯几何 (核间 26/27 不均衡)
    run_case(96, 6144, 0, true); // 1536 行/芯
    run_case(384, 2048, 0, true); // o 全 NPU 每芯切片
    run_case(384, 128, 0, true); // o 最小切片 (单 mmad k=128)
    run_case(13, 1408, 0, true); // 奇块数 + 尾 chunk 88 kf (mmad 32/32/24)
    run_case(1, 16, 0, true); // 极小 (多数核空转)
    run_case(96, 6144, 0, true, 2e-3f); // 小权重行: scale 触 fp16 次正规下限 (真实翻车回归)
    run_case((int)(nt / 16), 6144, iters, false);
    run_case(2048, 6144, iters > 20 ? 20 : iters, false);
    std::printf("✅ 探针完成\n");
    std::fflush(stdout);
    std::_Exit(0);
}
