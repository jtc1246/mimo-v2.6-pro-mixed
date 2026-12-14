// m=2 b8 mmad A 布局探针 host: B = 生产 And 平面同序包字节; 先 m=1 验证 harness, 再试 m=2 两个布局假设
// 用法: m2probe
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_k_m2probe.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void ck(aclError st, const char* what) {
    if (st != ACL_SUCCESS) {
        std::fprintf(stderr, "❌ %s 失败 %d\n", what, (int)st);
        std::_Exit(2);
    }
}

uint64_t G_rng = 777;
uint64_t rng() {
    uint64_t z = (G_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

const int K = 128, N = 256;

int main() {
    setbuf(stdout, nullptr); // _Exit 不冲缓冲
    ck(aclInit(nullptr), "aclInit");
    ck(aclrtSetDevice(0), "SetDevice");
    aclrtStream st = nullptr;
    ck(aclrtCreateStream(&st), "stream");
    std::vector<uint8_t> w((size_t)K * N), xu(K), x2(K);
    for (auto& v : w) v = (uint8_t)(rng() % 193);
    for (auto& v : xu) v = (uint8_t)(1 + rng() % 255);
    for (auto& v : x2) v = (uint8_t)(1 + rng() % 255);
    std::vector<uint8_t> bpk((size_t)(K / 32) * 16 * 512);
    for (int t = 0; t < K / 32; t++)
        for (int ni = 0; ni < 16; ni++)
            for (int r = 0; r < 16; r++)
                for (int n = 0; n < 16; n++)
                    for (int p = 0; p < 2; p++) bpk[(size_t)(t * 16 + ni) * 512 + 32 * r + 2 * n + p] = w[(size_t)(t * 32 + p * 16 + r) * N + ni * 16 + n];
    int64_t ref0[N], ref1[N];
    for (int n = 0; n < N; n++) {
        int64_t a = 0, b = 0;
        for (int k = 0; k < K; k++) { a += (int64_t)xu[k] * w[(size_t)k * N + n]; b += (int64_t)x2[k] * w[(size_t)k * N + n]; }
        ref0[n] = a;
        ref1[n] = b;
    }
    void *d_a, *d_b, *d_c;
    ck(aclrtMalloc(&d_a, (K / 32) * 512, ACL_MEM_MALLOC_HUGE_FIRST), "mA");
    ck(aclrtMalloc(&d_b, bpk.size(), ACL_MEM_MALLOC_HUGE_FIRST), "mB");
    ck(aclrtMalloc(&d_c, 2 * 16 * 256 * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mC");
    ck(aclrtMemcpy(d_b, bpk.size(), bpk.data(), bpk.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hB");
    std::vector<int32_t> c(16 * 16 * 16);
    auto run = [&](const std::vector<uint8_t>& a, int m) {
        ck(aclrtMemcpy(d_a, a.size(), a.data(), a.size(), ACL_MEMCPY_HOST_TO_DEVICE), "hA");
        ck(ACLRT_LAUNCH_KERNEL(k_m2probe)(1, st, d_a, d_b, d_c, m, K), "launch");
        ck(aclrtSynchronizeStream(st), "sync");
        ck(aclrtMemcpy(c.data(), c.size() * 4, d_c, c.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST), "dC");
    };
    auto row = [&](int m, int n) { return (int64_t)c[(size_t)(n / 16) * 256 + m * 16 + (n % 16)]; }; // [NI fractal][16m][16n]
    auto cmp = [&](const char* name, bool two_rows) {
        int bad0 = 0, bad1 = 0;
        for (int n = 0; n < N; n++) {
            bad0 += row(0, n) != ref0[n];
            if (two_rows) bad1 += row(1, n) != ref1[n];
        }
        std::printf("📊 %s: row0 坏 %d/256%s (row0[0]=%lld ref=%lld", name, bad0, two_rows ? "" : " (只验 row0)", (long long)row(0, 0), (long long)ref0[0]);
        if (two_rows) std::printf(", row1 坏 %d/256, row1[0]=%lld ref=%lld", bad1, (long long)row(1, 0), (long long)ref1[0]);
        std::printf(")\n");
        return bad0 == 0 && (!two_rows || bad1 == 0);
    };
    { // m=1 sanity: 128B 连续 (生产布局)
        std::vector<uint8_t> a((K / 32) * 512, 0);
        std::memcpy(a.data(), xu.data(), K);
        run(a, 1);
        cmp("m=1 连续128B", false);
    }
    { // H1: m=2, fractal [16m][32k] 行主序: 块 c 的 512B: 行0 @0..32 = xu 块, 行1 @32..64 = x2 块
        std::vector<uint8_t> a((K / 32) * 512, 0);
        for (int c2 = 0; c2 < K / 32; c2++) {
            std::memcpy(&a[(size_t)c2 * 512], &xu[c2 * 32], 32);
            std::memcpy(&a[(size_t)c2 * 512 + 32], &x2[c2 * 32], 32);
        }
        run(a, 2);
        bool ok = cmp("m=2 H1 [16m][32k]行主", true);
        if (ok) { std::printf("✅ H1 成立\n"); std::_Exit(0); }
    }
    { // H2: m=2, 列主序 [32k][16m]: 元素 (m, k2) @ k2*16 + m
        std::vector<uint8_t> a((K / 32) * 512, 0);
        for (int c2 = 0; c2 < K / 32; c2++)
            for (int k2 = 0; k2 < 32; k2++) {
                a[(size_t)c2 * 512 + k2 * 16] = xu[c2 * 32 + k2];
                a[(size_t)c2 * 512 + k2 * 16 + 1] = x2[c2 * 32 + k2];
            }
        run(a, 2);
        bool ok = cmp("m=2 H2 [32k][16m]列主", true);
        if (ok) { std::printf("✅ H2 成立\n"); std::_Exit(0); }
    }
    std::printf("❌ 两个假设都不成立\n");
    std::_Exit(1);
}
