// L2 预取可行性探针: ① L2 容量/暖跑 gemv 速度 ② 模拟 decode 节奏 (NPU 等待窗口预取下一层 qkv + stream2 预取 o) 的整链收益
// 编译: nvcc -O3 -std=c++17 -arch=sm_120 -lcuda -o probe_l2pf probe_l2pf.cu
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <unistd.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

constexpr int D = 6144, QKV_N = 27136, O_K = 16384;
constexpr uint64_t RB_D = (uint64_t)D / 256 * 144, RB_O = (uint64_t)O_K / 256 * 144;
constexpr int NL = 12;

__global__ void k_prefetch(const uint4* p, uint64_t n16, uint4* sink) { // 只为把行拉进 L2
    uint4 acc = {0, 0, 0, 0};
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (uint64_t)gridDim.x * blockDim.x) {
        uint4 w = __ldcg(p + i); // 绕 L1 直达 L2
        acc.x ^= w.x, acc.y ^= w.y, acc.z ^= w.z, acc.w ^= w.w;
    }
    if (acc.x == 0xdeadbeef && acc.y == 0x12345678) *sink = acc;
}

__global__ void k_delay(long long cycles) { // 模拟 NPU 等待: 裸自旋只读时钟
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

void ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    printf("❌ %s: %d %s\n", what, (int)r, s ? s : "?");
    fflush(stdout);
    _Exit(1);
}
void ckr(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    printf("❌ %s: %s\n", what, cudaGetErrorString(e));
    fflush(stdout);
    _Exit(1);
}

CUfunction F_qkv, F_osk;
CUstream G_st, G_st2;
const char* G_lk_name = "?";
template <class... A> void lk(CUstream st, CUfunction f, unsigned gx, unsigned blk, A... args) {
    void* params[] = {(void*)&args..., nullptr};
    ck(cuLaunchKernel(f, gx, 1, 1, blk, 1, 1, 0, st, params, nullptr), G_lk_name);
}

CUdeviceptr d_qkvw[NL], d_ow[NL], d_x16, d_att16, d_y, d_sink;

double bench(void (*run)(int), int reps, const char* name, double bytes_per_layer) {
    run(0);
    ckr(cudaStreamSynchronize((cudaStream_t)G_st), "warm");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    double best = 1e30;
    for (int it = 0; it < reps; it++) {
        cudaEventRecord(e0, (cudaStream_t)G_st);
        for (int L = 0; L < NL; L++) run(L);
        cudaEventRecord(e1, (cudaStream_t)G_st);
        cudaEventSynchronize(e1);
        ckr(cudaStreamSynchronize((cudaStream_t)G_st2), "sync2");
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    double per = best / NL * 1e3;
    printf("  %-30s %8.1f us/层", name, per);
    if (bytes_per_layer > 0) printf("  (%5.0f GB/s)", bytes_per_layer / (per * 1e-6) / 1e9);
    printf("\n");
    return per;
}

void r_qkv_cold(int L) { lk(G_st, F_qkv, (QKV_N + 1) / 2, 64, d_qkvw[L], RB_D, D, QKV_N, d_x16, d_y); }
void r_qkv_warm(int) { lk(G_st, F_qkv, (QKV_N + 1) / 2, 64, d_qkvw[0], RB_D, D, QKV_N, d_x16, d_y); }
void r_o_warm(int) { lk(G_st, F_osk, D, 128, d_ow[0], RB_O, O_K, D, d_att16, d_y); }

long long G_dcyc = 0;
int G_mode = 0; // 0 无预取 1 等待窗预取qkv 2 再加 stream2 预取 o
long long G_dcyc_pf = 0; // 预取模式下等待窗剩余 (总窗口约 180us 两种模式一致: 预取 ~70us + 110us vs 纯 180us)
void r_sim(int L) { // 模拟一层 decode 节奏: [等待窗(delay), 期间可预取本层 qkv] -> qkv gemv (+stream2 预取 o) -> o gemv
    int c = L % NL;
    if (G_mode >= 1) k_prefetch<<<1664, 256, 0, (cudaStream_t)G_st>>>((const uint4*)d_qkvw[c], (uint64_t)QKV_N * RB_D / 16, (uint4*)d_sink);
    k_delay<<<1, 32, 0, (cudaStream_t)G_st>>>(G_mode >= 1 ? G_dcyc_pf : G_dcyc);
    if (G_mode >= 2) k_prefetch<<<1664, 256, 0, (cudaStream_t)G_st2>>>((const uint4*)d_ow[c], (uint64_t)D * RB_O / 16, (uint4*)d_sink);
    G_lk_name = "qkv";
    lk(G_st, F_qkv, (QKV_N + 1) / 2, 64, d_qkvw[c], RB_D, D, QKV_N, d_x16, d_y);
    G_lk_name = "osk";
    lk(G_st, F_osk, D, 128, d_ow[c], RB_O, O_K, D, d_att16, d_y);
}

int main(int argc, char** argv) {
    ckr(cudaFree(0), "init");
    int l2 = 0, pl2 = 0;
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
    cudaDeviceGetAttribute(&pl2, cudaDevAttrMaxPersistingL2CacheSize, 0);
    printf("L2 = %.1f MB, 可持久化上限 %.1f MB; qkv 93.8MB / o 56.6MB\n", l2 / 1e6, pl2 / 1e6);
    char exe[4096] = {}, fb[4096];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    for (ssize_t i = el - 1; i >= 0; i--) if (exe[i] == '/') { exe[i] = 0; break; }
    snprintf(fb, sizeof(fb), "%s/../src/cmake_build/kernels.fatbin", exe);
    CUmodule mod;
    ck(cuModuleLoad(&mod, argc > 1 ? argv[1] : fb), "cuModuleLoad");
    ck(cuModuleGetFunction(&F_qkv, mod, "k_gemv2_q4k"), "k_gemv2_q4k");
    ck(cuModuleGetFunction(&F_osk, mod, "k_gemv2_q4k_sk"), "k_gemv2_q4k_sk");
    ck(cuStreamCreate(&G_st, CU_STREAM_NON_BLOCKING), "st");
    ck(cuStreamCreate(&G_st2, CU_STREAM_NON_BLOCKING), "st2");
    uint64_t qb = (uint64_t)QKV_N * RB_D, ob = (uint64_t)D * RB_O;
    for (int i = 0; i < NL; i++) {
        ck(cuMemAlloc(&d_qkvw[i], qb), "a1");
        ck(cuMemAlloc(&d_ow[i], ob), "a2");
        ck(cuMemsetD8(d_qkvw[i], 0x5a, qb), "m1");
        ck(cuMemsetD8(d_ow[i], 0xa5, ob), "m2");
    }
    ck(cuMemAlloc(&d_x16, D * 2), "a3");
    ck(cuMemAlloc(&d_att16, O_K * 2), "a4");
    ck(cuMemAlloc(&d_y, (uint64_t)QKV_N * 4), "a5");
    ck(cuMemAlloc(&d_sink, 4096), "a6");
    ck(cuMemsetD8(d_x16, 0, D * 2), "m3");
    ck(cuMemsetD8(d_att16, 0, O_K * 2), "m4");
    ck(cuCtxSynchronize(), "sync0");
    // 把探针自己的 prefetch/delay kernel 编进来: 用运行时 API 启动 (同一 context)
    printf("gemv 冷/暖 (L2 命中) 对照:\n");
    bench(r_qkv_cold, 8, "qkv 冷 (12 份轮换)", (double)qb);
    bench(r_qkv_warm, 8, "qkv 暖 (同一份反复)", (double)qb);
    bench(r_o_warm, 8, "o 暖 (同一份反复)", (double)ob);
    // 模拟 decode 节奏
    int freq = 0;
    cudaDeviceGetAttribute(&freq, cudaDevAttrClockRate, 0); // kHz
    G_dcyc = (long long)(180.0 * freq / 1000.0); // 总等待窗 ~180us (真实 NPU 回合 ~178us)
    G_dcyc_pf = (long long)(110.0 * freq / 1000.0); // 预取 ~70us 占掉一部分, 窗口总量两种模式一致
    printf("模拟每层 [等待窗 180us (预取占其中 ~70us) + qkv + o], 看模式间差值:\n");
    G_mode = 0;
    double t0 = bench(r_sim, 8, "无预取", 0);
    G_mode = 1;
    double t1 = bench(r_sim, 8, "等待窗预取 qkv", 0);
    G_mode = 2;
    double t2 = bench(r_sim, 8, "+stream2 预取 o", 0);
    printf("差值: 预取qkv 省 %.1f us/层, 再加o 共省 %.1f us/层\n", t0 - t1, t0 - t2);
    ckr(cudaGetLastError(), "尾检");
    return 0;
}
