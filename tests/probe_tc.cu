// tensor core 峰值探针: m16n8k16 f16xf16+f32acc 的实测吞吐 (独立累加链打满流水)
// 编译: nvcc -O3 -std=c++17 -arch=sm_120 -o probe_tc probe_tc.cu
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>

__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816h(uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { // f16 累加版
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256) k_tc16(int iters, float* sink) {
    uint32_t a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = a0 + 4, b1 = a0 + 5;
    uint32_t c[8][2] = {};
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int ch = 0; ch < 8; ch++) mma16816h(c[ch][0], c[ch][1], a0, a1, a2, a3, b0, b1);
    uint32_t acc = 0;
#pragma unroll
    for (int ch = 0; ch < 8; ch++) acc ^= c[ch][0] ^ c[ch][1];
    if (acc == 0xdeadbeefu) *sink = 1.0f;
}

__device__ __forceinline__ void mma16832i8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16832f8(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256) k_tci8(int iters, float* sink) {
    uint32_t a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = a0 + 4, b1 = a0 + 5;
    int32_t c[8][4] = {};
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int ch = 0; ch < 8; ch++) mma16832i8(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
    int32_t acc = 0;
#pragma unroll
    for (int ch = 0; ch < 8; ch++) acc ^= c[ch][0] ^ c[ch][1] ^ c[ch][2] ^ c[ch][3];
    if (acc == 123456789) *sink = 1.0f;
}

__global__ void __launch_bounds__(256) k_tcf8(int iters, float* sink) {
    uint32_t a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = a0 + 4, b1 = a0 + 5;
    float c[8][4] = {};
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int ch = 0; ch < 8; ch++) mma16832f8(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
    float acc = 0;
#pragma unroll
    for (int ch = 0; ch < 8; ch++) acc += c[ch][0] + c[ch][1] + c[ch][2] + c[ch][3];
    if (acc == 12345.678f) *sink = acc;
}

__global__ void __launch_bounds__(256) k_tc(int iters, float* sink) {
    uint32_t a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = a0 + 4, b1 = a0 + 5;
    float c[8][4] = {}; // 8 条独立累加链
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int ch = 0; ch < 8; ch++) mma16816(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
    float acc = 0;
#pragma unroll
    for (int ch = 0; ch < 8; ch++) acc += c[ch][0] + c[ch][1] + c[ch][2] + c[ch][3];
    if (acc == 12345.678f) *sink = acc;
}

int main() {
    float* sink;
    cudaMalloc(&sink, 4);
    int sm;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
    const char* names[4] = {"f16+f32acc k16", "f16+f16acc k16", "int8 k32", "fp8e4m3+f32acc k32"};
    for (int kind = 0; kind < 4; kind++) {
        int blocks = sm;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        int iters = 500000;
        void (*ks[4])(int, float*) = {k_tc, k_tc16, k_tci8, k_tcf8};
        ks[kind]<<<blocks, 256>>>(10000, sink);
        cudaDeviceSynchronize(); // 预热
        cudaError_t we = cudaGetLastError();
        if (we) { printf("%s: ❌ %s\n", names[kind], cudaGetErrorString(we)); continue; }
        cudaEventRecord(e0);
        ks[kind]<<<blocks, 256>>>(iters, sink);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        double k = kind >= 2 ? 32.0 : 16.0;
        double flop = (double)blocks * 8 /*warp*/ * iters * 8 /*链*/ * (16.0 * 8 * k * 2);
        printf("%s: %.2f ms, %.1f T/s\n", names[kind], ms, flop / (ms * 1e-3) / 1e12);
    }
    cudaError_t e = cudaGetLastError();
    if (e) printf("❌ CUDA 错误: %s\n", cudaGetErrorString(e));
    return 0;
}
