// 显存读带宽探针: ① 纯连续读峰值 ② 模拟 k_attn_dec_mma 的 KV 访存模式 (同 grid/布局, 无计算) ③ 模式+每tile两次sync
// 编译: nvcc -O3 -std=c++17 -arch=sm_120 -o probe_bw probe_bw.cu
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>

constexpr int HD = 192, VHD = 128, KV_H = 8;

__global__ void k_peak(const uint4* p, uint64_t n4, uint4* sink) {
    uint4 acc = {0, 0, 0, 0};
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (uint64_t)gridDim.x * blockDim.x) {
        uint4 w = p[i];
        acc.x ^= w.x; acc.y ^= w.y; acc.z ^= w.z; acc.w ^= w.w;
    }
    if (acc.x == 0xdeadbeef && acc.y == 0x12345678) *sink = acc;
}

template <int SYNC>
__global__ void __launch_bounds__(128) k_pat(const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, int n, int nseg, uint4* sink) {
    int tid = threadIdx.x, kvh = blockIdx.x, seg = blockIdx.y;
    int len = n;
    int segl = ((len + nseg - 1) / nseg + 7) & ~7;
    int i0 = seg * segl;
    if (i0 >= len) return;
    int slen = len - i0 < segl ? len - i0 : segl;
    uint4 acc = {0, 0, 0, 0};
    for (int tb = 0; tb < slen; tb += 16) {
        int tl = slen - tb < 16 ? slen - tb : 16;
        for (int i = tid; i < 16 * (HD / 16); i += 128) { // K tile: 与真 kernel 相同的下标
            int kr = i / (HD / 16), g = i % (HD / 16);
            if (kr < tl) {
                int slot = i0 + tb + kr;
                uint4 w = ((const uint4*)(kq + ((uint64_t)slot * KV_H + kvh) * HD))[g];
                acc.x ^= w.x; acc.y ^= w.y; acc.z ^= w.z; acc.w ^= w.w;
                acc.x ^= __half_as_ushort(ks[(uint64_t)slot * (KV_H * HD / 32) + kvh * (HD / 32) + (g >> 1)]);
            }
        }
        if (SYNC) __syncthreads();
        { // V tile
            int kr = tid >> 3, g = tid & 7;
            if (kr < tl) {
                int slot = i0 + tb + kr;
                uint4 w = ((const uint4*)(vq + ((uint64_t)slot * KV_H + kvh) * VHD))[g];
                acc.x ^= w.x; acc.y ^= w.y; acc.z ^= w.z; acc.w ^= w.w;
                acc.y ^= __half_as_ushort(vs[(uint64_t)slot * (KV_H * VHD / 32) + kvh * (VHD / 32) + (g >> 1)]);
            }
        }
        if (SYNC) __syncthreads();
    }
    if (acc.x == 0xdeadbeef && acc.y == 0x12345678) sink[seg * KV_H + kvh] = acc;
}

double bench(void (*launch)(void*), void* arg, double bytes) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    launch(arg);
    cudaError_t e = cudaDeviceSynchronize(); // 预热
    if (e || (e = cudaGetLastError())) { printf("  ❌ 预热失败: %s\n", cudaGetErrorString(e)); return 0; }
    double best = 1e30;
    for (int it = 0; it < 5; it++) {
        cudaEventRecord(e0);
        launch(arg);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    printf("  %.3f ms, %.0f GB/s\n", best, bytes / (best * 1e-3) / 1e9);
    return best;
}

uint8_t *G_kq, *G_vq;
__half *G_ks, *G_vs;
uint4 *G_sink;
int G_n = 983041, G_nseg = 64, G_syncv = 0, G_nblk = 1248, G_nthr = 256;
uint64_t G_total;

uint64_t G_kqb;
void run_peak(void*) { k_peak<<<G_nblk, G_nthr>>>((const uint4*)G_kq, G_kqb / 16, G_sink); }
void run_pat(void*) {
    dim3 g(KV_H, G_nseg);
    if (G_syncv) k_pat<1><<<g, 128>>>(G_kq, G_ks, G_vq, G_vs, G_n, G_nseg, G_sink);
    else k_pat<0><<<g, 128>>>(G_kq, G_ks, G_vq, G_vs, G_n, G_nseg, G_sink);
}

int main() {
    uint64_t kqb = (uint64_t)G_n * KV_H * HD, ksb = (uint64_t)G_n * KV_H * (HD / 32) * 2;
    uint64_t vqb = (uint64_t)G_n * KV_H * VHD, vsb = (uint64_t)G_n * KV_H * (VHD / 32) * 2;
    G_total = kqb + ksb + vqb + vsb; G_kqb = kqb;
    printf("n=%d, KV 一层 = %.3f GB\n", G_n, G_total / 1e9);
    cudaMalloc(&G_kq, kqb); cudaMalloc(&G_ks, ksb); cudaMalloc(&G_vq, vqb); cudaMalloc(&G_vs, vsb);
    cudaMalloc(&G_sink, 4096);
    cudaMemset(G_kq, 0x5a, kqb); cudaMemset(G_ks, 0x3c, ksb); cudaMemset(G_vq, 0xa5, vqb); cudaMemset(G_vs, 0x3c, vsb);
    printf("峰值连续读 (1248 block x 256 thr):\n"); bench(run_peak, 0, (double)kqb);
    G_nblk = 512; G_nthr = 128;
    printf("连续读 512 block x 128 thr (同 attn 并行度):\n"); bench(run_peak, 0, (double)kqb);
    G_nblk = 1248; G_nthr = 256;
    for (int nseg : {64, 128, 192}) {
        G_nseg = nseg; G_syncv = 0;
        printf("KV 模式 无sync NSEG=%d (%d block):\n", nseg, nseg * KV_H); bench(run_pat, 0, (double)G_total);
        G_syncv = 1;
        printf("KV 模式 +2sync/tile NSEG=%d:\n", nseg); bench(run_pat, 0, (double)G_total);
    }
    cudaError_t e = cudaGetLastError();
    if (e) printf("❌ CUDA 错误: %s\n", cudaGetErrorString(e));
    return 0;
}
