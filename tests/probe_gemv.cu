// q4_K decode gemv 带宽探针: 复刻引擎 k_gemv2_q4k (qkv 27136x6144) / k_gemv2_q4k_sk (o 6144x16384) 基线 + 优化变体 A/B
// 权重 NL 份轮换避免 L2 复用 (单层 93.8/56.6MB 接近 L2 容量); 正确性 = 变体 vs 基线 (保持每行累加顺序, 期望逐位一致)
// 编译: nvcc -O3 -std=c++17 -arch=sm_120 -o probe_gemv probe_gemv.cu
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cuda_fp16.h>

constexpr int D = 6144, QKV_N = 27136, O_K = 16384;
constexpr uint64_t RB_D = (uint64_t)D / 256 * 144, RB_O = (uint64_t)O_K / 256 * 144; // 3456 / 9216
constexpr int NL = 12; // 权重副本数 (12 x 150.4MB = 1.8GB)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void b4h(uint32_t v, half2 off, half2* w) {
    uint32_t lo = __byte_perm(v, 0x64646464u, 0x5140), hi = __byte_perm(v, 0x64646464u, 0x5342);
    w[0] = __hsub2(*(half2*)&lo, off);
    w[1] = __hsub2(*(half2*)&hi, off);
}
__device__ __forceinline__ void scale_min_k4_bl(uint4 hd, int j, float& d1, float& m1) {
    uint32_t s = j < 4 ? hd.y & 0x3F3F3F3Fu : (hd.w & 0x0F0F0F0Fu) | ((hd.y >> 2) & 0x30303030u);
    uint32_t m = j < 4 ? hd.z & 0x3F3F3F3Fu : ((hd.w >> 4) & 0x0F0F0F0Fu) | ((hd.z >> 2) & 0x30303030u);
    int b = (j & 3) * 8;
    d1 = __half2float(__ushort_as_half((uint16_t)hd.x)) * (float)((s >> b) & 0xFF);
    m1 = __half2float(__ushort_as_half((uint16_t)(hd.x >> 16))) * (float)((m >> b) & 0xFF);
}

// ---- 基线 (引擎 gemv2_row<false> 原样) ----
__device__ __forceinline__ float gemv2_row(const uint8_t* wr, const __half* x, int sb0, int sb1) {
    int lane = threadIdx.x & 31, j = lane & 7;
    float acc = 0;
#pragma unroll 2
    for (int sb = sb0 + (lane >> 3); sb < sb1; sb += 4) {
        const uint8_t* b = wr + (size_t)sb * 144;
        uint4 hd = *(const uint4*)b;
        float d1, m1;
        scale_min_k4_bl(hd, j, d1, m1);
        const uint4* qp = (const uint4*)(b + 16 + 32 * (j >> 1));
        uint4 qa = qp[0], qb = qp[1];
        uint32_t qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        int sh = (j & 1) * 4;
        const half2 off = __float2half2_rn(1024.0f);
        half2 w[16];
#pragma unroll
        for (int i = 0; i < 8; i++) b4h((qv[i] >> sh) & 0x0F0F0F0Fu, off, w + 2 * i);
        const uint4* xa = (const uint4*)(x + sb * 256 + j * 32);
        half2 xv[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            uint4 v = xa[i];
            xv[4 * i] = *(half2*)&v.x, xv[4 * i + 1] = *(half2*)&v.y, xv[4 * i + 2] = *(half2*)&v.z, xv[4 * i + 3] = *(half2*)&v.w;
        }
        float ps[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            half2 s2 = __hmul2(w[4 * c], xv[4 * c]);
            s2 = __hfma2(w[4 * c + 1], xv[4 * c + 1], s2);
            s2 = __hfma2(w[4 * c + 2], xv[4 * c + 2], s2);
            s2 = __hfma2(w[4 * c + 3], xv[4 * c + 3], s2);
            ps[c] = __low2float(s2) + __high2float(s2);
        }
        half2 sx = __hadd2(xv[0], xv[1]);
#pragma unroll
        for (int i = 2; i < 16; i++) sx = __hadd2(sx, xv[i]);
        acc += d1 * ((ps[0] + ps[1]) + (ps[2] + ps[3])) - m1 * (__low2float(sx) + __high2float(sx));
    }
    return warp_sum(acc);
}

__global__ void __launch_bounds__(64, 18) k_qkv_v0(const uint8_t* W, uint64_t rb, int n, const __half* x, float* y) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = gemv2_row(W + (size_t)row * rb, x, 0, D / 256);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}
__global__ void __launch_bounds__(128, 9) k_o_v0(const uint8_t* W, uint64_t rb, int n, const __half* x, float* y) {
    __shared__ float red[4];
    int row = blockIdx.x, wp = threadIdx.x >> 5, c = O_K / 1024;
    if (row >= n) return;
    float acc = gemv2_row(W + (size_t)row * rb, x, wp * c, (wp + 1) * c);
    if ((threadIdx.x & 31) == 0) red[wp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (red[0] + red[1]) + (red[2] + red[3]);
}

// ---- 变体公共件: 寄存器化迭代 (load 与 compute 拆开) ----
template <bool LDCS> __device__ __forceinline__ uint4 ldw(const uint4* p) {
    if constexpr (LDCS) return __ldcs(p);
    return *p;
}
struct IterW { uint4 hd, qa, qb; }; // 一个 lane 一次迭代的权重 (16B scale/min + 32B q)
struct IterX { uint4 x0, x1, x2, x3; }; // 对应 64B x

template <bool LDCS> __device__ __forceinline__ void ld_w(const uint8_t* wr, int sb, int j, IterW& w) {
    const uint8_t* b = wr + (size_t)sb * 144;
    w.hd = ldw<LDCS>((const uint4*)b);
    const uint4* qp = (const uint4*)(b + 16 + 32 * (j >> 1));
    w.qa = ldw<LDCS>(qp);
    w.qb = ldw<LDCS>(qp + 1);
}
__device__ __forceinline__ void ld_x(const __half* x, int sb, int j, IterX& xr) {
    const uint4* xa = (const uint4*)(x + sb * 256 + j * 32);
    xr.x0 = xa[0], xr.x1 = xa[1], xr.x2 = xa[2], xr.x3 = xa[3];
}
__device__ __forceinline__ float iter_compute(const IterW& w, const IterX& xr, int j) { // 与基线同math同序
    float d1, m1;
    scale_min_k4_bl(w.hd, j, d1, m1);
    uint32_t qv[8] = {w.qa.x, w.qa.y, w.qa.z, w.qa.w, w.qb.x, w.qb.y, w.qb.z, w.qb.w};
    int sh = (j & 1) * 4;
    const half2 off = __float2half2_rn(1024.0f);
    half2 wv[16];
#pragma unroll
    for (int i = 0; i < 8; i++) b4h((qv[i] >> sh) & 0x0F0F0F0Fu, off, wv + 2 * i);
    const uint4 xs[4] = {xr.x0, xr.x1, xr.x2, xr.x3};
    half2 xv[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint4 v = xs[i];
        xv[4 * i] = *(half2*)&v.x, xv[4 * i + 1] = *(half2*)&v.y, xv[4 * i + 2] = *(half2*)&v.z, xv[4 * i + 3] = *(half2*)&v.w;
    }
    float ps[4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
        half2 s2 = __hmul2(wv[4 * c], xv[4 * c]);
        s2 = __hfma2(wv[4 * c + 1], xv[4 * c + 1], s2);
        s2 = __hfma2(wv[4 * c + 2], xv[4 * c + 2], s2);
        s2 = __hfma2(wv[4 * c + 3], xv[4 * c + 3], s2);
        ps[c] = __low2float(s2) + __high2float(s2);
    }
    half2 sx = __hadd2(xv[0], xv[1]);
#pragma unroll
    for (int i = 2; i < 16; i++) sx = __hadd2(sx, xv[i]);
    return d1 * ((ps[0] + ps[1]) + (ps[2] + ps[3])) - m1 * (__low2float(sx) + __high2float(sx));
}

// 变体A: 寄存器预取流水 (单行; 下一迭代 W+x 的 GM 读与本迭代计算重叠)
template <bool LDCS> __device__ __forceinline__ float row_dot_pf(const uint8_t* wr, const __half* x, int sb0, int sb1) {
    int lane = threadIdx.x & 31, j = lane & 7;
    int sb = sb0 + (lane >> 3);
    IterW w;
    IterX xr;
    ld_w<LDCS>(wr, sb, j, w);
    ld_x(x, sb, j, xr);
    float acc = 0;
    for (;;) {
        int nsb = sb + 4;
        IterW nw;
        IterX nx;
        if (nsb < sb1) {
            ld_w<LDCS>(wr, nsb, j, nw);
            ld_x(x, nsb, j, nx);
        }
        acc += iter_compute(w, xr, j);
        if (nsb >= sb1) break;
        w = nw, xr = nx, sb = nsb;
    }
    return warp_sum(acc);
}
template <bool LDCS> __global__ void __launch_bounds__(64) k_qkv_pf(const uint8_t* W, uint64_t rb, int n, const __half* x, float* y) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = row_dot_pf<LDCS>(W + (size_t)row * rb, x, 0, D / 256);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}
template <bool LDCS> __global__ void __launch_bounds__(128) k_o_pf(const uint8_t* W, uint64_t rb, int n, const __half* x, float* y) {
    __shared__ float red[4];
    int row = blockIdx.x, wp = threadIdx.x >> 5, c = O_K / 1024;
    if (row >= n) return;
    float acc = row_dot_pf<LDCS>(W + (size_t)row * rb, x, wp * c, (wp + 1) * c);
    if ((threadIdx.x & 31) == 0) red[wp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (red[0] + red[1]) + (red[2] + red[3]);
}

// 变体B: 每 warp 两行 (x 读一次喂两行, W 流 2 路), PFW 再叠加只对 W 的寄存器预取
template <bool LDCS, bool PFW> __device__ __forceinline__ void row2_dot(const uint8_t* wr0, const uint8_t* wr1, const __half* x, int sb0, int sb1, float& o0, float& o1) {
    int lane = threadIdx.x & 31, j = lane & 7;
    int sb = sb0 + (lane >> 3);
    IterW w0, w1;
    if (PFW) {
        ld_w<LDCS>(wr0, sb, j, w0);
        ld_w<LDCS>(wr1, sb, j, w1);
    }
    float acc0 = 0, acc1 = 0;
    for (; sb < sb1; sb += 4) {
        IterX xr;
        ld_x(x, sb, j, xr);
        if (!PFW) {
            ld_w<LDCS>(wr0, sb, j, w0);
            ld_w<LDCS>(wr1, sb, j, w1);
        }
        IterW nw0, nw1;
        if (PFW && sb + 4 < sb1) {
            ld_w<LDCS>(wr0, sb + 4, j, nw0);
            ld_w<LDCS>(wr1, sb + 4, j, nw1);
        }
        acc0 += iter_compute(w0, xr, j);
        acc1 += iter_compute(w1, xr, j);
        if (PFW) w0 = nw0, w1 = nw1;
    }
    o0 = warp_sum(acc0);
    o1 = warp_sum(acc1);
}
template <bool LDCS, bool PFW> __global__ void __launch_bounds__(64) k_qkv_2r(const uint8_t* W, uint64_t rb, int n, const __half* x, float* y) {
    int rp = blockIdx.x * 2 + (threadIdx.x >> 5); // 行对
    if (rp * 2 >= n) return;
    const uint8_t* wr0 = W + (size_t)(rp * 2) * rb;
    float o0, o1;
    row2_dot<LDCS, PFW>(wr0, wr0 + rb, x, 0, D / 256, o0, o1);
    if ((threadIdx.x & 31) == 0) {
        y[rp * 2] = o0;
        if (rp * 2 + 1 < n) y[rp * 2 + 1] = o1;
    }
}
template <bool LDCS, bool PFW> __global__ void __launch_bounds__(128) k_o_2r(const uint8_t* W, uint64_t rb, int n, const __half* x, float* y) {
    __shared__ float red[8];
    int rp = blockIdx.x, wp = threadIdx.x >> 5, c = O_K / 1024;
    if (rp * 2 >= n) return;
    const uint8_t* wr0 = W + (size_t)(rp * 2) * rb;
    float o0, o1;
    row2_dot<LDCS, PFW>(wr0, wr0 + rb, x, wp * c, (wp + 1) * c, o0, o1);
    if ((threadIdx.x & 31) == 0) red[wp * 2] = o0, red[wp * 2 + 1] = o1;
    __syncthreads();
    if (threadIdx.x == 0) {
        y[rp * 2] = (red[0] + red[2]) + (red[4] + red[6]);
        if (rp * 2 + 1 < n) y[rp * 2 + 1] = (red[1] + red[3]) + (red[5] + red[7]);
    }
}

// 纯访存模式上限: 与基线相同的地址流 (hd + 2xq uint4 + 4xX uint4), 只 XOR 不计算
__global__ void __launch_bounds__(64) k_qkv_pat(const uint8_t* W, uint64_t rb, int n, const __half* x, float* y) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    int lane = threadIdx.x & 31, j = lane & 7;
    const uint8_t* wr = W + (size_t)row * rb;
    uint4 acc = {0, 0, 0, 0};
    for (int sb = lane >> 3; sb < D / 256; sb += 4) {
        const uint8_t* b = wr + (size_t)sb * 144;
        uint4 hd = *(const uint4*)b;
        const uint4* qp = (const uint4*)(b + 16 + 32 * (j >> 1));
        uint4 qa = qp[0], qb = qp[1];
        const uint4* xa = (const uint4*)(x + sb * 256 + j * 32);
        uint4 x0 = xa[0], x1 = xa[1], x2 = xa[2], x3 = xa[3];
        acc.x ^= hd.x ^ qa.x ^ qb.x ^ x0.x ^ x1.x ^ x2.x ^ x3.x;
        acc.y ^= hd.y ^ qa.y ^ qb.y ^ x0.y ^ x1.y ^ x2.y ^ x3.y;
        acc.z ^= hd.z ^ qa.z ^ qb.z ^ x0.z ^ x1.z ^ x2.z ^ x3.z;
        acc.w ^= hd.w ^ qa.w ^ qb.w ^ x0.w ^ x1.w ^ x2.w ^ x3.w;
    }
    if (acc.x == 0xdeadbeef && acc.y == 0x12345678) y[row] = (float)acc.z;
}

// ---- host ----
uint8_t* G_qkvw[NL];
uint8_t* G_ow[NL];
__half *G_x, *G_att;
float *G_y, *G_yref, *G_yref_o;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    printf("❌ %s: %s\n", what, cudaGetErrorString(e));
    exit(1);
}

uint64_t G_rng = 0x9e3779b97f4a7c15ull;
uint32_t rnd() { G_rng ^= G_rng << 13, G_rng ^= G_rng >> 7, G_rng ^= G_rng << 17; return (uint32_t)G_rng; }

void fill_w(uint8_t* h, uint64_t bytes) { // 每 144B 超块: d/dmin 用小正常 half, 其余随机字节
    for (uint64_t p = 0; p < bytes; p += 4) *(uint32_t*)(h + p) = rnd();
    for (uint64_t b = 0; b < bytes; b += 144) {
        *(__half*)(h + b) = __float2half(1e-3f + (rnd() & 1023) * 1e-6f);
        *(__half*)(h + b + 2) = __float2half(1e-3f + (rnd() & 1023) * 1e-6f);
    }
}

double bench(void (*run)(int), int reps, double bytes_per_rep, const char* name) { // run(L) 发射一层, 一个 rep = NL 层轮换
    for (int L = 0; L < NL; L++) run(L);
    ck(cudaDeviceSynchronize(), "预热");
    ck(cudaGetLastError(), "预热err");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    double best = 1e30;
    for (int it = 0; it < reps; it++) {
        cudaEventRecord(e0);
        for (int L = 0; L < NL; L++) run(L);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    double per = best / NL;
    printf("  %-22s %8.1f us/层  %7.0f GB/s\n", name, per * 1e3, bytes_per_rep / NL / (per * 1e-3) / 1e9);
    return per;
}

float max_rel(const float* a, const float* b, int n) { // b vs a 最大相对误差 (量级取全局最大)
    float mag = 1e-20f, md = 0;
    for (int i = 0; i < n; i++) mag = fmaxf(mag, fabsf(a[i]));
    for (int i = 0; i < n; i++) md = fmaxf(md, fabsf(a[i] - b[i]));
    return md / mag;
}

float* G_hy;
template <class K> float check_qkv(K kern, unsigned grid, unsigned blk) { // 变体跑副本0, 与基线 y_ref 对比
    cudaMemset(G_y, 0, (uint64_t)QKV_N * 4);
    kern<<<grid, blk>>>(G_qkvw[0], RB_D, QKV_N, G_x, G_y);
    ck(cudaDeviceSynchronize(), "check");
    ck(cudaGetLastError(), "checkerr");
    static float* hy = (float*)malloc((uint64_t)QKV_N * 4);
    cudaMemcpy(hy, G_y, (uint64_t)QKV_N * 4, cudaMemcpyDeviceToHost);
    return max_rel(G_hy, hy, QKV_N);
}
float* G_hy_o;
template <class K> float check_o(K kern, unsigned grid, unsigned blk) {
    cudaMemset(G_y, 0, (uint64_t)D * 4);
    kern<<<grid, blk>>>(G_ow[0], RB_O, D, G_att, G_y);
    ck(cudaDeviceSynchronize(), "check_o");
    ck(cudaGetLastError(), "check_o_err");
    static float* hy = (float*)malloc((uint64_t)D * 4);
    cudaMemcpy(hy, G_y, (uint64_t)D * 4, cudaMemcpyDeviceToHost);
    return max_rel(G_hy_o, hy, D);
}

void r_qkv_v0(int L) { k_qkv_v0<<<(QKV_N + 1) / 2, 64>>>(G_qkvw[L], RB_D, QKV_N, G_x, G_y); }
void r_qkv_pat(int L) { k_qkv_pat<<<(QKV_N + 1) / 2, 64>>>(G_qkvw[L], RB_D, QKV_N, G_x, G_y); }
void r_qkv_pf(int L) { k_qkv_pf<false><<<(QKV_N + 1) / 2, 64>>>(G_qkvw[L], RB_D, QKV_N, G_x, G_y); }
void r_qkv_pf_cs(int L) { k_qkv_pf<true><<<(QKV_N + 1) / 2, 64>>>(G_qkvw[L], RB_D, QKV_N, G_x, G_y); }
void r_qkv_2r(int L) { k_qkv_2r<false, false><<<(QKV_N + 3) / 4, 64>>>(G_qkvw[L], RB_D, QKV_N, G_x, G_y); }
void r_qkv_2r_pf(int L) { k_qkv_2r<false, true><<<(QKV_N + 3) / 4, 64>>>(G_qkvw[L], RB_D, QKV_N, G_x, G_y); }
void r_qkv_2r_pfcs(int L) { k_qkv_2r<true, true><<<(QKV_N + 3) / 4, 64>>>(G_qkvw[L], RB_D, QKV_N, G_x, G_y); }
void r_o_v0(int L) { k_o_v0<<<D, 128>>>(G_ow[L], RB_O, D, G_att, G_y); }
void r_o_pf(int L) { k_o_pf<false><<<D, 128>>>(G_ow[L], RB_O, D, G_att, G_y); }
void r_o_pf_cs(int L) { k_o_pf<true><<<D, 128>>>(G_ow[L], RB_O, D, G_att, G_y); }
void r_o_2r(int L) { k_o_2r<false, false><<<D / 2, 128>>>(G_ow[L], RB_O, D, G_att, G_y); }
void r_o_2r_pf(int L) { k_o_2r<false, true><<<D / 2, 128>>>(G_ow[L], RB_O, D, G_att, G_y); }

int main() {
    uint64_t qkv_b = (uint64_t)QKV_N * RB_D, o_b = (uint64_t)D * RB_O;
    printf("qkv %.1fMB/层, o %.1fMB/层, %d 份轮换\n", qkv_b / 1e6, o_b / 1e6, NL);
    uint8_t* hq = (uint8_t*)malloc(qkv_b);
    uint8_t* ho = (uint8_t*)malloc(o_b);
    fill_w(hq, qkv_b);
    fill_w(ho, o_b);
    for (int L = 0; L < NL; L++) {
        ck(cudaMalloc(&G_qkvw[L], qkv_b), "malloc qkv");
        ck(cudaMalloc(&G_ow[L], o_b), "malloc o");
        cudaMemcpy(G_qkvw[L], hq, qkv_b, cudaMemcpyHostToDevice);
        cudaMemcpy(G_ow[L], ho, o_b, cudaMemcpyHostToDevice);
    }
    ck(cudaMalloc(&G_x, D * 2), "malloc x");
    ck(cudaMalloc(&G_att, O_K * 2), "malloc att");
    ck(cudaMalloc(&G_y, (uint64_t)QKV_N * 4), "malloc y");
    __half* hx = (__half*)malloc(O_K * 2);
    for (int i = 0; i < O_K; i++) hx[i] = __float2half(((int)(rnd() & 2047) - 1024) / 1024.0f);
    cudaMemcpy(G_x, hx, D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(G_att, hx, O_K * 2, cudaMemcpyHostToDevice);
    // 基线参考输出
    G_hy = (float*)malloc((uint64_t)QKV_N * 4);
    G_hy_o = (float*)malloc((uint64_t)D * 4);
    k_qkv_v0<<<(QKV_N + 1) / 2, 64>>>(G_qkvw[0], RB_D, QKV_N, G_x, G_y);
    ck(cudaDeviceSynchronize(), "ref");
    cudaMemcpy(G_hy, G_y, (uint64_t)QKV_N * 4, cudaMemcpyDeviceToHost);
    k_o_v0<<<D, 128>>>(G_ow[0], RB_O, D, G_att, G_y);
    ck(cudaDeviceSynchronize(), "ref_o");
    cudaMemcpy(G_hy_o, G_y, (uint64_t)D * 4, cudaMemcpyDeviceToHost);
    printf("正确性 (vs 基线, 最大相对):\n");
    printf("  qkv pf      %.2e\n", check_qkv(k_qkv_pf<false>, (QKV_N + 1) / 2, 64));
    printf("  qkv pf+cs   %.2e\n", check_qkv(k_qkv_pf<true>, (QKV_N + 1) / 2, 64));
    printf("  qkv 2r      %.2e\n", check_qkv(k_qkv_2r<false, false>, (QKV_N + 3) / 4, 64));
    printf("  qkv 2r+pfw  %.2e\n", check_qkv(k_qkv_2r<false, true>, (QKV_N + 3) / 4, 64));
    printf("  qkv 2r+pfcs %.2e\n", check_qkv(k_qkv_2r<true, true>, (QKV_N + 3) / 4, 64));
    printf("  o   pf      %.2e\n", check_o(k_o_pf<false>, D, 128));
    printf("  o   pf+cs   %.2e\n", check_o(k_o_pf<true>, D, 128));
    printf("  o   2r      %.2e\n", check_o(k_o_2r<false, false>, D / 2, 128));
    printf("  o   2r+pfw  %.2e\n", check_o(k_o_2r<false, true>, D / 2, 128));
    printf("qkv (93.8MB x %d):\n", NL);
    bench(r_qkv_pat, 10, (double)qkv_b * NL, "纯访存模式");
    bench(r_qkv_v0, 10, (double)qkv_b * NL, "v0 基线");
    bench(r_qkv_pf, 10, (double)qkv_b * NL, "pf 预取");
    bench(r_qkv_pf_cs, 10, (double)qkv_b * NL, "pf+ldcs");
    bench(r_qkv_2r, 10, (double)qkv_b * NL, "2行/warp");
    bench(r_qkv_2r_pf, 10, (double)qkv_b * NL, "2行+W预取");
    bench(r_qkv_2r_pfcs, 10, (double)qkv_b * NL, "2行+W预取+ldcs");
    printf("o (56.6MB x %d):\n", NL);
    bench(r_o_v0, 10, (double)o_b * NL, "v0 基线(sk)");
    bench(r_o_pf, 10, (double)o_b * NL, "pf 预取");
    bench(r_o_pf_cs, 10, (double)o_b * NL, "pf+ldcs");
    bench(r_o_2r, 10, (double)o_b * NL, "2行/block");
    bench(r_o_2r_pf, 10, (double)o_b * NL, "2行+W预取");
    ck(cudaGetLastError(), "尾检");
    return 0;
}
