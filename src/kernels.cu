// MiMo V2.6 Pro CUDA kernel (里程碑1: 正确性优先, 单 token decode), 只编译 device 代码, host 用 driver API 按名字加载
// 通用 gemv/norm/q8 系 kernel 移植自 glm5.3-mixed/kernels.cu (qwen 系 fp16 内积); 新增: GQA+SWA+sink 注意力、partial rope、q4_K embed、q6_K 反量化、W2 affine 专家 gemv
#include <cstdint>
#include <cuda_fp16.h>

namespace {

constexpr int N_HEAD = 128, KV_H = 8, HD = 192, VHD = 128, ROPE_D = 64; // GQA: 128 q 头 x192, 8 kv 头, v=128, rope 只转前 64 维
constexpr int NSEG = 16; // 注意力 flash-decoding 分段数

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(uint16_t b) { // bf16 -> f32
    uint32_t u = (uint32_t)b << 16;
    return *(float*)&u;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int NTHR> __device__ __forceinline__ float block_sum(float v, float* red) { // red: smem [NTHR/32]
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0;
#pragma unroll
    for (int i = 0; i < NTHR / 32; i++) s += red[i];
    __syncthreads();
    return s;
}

__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return *(const uint16_t*)p; }

__device__ __forceinline__ void b4h(uint32_t v, half2 off, half2* w) { // v 的 4 字节小整数拼成 half 1024+b 再减 off, 精确整数 (qwen_cuda 同款)
    uint32_t lo = __byte_perm(v, 0x64646464u, 0x5140), hi = __byte_perm(v, 0x64646464u, 0x5342);
    w[0] = __hsub2(*(half2*)&lo, off);
    w[1] = __hsub2(*(half2*)&hi, off);
}

__device__ __forceinline__ void scale_min_k4_bl(uint4 hd, int j, float& d1, float& m1) { // 无分支 scale/min: hd = 超块前 16B, 字节并行解 6bit 再选
    uint32_t s = j < 4 ? hd.y & 0x3F3F3F3Fu : (hd.w & 0x0F0F0F0Fu) | ((hd.y >> 2) & 0x30303030u);
    uint32_t m = j < 4 ? hd.z & 0x3F3F3F3Fu : ((hd.w >> 4) & 0x0F0F0F0Fu) | ((hd.z >> 2) & 0x30303030u);
    int b = (j & 3) * 8;
    d1 = __half2float(__ushort_as_half((uint16_t)hd.x)) * (float)((s >> b) & 0xFF);
    m1 = __half2float(__ushort_as_half((uint16_t)(hd.x >> 16))) * (float)((m >> b) & 0xFF);
}

__device__ __forceinline__ const uint8_t* q8_grp(const uint8_t* row, int sb) { return row + (size_t)sb * 272; } // Q8_0 重排后布局 (k_repack_q8): 每 8 块一组 272B

// qwen 系 decode gemv 行内积: 每 lane 一个 32 元素子块, 每轮 4 个超块; fp16 内积 (量化整数 half 精确),
// q4_K 把 scale/min 提出子块: d1·Σ(q·x) − m1·Σx, 每 4 项转 f32 防溢出; q8_0 是 w=q·d 再乘 x, 每 8 个乘积 half 累加后转 f32。要求 k % 1024 == 0
template <bool Q8> __device__ __forceinline__ float gemv2_row(const uint8_t* wr, int k, const __half* x, int sb0, int sb1) { // 处理超块 [sb0, sb1)
    int lane = threadIdx.x & 31, j = lane & 7;
    (void)k;
    float acc = 0;
#pragma unroll 2
    for (int sb = sb0 + (lane >> 3); sb < sb1; sb += 4) {
        half2 w[16];
        float d1 = 0, m1 = 0;
        if constexpr (Q8) {
            const uint8_t* b = q8_grp(wr, sb);
            half2 d = __half2half2(__ushort_as_half(ld16(b + 256 + j * 2)));
            uint4 qa = *(const uint4*)(b + j * 16), qb = *(const uint4*)(b + 128 + j * 16);
            uint32_t qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            const half2 off = __float2half2_rn(1152.0f); // int8 异或 0x80 后是 q+128
#pragma unroll
            for (int i = 0; i < 8; i++) {
                b4h(qv[i] ^ 0x80808080u, off, w + 2 * i);
                w[2 * i] = __hmul2(w[2 * i], d), w[2 * i + 1] = __hmul2(w[2 * i + 1], d);
            }
        } else {
            const uint8_t* b = wr + (size_t)sb * 144;
            uint4 hd = *(const uint4*)b;
            scale_min_k4_bl(hd, j, d1, m1);
            const uint4* qp = (const uint4*)(b + 16 + 32 * (j >> 1)); // 子块 2g/2g+1 共用 32B: 低/高 4 位
            uint4 qa = qp[0], qb = qp[1];
            uint32_t qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            int sh = (j & 1) * 4;
            const half2 off = __float2half2_rn(1024.0f);
#pragma unroll
            for (int i = 0; i < 8; i++) b4h((qv[i] >> sh) & 0x0F0F0F0Fu, off, w + 2 * i);
        }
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
            if constexpr (Q8) ps[c] = __half2float(__hadd(__low2half(s2), __high2half(s2)));
            else ps[c] = __low2float(s2) + __high2float(s2);
        }
        if constexpr (Q8) {
            acc += (ps[0] + ps[1]) + (ps[2] + ps[3]);
        } else {
            half2 sx = __hadd2(xv[0], xv[1]);
#pragma unroll
            for (int i = 2; i < 16; i++) sx = __hadd2(sx, xv[i]);
            acc += d1 * ((ps[0] + ps[1]) + (ps[2] + ps[3])) - m1 * (__low2float(sx) + __high2float(sx));
        }
    }
    return warp_sum(acc);
}

__device__ __forceinline__ void scale_min_k4(const uint8_t* q, int j, float& d6, float& m6) { // ggml BlockQ4K sc12 解包 (逐元素版)
    if (j < 4) {
        d6 = q[j] & 63;
        m6 = q[j + 4] & 63;
        return;
    }
    d6 = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m6 = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
}

// KV cache Q8_0 (ggml 语义: 每 32 元素块 d=amax/127 存 fp16, q=roundf(x/d)); 量化值与 scale 分两平面
__device__ __forceinline__ void q8row16(uint4 v, __half d, float* kv) { // 行内 16 字节段 (半块) -> f32 x16; w = f16(d)*q (fp16 乘)
    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    const half2 dh = __half2half2(d), off = __float2half2_rn(1152.0f);
#pragma unroll
    for (int p = 0; p < 4; p++) {
        half2 w2[2];
        b4h(ws[p] ^ 0x80808080u, off, w2); // 得到精确整数 q 的 half
        w2[0] = __hmul2(w2[0], dh);
        w2[1] = __hmul2(w2[1], dh);
        kv[p * 4] = __low2float(w2[0]);
        kv[p * 4 + 1] = __high2float(w2[0]);
        kv[p * 4 + 2] = __low2float(w2[1]);
        kv[p * 4 + 3] = __high2float(w2[1]);
    }
}

// W2 affine (mimo_int2_aff_v1 §5) 行内积: w = u*s + b, u 2bit 低位在前, s fp16@g128, b fp16@g32
// 每 lane 一个 g32 子组 (8 字节), acc += s[j/4]*Σ(u·x) + b[j]*Σx; 整 warp 一行
__device__ __forceinline__ float w2aff_row_dot(const uint8_t* u2, const uint8_t* s, const uint8_t* b, int k, const __half* x) {
    int lane = threadIdx.x & 31;
    float acc = 0;
    for (int j = lane; j < k / 32; j += 32) {
        const uint8_t* ub = u2 + j * 8;
        float su = 0, sx = 0;
#pragma unroll
        for (int bb = 0; bb < 8; bb++) {
            uint32_t v = ub[bb];
            float x0 = __half2float(x[j * 32 + bb * 4]), x1 = __half2float(x[j * 32 + bb * 4 + 1]);
            float x2 = __half2float(x[j * 32 + bb * 4 + 2]), x3 = __half2float(x[j * 32 + bb * 4 + 3]);
            su += (float)(v & 3) * x0 + (float)((v >> 2) & 3) * x1 + (float)((v >> 4) & 3) * x2 + (float)((v >> 6) & 3) * x3;
            sx += (x0 + x1) + (x2 + x3);
        }
        acc += h2f(ld16(s + (j >> 2) * 2)) * su + h2f(ld16(b + j * 2)) * sx;
    }
    return warp_sum(acc);
}

extern "C" {

// ---- 通用 gemv (glm 移植) ----

__global__ void __launch_bounds__(64, 18) k_gemv2_q4k(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = gemv2_row<false>(W + (size_t)row * rb, k, x, 0, k / 256);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}

__global__ void __launch_bounds__(64, 18) k_gemv2_q8(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = gemv2_row<true>(W + (size_t)row * rb, k, x, 0, k / 256);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}

// GLU 融合: 同输入的 gate/up 两个 q4_K gemv + silu 乘, 直接输出 h f16
__global__ void __launch_bounds__(64, 18) k_gemv2_glu(const uint8_t* Wg, const uint8_t* Wu, uint64_t rb, int k, int n, const __half* x, __half* h) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float g = gemv2_row<false>(Wg + (size_t)row * rb, k, x, 0, k / 256);
    float u = gemv2_row<false>(Wu + (size_t)row * rb, k, x, 0, k / 256);
    if ((threadIdx.x & 31) == 0) h[row] = __float2half(g / (1.0f + expf(-g)) * u);
}

// split-k 版 (小 n 矩阵): block 128 = 4 warp 对同一行按 k 切 4 段; 要求超块数是 4 的倍数
__global__ void __launch_bounds__(128, 9) k_gemv2_q4k_sk(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, float* y) {
    __shared__ float red[4];
    int row = blockIdx.x, wp = threadIdx.x >> 5, c = k / 1024;
    if (row >= n) return;
    float acc = gemv2_row<false>(W + (size_t)row * rb, k, x, wp * c, (wp + 1) * c);
    if ((threadIdx.x & 31) == 0) red[wp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (red[0] + red[1]) + (red[2] + red[3]);
}

// Q8_0 行内原地重排成 272B 组布局 (q8_grp 读取用), 加载时一次; grid 行数, 动态 smem = 行字节数
__global__ void __launch_bounds__(256) k_repack_q8(uint8_t* W, uint64_t rb) {
    extern __shared__ uint8_t old[];
    uint8_t* row = W + (size_t)blockIdx.x * rb;
    for (int p = threadIdx.x; p < (int)rb; p += 256) old[p] = row[p];
    __syncthreads();
    for (int p = threadIdx.x; p < (int)rb; p += 256) {
        int g = p / 272, r = p % 272;
        int src = r < 256 ? (g * 8 + (r & 127) / 16) * 34 + 2 + (r / 128) * 16 + (r & 15) : (g * 8 + (r - 256) / 2) * 34 + (r & 1);
        row[p] = old[src];
    }
}

// lm_head 加载时量化成 ggml Q8_0 (34B 块: fp16 d + 32 int8), 语义同 quantize_row_q8_0_ref; 每 warp 一块
__global__ void __launch_bounds__(128) k_quant_q8_0(const __half* w, uint8_t* out) {
    uint64_t g = (uint64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    float v = __half2float(w[g * 32 + lane]);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float d = a / 127.0f;
    float id = d ? 1.0f / d : 0.0f;
    uint8_t* blk = out + g * 34;
    if (lane == 0) *(__half*)blk = __float2half(d);
    blk[2 + lane] = (uint8_t)(int8_t)roundf(v * id);
}

// y[n] f32 = W(f32 [n][k]) @ x f16 (router)
__global__ void __launch_bounds__(128) k_gemv_f32w(const float* W, int k, int n, const __half* x, float* y) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const float* r = W + (uint64_t)row * k;
    float acc = 0;
    for (int i = lane; i < k; i += 32) acc += r[i] * __half2float(x[i]);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// x[n] f32 += a + red (均可空), y[n] f16 = rmsnorm(x) * w(f32); mirror 非空时把 y 的 f32 值直写映射 pinned (NPU 广播用); 单 block
__global__ void __launch_bounds__(1024) k_add_norm(float* x, const float* a, const float* red, const float* w, __half* y, float* mirror, int n, float eps) {
    __shared__ float rsm[32];
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) {
        float v = x[i] + (a ? a[i] : 0.0f) + (red ? red[i] : 0.0f);
        if (a || red) x[i] = v;
        ss += v * v;
    }
    ss = block_sum<1024>(ss, rsm);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) {
        __half h = __float2half(x[i] * inv * w[i]);
        y[i] = h;
        if (mirror) mirror[i] = __half2float(h);
    }
}

__global__ void k_copyf(float* dst, const float* src, int n) { // 设备 -> 映射 pinned 合并写
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

__global__ void k_flag(int* dst, int seq) { // 流序尾字: 前序 kernel 完成后写 seq 到映射 pinned
    __threadfence_system();
    *(volatile int*)dst = seq;
}

__global__ void k_add(float* x, const float* a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += a[i];
}

// ---- MiMo 专用 ----

// embed: q4_K 行按 token 现场反量化 -> x f32 (token 设备常驻 dyn[0]); 单 block 256 线程
__global__ void __launch_bounds__(256) k_embed_q4k(const uint8_t* E, const int* dyn, float* x, int k) {
    const uint8_t* r = E + (uint64_t)dyn[0] * (uint64_t)(k / 256) * 144;
    for (int i = threadIdx.x; i < k; i += 256) {
        const uint8_t* blk = r + (i >> 8) * 144;
        int t = i & 255, c = t >> 6, b = t & 31, hi = (t >> 5) & 1;
        int q = (blk[16 + c * 32 + b] >> (4 * hi)) & 0xF;
        float d6, m6;
        scale_min_k4(blk + 4, t >> 5, d6, m6);
        x[i] = h2f(*(const uint16_t*)blk) * d6 * q - h2f(*(const uint16_t*)(blk + 2)) * m6;
    }
}

// q6_K 整块反量化 -> f16 (lm_head 加载用, quant_format.md §8); grid n 行
__global__ void __launch_bounds__(128) k_dq_q6k_f16(const uint8_t* W, int k, __half* out) {
    const uint8_t* r = W + (uint64_t)blockIdx.x * (uint64_t)(k / 256) * 210;
    for (int i = threadIdx.x; i < k; i += 128) {
        const uint8_t* blk = r + (i >> 8) * 210;
        int c = i & 255, h = c >> 7, j = c & 127;
        int ql_nib = j < 64 ? (blk[64 * h + j] & 0x0F) : (blk[64 * h + j - 64] >> 4);
        int qh_2b = (blk[128 + 32 * h + (j & 31)] >> (2 * (j >> 5))) & 3;
        int q = (ql_nib | (qh_2b << 4)) - 32;
        float d = h2f(*(const uint16_t*)(blk + 208));
        out[(uint64_t)blockIdx.x * k + i] = __float2half(d * (float)(int8_t)blk[192 + c / 16] * q);
    }
}

// rope + KV 入缓存 (Q8_0): qkv f32 [27136] (q 128头x192 | k 8头x192 @24576 | v 8头x128 @26112)
// rope: 前 64 维按 (i, i+32) 半折对旋转 (官方 rotate_half), inv_freq = theta^(-i/32); v 乘 attention_value_scale 后量化入缓存
// 缓存行 = pos & rsm (SWA 层 2048 槽环形 rsm=2047, 全注意力层 rsm 取大值不回绕)
// grid 34 x 128: 块 0..31 各 4 个 q 头 (warp 一头); 块 32: k 8 头 rope + 整行 Q8_0 入 K 缓存; 块 33: v 缩放量化入 V 缓存
__global__ void __launch_bounds__(128) k_rope_qkv(float* qkv, const int* dyn, float theta, float vscale, uint8_t* kq, __half* ks, uint8_t* vq, __half* vs, int rsm) {
    int b = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    int pos = dyn[1], slot = pos & rsm;
    float inv = powf(theta, -(float)lane / 32.0f);
    float c = cosf(pos * inv), s = sinf(pos * inv);
    if (b < 32) {
        float* r = qkv + (b * 4 + wp) * HD;
        float x0 = r[lane], x1 = r[lane + 32];
        r[lane] = x0 * c - x1 * s;
        r[lane + 32] = x1 * c + x0 * s;
        return;
    }
    if (b == 32) {
        for (int h = wp; h < KV_H; h += 4) { // k rope (每 warp 2 头)
            float* r = qkv + N_HEAD * HD + h * HD;
            float x0 = r[lane], x1 = r[lane + 32];
            r[lane] = x0 * c - x1 * s;
            r[lane + 32] = x1 * c + x0 * s;
        }
        __syncthreads();
        const float* src = qkv + N_HEAD * HD;
        uint8_t* krow = kq + (uint64_t)slot * KV_H * HD;
        __half* srow = ks + (uint64_t)slot * (KV_H * HD / 32);
        for (int blk = threadIdx.x; blk < KV_H * HD / 32; blk += 128) { // 每线程一个 Q8_0 块
            float amax = 0;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(src[blk * 32 + i]));
            float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            srow[blk] = __float2half(d);
            for (int i = 0; i < 32; i++) krow[blk * 32 + i] = (uint8_t)(int8_t)roundf(src[blk * 32 + i] * id);
        }
        return;
    }
    const float* src = qkv + N_HEAD * HD + KV_H * HD; // b == 33: v 缩放 + 量化
    uint8_t* vrow = vq + (uint64_t)slot * KV_H * VHD;
    __half* srow = vs + (uint64_t)slot * (KV_H * VHD / 32);
    for (int blk = threadIdx.x; blk < KV_H * VHD / 32; blk += 128) {
        float v2[32], amax = 0;
        for (int i = 0; i < 32; i++) {
            v2[i] = src[blk * 32 + i] * vscale;
            amax = fmaxf(amax, fabsf(v2[i]));
        }
        float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        srow[blk] = __float2half(d);
        for (int i = 0; i < 32; i++) vrow[blk * 32 + i] = (uint8_t)(int8_t)roundf(v2[i] * id);
    }
}

// GQA decode 注意力 (flash-decoding 分段, KV Q8_0): grid (8 kv头, NSEG), block 128
// 每块 = 一个 kv 头的全部 16 个 q 头, 段内按 128-token tile 在线 softmax; win>0 为 SWA (keys [pos-win+1, pos]), 0 为全注意力
// 缓存行 = t & rsm (SWA 环形); 输出未归一化 po[seg][128头][128维] 与 pml[seg][128头] = (max, sumexp), 由 k_attn_mrg 合并 (sink 在 merge 侧计入分母)
__global__ void __launch_bounds__(128) k_attn_dec(const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, const float* q, const int* dyn, float scale, int win, int rsm, float* po, float2* pml) {
    __shared__ float sq[16 * HD]; // 16 q 头
    __shared__ float sp[16][128];
    __shared__ float sml[16][3]; // 运行 max / sumexp / 本 tile 重标因子
    int tid = threadIdx.x, kvh = blockIdx.x, seg = blockIdx.y;
    int pos = dyn[1], n = pos + 1;
    int t0 = (win && n > win) ? n - win : 0, len = n - t0;
    int segl = ((len + NSEG - 1) / NSEG + 7) & ~7;
    int i0 = seg * segl;
    if (i0 >= len) return;
    int slen = len - i0 < segl ? len - i0 : segl;
    for (int i = tid; i < 16 * HD; i += 128) sq[i] = q[(kvh * 16) * HD + i];
    if (tid < 16) { sml[tid][0] = -1e30f; sml[tid][1] = 0.0f; }
    __syncthreads();
    float o[16] = {}; // 每线程持有 v 维 tid, 16 个头
    for (int tb = 0; tb < slen; tb += 128) {
        int tl = slen - tb < 128 ? slen - tb : 128;
        if (tid < tl) { // 每线程一个 token, 16 个头的分数 (K 行 Q8_0 反量化, 每块 scale 供两个 16B 段)
            int slot = (t0 + i0 + tb + tid) & rsm;
            const uint4* krow = (const uint4*)(kq + ((uint64_t)slot * KV_H + kvh) * HD);
            const __half* srow = ks + (uint64_t)slot * (KV_H * HD / 32) + kvh * (HD / 32);
            float acc[16] = {};
            for (int c = 0; c < HD / 16; c++) {
                float kv[16];
                q8row16(krow[c], srow[c >> 1], kv);
#pragma unroll
                for (int h = 0; h < 16; h++)
#pragma unroll
                    for (int e = 0; e < 16; e++) acc[h] += kv[e] * sq[h * HD + c * 16 + e];
            }
#pragma unroll
            for (int h = 0; h < 16; h++) sp[h][tid] = acc[h] * scale;
        }
        __syncthreads();
        { // 每 8 线程归约一个头的 tile max/sum, 更新运行量
            int h = tid >> 3, l8 = tid & 7;
            float mx = -1e30f;
            for (int i = l8; i < tl; i += 8) mx = fmaxf(mx, sp[h][i]);
#pragma unroll
            for (int o2 = 4; o2 > 0; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2, 8));
            float newm = fmaxf(sml[h][0], mx);
            float sum = 0;
            for (int i = l8; i < tl; i += 8) {
                float p = expf(sp[h][i] - newm);
                sp[h][i] = p;
                sum += p;
            }
#pragma unroll
            for (int o2 = 4; o2 > 0; o2 >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o2, 8);
            if (l8 == 0) {
                float f = expf(sml[h][0] - newm);
                sml[h][2] = f;
                sml[h][1] = sml[h][1] * f + sum;
                sml[h][0] = newm;
            }
        }
        __syncthreads();
        float fac[16];
#pragma unroll
        for (int h = 0; h < 16; h++) fac[h] = sml[h][2];
        for (int i = 0; i < tl; i++) { // 值累加: 行内 128 维被 128 线程合并读取 (Q8_0: f16(d)*q fp16 乘)
            int slot = (t0 + i0 + tb + i) & rsm;
            int8_t qv = (int8_t)vq[((uint64_t)slot * KV_H + kvh) * VHD + tid];
            __half d = vs[(uint64_t)slot * (KV_H * VHD / 32) + kvh * (VHD / 32) + (tid >> 5)];
            float v = __half2float(__hmul(__int2half_rn(qv), d));
#pragma unroll
            for (int h = 0; h < 16; h++) o[h] = o[h] * (i == 0 ? fac[h] : 1.0f) + sp[h][i] * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 16; h++) po[(((uint64_t)seg * N_HEAD) + kvh * 16 + h) * VHD + tid] = o[h];
    if (tid < 16) pml[seg * N_HEAD + kvh * 16 + tid] = make_float2(sml[tid][0], sml[tid][1]);
}

// 合并各段 + sink (SWA 层): sink 作为额外 softmax 列只进分母; grid 128 头, block 128 (v 维每线程一个)
// 输出 attn_out f16 [128*128] (头 h 的 v 在 h*128+d, o_proj 的 k 序)
__global__ void __launch_bounds__(128) k_attn_mrg(const float* po, const float2* pml, const int* dyn, int win, const float* sink, __half* attn_out) {
    int h = blockIdx.x, tid = threadIdx.x;
    int n = dyn[1] + 1;
    int len = (win && n > win) ? win : n;
    int segl = ((len + NSEG - 1) / NSEG + 7) & ~7;
    int ns = (len + segl - 1) / segl;
    float M = sink ? sink[h] : -1e30f;
    for (int s = 0; s < ns; s++) M = fmaxf(M, pml[s * N_HEAD + h].x);
    float L = sink ? expf(sink[h] - M) : 0.0f, acc = 0;
    for (int s = 0; s < ns; s++) {
        float2 ml = pml[s * N_HEAD + h];
        float f = expf(ml.x - M);
        L += ml.y * f;
        acc += po[((uint64_t)s * N_HEAD + h) * VHD + tid] * f;
    }
    attn_out[h * VHD + tid] = __float2half(acc / L);
}

// ---- W2 affine 专家 (盘上流式回退路径) ----

// gate/up GLU 融合: 专家槽内偏移由 host 算好传 9 个指针的前 6 个; h f16 [n]
__global__ void __launch_bounds__(64) k_gemv_w2glu(const uint8_t* gu2, const uint8_t* gs, const uint8_t* gb, const uint8_t* uu2, const uint8_t* us, const uint8_t* ub, int k, int n, const __half* x, __half* h) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float g = w2aff_row_dot(gu2 + (size_t)row * (k / 4), gs + (size_t)row * (k / 64), gb + (size_t)row * (k / 16), k, x);
    float u = w2aff_row_dot(uu2 + (size_t)row * (k / 4), us + (size_t)row * (k / 64), ub + (size_t)row * (k / 16), k, x);
    if ((threadIdx.x & 31) == 0) h[row] = __float2half(g / (1.0f + expf(-g)) * u);
}

// down: y[row] = (acc_flag ? y[row] : 0) + wgt * (W @ h)
__global__ void __launch_bounds__(64) k_gemv_w2down(const uint8_t* u2, const uint8_t* s, const uint8_t* b, int k, int n, const __half* h, float* y, float wgt, int acc_flag) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = w2aff_row_dot(u2 + (size_t)row * (k / 4), s + (size_t)row * (k / 64), b + (size_t)row * (k / 16), k, h);
    if ((threadIdx.x & 31) == 0) y[row] = (acc_flag ? y[row] : 0.0f) + wgt * acc;
}

} // extern "C"
} // namespace
