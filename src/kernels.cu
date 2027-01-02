// MiMo V2.6 Pro CUDA kernel (里程碑1: 正确性优先, 单 token decode), 只编译 device 代码, host 用 driver API 按名字加载
// 通用 gemv/norm/q8 系 kernel 移植自 glm5.3-mixed/kernels.cu (qwen 系 fp16 内积); 新增: GQA+SWA+sink 注意力、partial rope、q4_K embed、q6_K 反量化、W2 affine 专家 gemv
#include <cstdint>
#include <cuda_fp16.h>

namespace {

constexpr int N_HEAD = 128, KV_H = 8, HD = 192, VHD = 128, ROPE_D = 64; // GQA: 128 q 头 x192, 8 kv 头, v=128, rope 只转前 64 维
constexpr int NSEG = 128; // 注意力 flash-decoding 分段数 (深 ctx 并行度: 8 kvh x NSEG 个 block; 128 比 64 访存模式 +6%, probe_bw)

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

__device__ __forceinline__ void q8row16h(uint4 v, __half d, __half2* w) { // q8row16 的 f16 输出版 (同值, 少一步转 f32)
    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    const half2 dh = __half2half2(d), off = __float2half2_rn(1152.0f);
#pragma unroll
    for (int p = 0; p < 4; p++) {
        b4h(ws[p] ^ 0x80808080u, off, w + p * 2);
        w[p * 2] = __hmul2(w[p * 2], dh);
        w[p * 2 + 1] = __hmul2(w[p * 2 + 1], dh);
    }
}

__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm4(uint32_t* r, const __half* p) { // ldmatrix x4
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldm4t(uint32_t* r, const __half* p) { // ldmatrix x4 转置 (行主序 [k][n] 取 B 操作数)
    uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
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
__device__ __forceinline__ void rope_qkv_body(float* qkv, int pos, float theta, float vscale, uint8_t* kq, __half* ks, uint8_t* vq, __half* vs, int rsm, int b, int sowner, int sslot, float* qmir, uint8_t* nstage) {
    int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    bool split = sowner >= -1; // split-KV 的全注意力层 (-2 = 关)
    int owner = split ? sowner : -1; // -1 = GPU, >=0 = NPU 芯
    int slot = split ? sslot : (pos & rsm);
    float inv = powf(theta, -(float)lane / 32.0f);
    float c = cosf(pos * inv), s = sinf(pos * inv);
    if (b < 32) {
        float* r = qkv + (b * 4 + wp) * HD;
        float x0 = r[lane], x1 = r[lane + 32];
        float y0 = x0 * c - x1 * s, y1 = x1 * c + x0 * s;
        r[lane] = y0;
        r[lane + 32] = y1;
        if (split && qmir) { // rope 后完整 q 镜像 (CPU 做 A8 打包下发 NPU)
            float* m = qmir + (b * 4 + wp) * HD;
            m[lane] = y0;
            m[lane + 32] = y1;
            m[lane + 64] = r[lane + 64];
            m[lane + 96] = r[lane + 96];
            m[lane + 128] = r[lane + 128];
            m[lane + 160] = r[lane + 160];
        }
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
        if (owner >= 0) { // NPU 归属: 每头一个 scale 的 int8 行进 staging (布局 [8][192]K + [8]ksc@1536 + [8]vsc@1552 + [8][128]V@1568)
            for (int h = wp; h < KV_H; h += 4) {
                const float* r = src + h * HD;
                float amax = 0;
                for (int j = lane; j < HD; j += 32) amax = fmaxf(amax, fabsf(r[j]));
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o2));
                float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
                for (int j = lane; j < HD; j += 32) nstage[h * HD + j] = (uint8_t)(int8_t)roundf(r[j] * id);
                if (lane == 0) ((__half*)(nstage + 1536))[h] = __float2half(d);
            }
            return;
        }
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
    if (owner >= 0) {
        for (int h = wp; h < KV_H; h += 4) {
            const float* r = src + h * VHD;
            float amax = 0;
            float v4[4];
            for (int t4 = 0; t4 < 4; t4++) {
                v4[t4] = r[lane + t4 * 32] * vscale;
                amax = fmaxf(amax, fabsf(v4[t4]));
            }
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o2));
            float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            for (int t4 = 0; t4 < 4; t4++) nstage[1568 + h * VHD + lane + t4 * 32] = (uint8_t)(int8_t)roundf(v4[t4] * id);
            if (lane == 0) ((__half*)(nstage + 1552))[h] = __float2half(d);
        }
        return;
    }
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

__global__ void __launch_bounds__(128) k_rope_qkv(float* qkv, const int* dyn, float theta, float vscale, uint8_t* kq, __half* ks, uint8_t* vq, __half* vs, int rsm, float* qmir, uint8_t* nstage) {
    bool split = rsm == 0x7FFFFFFF && dyn[3] >= 0; // split-KV 的全注意力层
    rope_qkv_body(qkv, dyn[1], theta, vscale, kq, ks, vq, vs, rsm, blockIdx.x, split ? dyn[5] : -2, split ? dyn[4] : 0, qmir, nstage);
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
    if (win == 0 && dyn[3] >= 0) n = dyn[3]; // split-KV: 全注意力层扫 GPU 紧凑分片 [0, n)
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

// decode K/V tile 的 GM 预取 (每线程至多 3 个 16B 任务, 寄存器暂存; latency 与上一 tile 的 compute 重叠) 与 反量化落 smem
constexpr int DEC_NT = 16 * (HD / 16) + 16 * (VHD / 16); // K+V 任务数 (192+128)
__device__ __forceinline__ void dec_kv_ld(const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, int kvh, int base, int tb, int slen, int rsm, int tid, uint4* u4, __half* sc, int* ok) {
    int tl = slen - tb < 16 ? slen - tb : 16; // tb 越界时 tl<=0 全空
#pragma unroll
    for (int tk = 0; tk < 3; tk++) {
        int id = tid + tk * 128;
        ok[tk] = 0;
        if (id >= DEC_NT) continue;
        int isv = id >= 16 * (HD / 16), kr, g;
        if (!isv) { kr = id / (HD / 16); g = id % (HD / 16); }
        else { int v = id - 16 * (HD / 16); kr = v / (VHD / 16); g = v % (VHD / 16); }
        if (kr >= tl) continue;
        int slot = (base + tb + kr) & rsm;
        if (!isv) {
            u4[tk] = ((const uint4*)(kq + ((uint64_t)slot * KV_H + kvh) * HD))[g];
            sc[tk] = ks[(uint64_t)slot * (KV_H * HD / 32) + kvh * (HD / 32) + (g >> 1)];
        } else {
            u4[tk] = ((const uint4*)(vq + ((uint64_t)slot * KV_H + kvh) * VHD))[g];
            sc[tk] = vs[(uint64_t)slot * (KV_H * VHD / 32) + kvh * (VHD / 32) + (g >> 1)];
        }
        ok[tk] = 1;
    }
}

__device__ __forceinline__ void dec_kv_st(__half (*sk)[HD + 8], __half (*sv)[VHD + 8], int tid, const uint4* u4, const __half* sc, const int* ok) {
#pragma unroll
    for (int tk = 0; tk < 3; tk++) {
        int id = tid + tk * 128;
        if (id >= DEC_NT) continue;
        __half2 w[8];
        if (ok[tk]) q8row16h(u4[tk], sc[tk], w);
        else
#pragma unroll
            for (int p = 0; p < 8; p++) w[p] = __float2half2_rn(0.0f);
        __half* dst;
        if (id < 16 * (HD / 16)) dst = &sk[id / (HD / 16)][(id % (HD / 16)) * 16];
        else { int v = id - 16 * (HD / 16); dst = &sv[v / (VHD / 16)][(v % (VHD / 16)) * 16]; }
        *(uint4*)dst = *(uint4*)w;
        *(uint4*)(dst + 8) = *(uint4*)(w + 4);
    }
}

// decode 注意力 mma 分段版 (默认): grid (8 kv头, NSEG), block 128 = 4 warp; 16-key tile 协作合并反量化 (修标量版的非合并读),
// S = Q x K^T mma (4 warp 分 12 kstep, smem 归约), 在线 softmax 后 P x V mma (warp 分 32 v 列)
// 精度 = 业界标准 (用户定): q/P 过 f16 进 tensor core (vLLM/官方是 bf16 还更粗), f32 累加, 无溢出面 (P<=1, q/K hidden 量级)
__global__ void __launch_bounds__(128) k_attn_dec_mma(const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, const float* q, const int* dyn, float scale, int win, int rsm, float* po, float2* pml) {
    constexpr int KB = 16, SK = HD + 8, SV = VHD + 8, DSC = KB + 1; // scc 行距 17 (与 32 bank 互素) 消 bank 冲突
    __shared__ __align__(16) __half sq[16][SK], sk[KB][SK], sv[KB][SV];
    __shared__ __align__(16) float scc[4][16 * DSC];
    __shared__ __align__(16) __half sp[16][KB + 8];
    __shared__ float sM[16], sL[16], sF[16];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, kvh = blockIdx.x, seg = blockIdx.y;
    int pos = dyn[1], n = pos + 1;
    if (win == 0 && dyn[3] >= 0) n = dyn[3]; // split-KV: 全注意力层扫 GPU 紧凑分片
    int t0 = (win && n > win) ? n - win : 0, len = n - t0;
    int segl = ((len + NSEG - 1) / NSEG + 7) & ~7;
    int i0 = seg * segl;
    if (i0 >= len) return;
    int slen = len - i0 < segl ? len - i0 : segl;
    for (int i = tid; i < 16 * HD; i += 128) sq[i / HD][i % HD] = __float2half(q[(uint64_t)(kvh * 16) * HD + i]);
    if (tid < 16) { sM[tid] = -1e30f; sL[tid] = 0.0f; }
    float lscale = scale * 1.4426950408889634f; // log2(e): softmax 走 log2 域
    float o[4][4] = {}; // 本 warp [16 头][32 v] 累加器
    uint4 r_u4[3];
    __half r_sc[3];
    int r_ok[3];
    dec_kv_ld(kq, ks, vq, vs, kvh, t0 + i0, 0, slen, rsm, tid, r_u4, r_sc, r_ok); // tile0 预取
    for (int tb = 0; tb < slen; tb += KB) {
        int tl = slen - tb < KB ? slen - tb : KB;
        __syncthreads(); // 等上一 tile 的 PV 读完 sk/sv
        dec_kv_st(sk, sv, tid, r_u4, r_sc, r_ok);
        __syncthreads();
        dec_kv_ld(kq, ks, vq, vs, kvh, t0 + i0, tb + KB, slen, rsm, tid, r_u4, r_sc, r_ok); // 下一 tile 的 GM 读与本 tile compute 重叠
        { // S 部分和: warp wp 负责 ksteps [wp*3, +3)
            float cS[2][4] = {};
#pragma unroll
            for (int g3 = 0; g3 < 3; g3++) {
                int g = (wp * 3 + g3) * 16;
                uint32_t a[4], b[4];
                ldm4(a, &sq[lane & 15][g + (lane >> 4) * 8]);
                ldm4(b, &sk[(lane & 7) + (lane >> 4) * 8][g + ((lane >> 3) & 1) * 8]);
                mma16816(cS[0][0], cS[0][1], cS[0][2], cS[0][3], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma16816(cS[1][0], cS[1][1], cS[1][2], cS[1][3], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
            int g = lane >> 2, t4 = lane & 3;
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                scc[wp][g * DSC + nt * 8 + t4 * 2] = cS[nt][0];
                scc[wp][g * DSC + nt * 8 + t4 * 2 + 1] = cS[nt][1];
                scc[wp][(g + 8) * DSC + nt * 8 + t4 * 2] = cS[nt][2];
                scc[wp][(g + 8) * DSC + nt * 8 + t4 * 2 + 1] = cS[nt][3];
            }
        }
        __syncthreads();
        if (wp == 0) { // 在线 softmax: warp0 32 lane 全员 (lane = (头 r2, 半 kh) 各管 8 key), log2 域 exp2f (prefill 同款)
            int r2 = lane & 15, kh = lane >> 4;
            float mx = -1e30f;
            for (int k2 = kh * 8; k2 < kh * 8 + 8; k2++)
                if (k2 < tl) mx = fmaxf(mx, (scc[0][r2 * DSC + k2] + scc[1][r2 * DSC + k2] + scc[2][r2 * DSC + k2] + scc[3][r2 * DSC + k2]) * lscale);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            float nM = fmaxf(sM[r2], mx), f = exp2f(sM[r2] - nM), sum = 0;
            for (int k2 = kh * 8; k2 < kh * 8 + 8; k2++) {
                float p = k2 < tl ? exp2f((scc[0][r2 * DSC + k2] + scc[1][r2 * DSC + k2] + scc[2][r2 * DSC + k2] + scc[3][r2 * DSC + k2]) * lscale - nM) : 0.0f;
                sp[r2][k2] = __float2half(p);
                sum += p;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            if (lane < 16) {
                sF[r2] = f;
                sL[r2] = sL[r2] * f + sum;
                sM[r2] = nM;
            }
        }
        __syncthreads();
        { // O 重标 + PV: 本 warp v 列 [wp*32, +32)
            float f0 = sF[lane >> 2], f1 = sF[(lane >> 2) + 8];
            uint32_t pa[4];
            ldm4(pa, &sp[lane & 15][(lane >> 4) * 8]);
#pragma unroll
            for (int vt = 0; vt < 2; vt++) {
                uint32_t b[4];
                ldm4t(b, &sv[lane & 15][wp * 32 + vt * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    o[vt * 2][e] *= (e < 2 ? f0 : f1);
                    o[vt * 2 + 1][e] *= (e < 2 ? f0 : f1);
                }
                mma16816(o[vt * 2][0], o[vt * 2][1], o[vt * 2][2], o[vt * 2][3], pa[0], pa[1], pa[2], pa[3], b[0], b[1]);
                mma16816(o[vt * 2 + 1][0], o[vt * 2 + 1][1], o[vt * 2 + 1][2], o[vt * 2 + 1][3], pa[0], pa[1], pa[2], pa[3], b[2], b[3]);
            }
        }
    }
    __syncthreads();
    int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { // po 未归一化 (merge 侧除 L)
        int col = wp * 32 + (nt >> 1) * 16 + (nt & 1) * 8 + t4 * 2;
        float* d0 = po + (((uint64_t)seg * N_HEAD) + kvh * 16 + g) * VHD + col;
        float* d1 = po + (((uint64_t)seg * N_HEAD) + kvh * 16 + g + 8) * VHD + col;
        d0[0] = o[nt][0], d0[1] = o[nt][1];
        d1[0] = o[nt][2], d1[1] = o[nt][3];
    }
    if (tid < 16) pml[seg * N_HEAD + kvh * 16 + tid] = make_float2(sM[tid] * 0.6931471805599453f, sL[tid]); // M 乘 ln2 回 e 域, merge/标量路径零改动
}

// 合并各段 + sink (SWA 层): sink 作为额外 softmax 列只进分母; grid 128 头, block 128 (v 维每线程一个)
// 输出 attn_out f16 [128*128] (头 h 的 v 在 h*128+d, o_proj 的 k 序)
__global__ void __launch_bounds__(128) k_attn_mrg(const float* po, const float2* pml, const int* dyn, int win, const float* sink, __half* attn_out, float* part) {
    int h = blockIdx.x, tid = threadIdx.x;
    int n = dyn[1] + 1;
    if (win == 0 && dyn[3] >= 0) n = dyn[3]; // split-KV: GPU 分片行数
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
    if (part) { // split-KV: 输出未归一化 (o, M, L) 给 CPU 跨设备归并 (映射 pinned)
        part[h * VHD + tid] = acc;
        if (tid == 0) { part[128 * VHD + h * 2] = M; part[128 * VHD + h * 2 + 1] = L; }
        return;
    }
    attn_out[h * VHD + tid] = __float2half(acc / L);
}

// 融合单遍 decode 注意力 (浅 ctx 全注意力层 + SWA 层): rope(q/k/v) + 当前行 Q8_0 入缓存 + 单遍 softmax + 归一化输出,
// 一个 kernel 替代 rope+attn_dec+mrg 三连 (小 kernel 延迟 ~12us/层 是浅 ctx 大头); host 保证 len <= DEC_FUSE_MAX 才走此路
// grid 128 (q 头), block 128; (h&15)==0 的块负责本 kv 头当前行写缓存, 当前行自用值 = 量化再反量化, 与写缓存+读缓存路径逐位一致
// 精度: S/P 全 f32 标量 (同 k_attn_dec 老标量路径, 比默认 mma 的 q/P f16 更准), K/V 反量化 fp16 d*q; rope 与 k_rope_qkv 同 math
__global__ void __launch_bounds__(256) k_attn_dec_one(uint8_t* kq, __half* ks, uint8_t* vq, __half* vs, float* qkv, const int* dyn, float scale, float theta, float vscale, int win, int rsm, const float* sink, __half* attn_out, int abl) { // abl 相位跳过掩码 (调优用, 生产恒 0): 1 S的GM读 2 PV tile 4 rope/量化 8 softmax
    constexpr int FMAX = 1024; // 与 mimo.cpp DEC_FUSE_MAX 一致
    constexpr int NT = 256; // 线程数 (grid 只有 128 块, 每 SM 一块, 需要够宽才能藏延迟)
    __shared__ float sq[HD], skr[HD], svr[VHD], sS[FMAX], red[NT / 32];
    __shared__ __half svt[128][VHD]; // PV 的 V tile (fp16 d*q 乘积, 128 key 一批协作载入)
    __shared__ uint8_t kq8[HD], vq8[VHD];
    __shared__ __half kd[HD / 32], vd[VHD / 32];
    int tid = threadIdx.x, h = blockIdx.x, kvh = h >> 4, lane = tid & 31;
    int pos = dyn[1], n = pos + 1;
    int t0 = (win && n > win) ? n - win : 0, len = n - t0;
    if (len > FMAX) return;
    int slot = pos & rsm;
    float inv = powf(theta, -(float)lane / 32.0f);
    float rc = cosf(pos * inv), rs = sinf(pos * inv);
    float* qr = qkv + (uint64_t)h * HD;
    const float* ksrc = qkv + (uint64_t)N_HEAD * HD + kvh * HD;
    const float* vsrc = qkv + (uint64_t)N_HEAD * HD + KV_H * HD + kvh * VHD;
    if (!(abl & 4)) {
        if (tid < 32) { // q rope (本头, 不回写 qkv)
            float x0 = qr[lane], x1 = qr[lane + 32];
            sq[lane] = x0 * rc - x1 * rs;
            sq[lane + 32] = x1 * rc + x0 * rs;
        } else if (tid < 64) { // k rope (本 kv 头)
            float x0 = ksrc[lane], x1 = ksrc[lane + 32];
            skr[lane] = x0 * rc - x1 * rs;
            skr[lane + 32] = x1 * rc + x0 * rs;
        }
        if (tid < 128) {
            sq[64 + tid] = qr[64 + tid];
            skr[64 + tid] = ksrc[64 + tid];
            svr[tid] = vsrc[tid] * vscale;
        }
    }
    __syncthreads();
    if (!(abl & 4)) { // 当前行 Q8_0 量化 (与 rope_qkv_body 同 math), 反量化回填自用; 每 warp 一个块, 每 lane 一个元素
        for (int b2 = tid >> 5; b2 < HD / 32 + VHD / 32; b2 += NT / 32) {
            bool isv = b2 >= HD / 32;
            float* src = isv ? svr : skr;
            uint8_t* q8 = isv ? vq8 : kq8;
            int b = isv ? b2 - HD / 32 : b2;
            float v = src[b * 32 + lane], amax = fabsf(v);
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o2));
            float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            __half dh = __float2half(d);
            if (lane == 0) (isv ? vd : kd)[b] = dh;
            int8_t qv = (int8_t)roundf(v * id);
            q8[b * 32 + lane] = (uint8_t)qv;
            src[b * 32 + lane] = __half2float(__hmul(__int2half_rn(qv), dh));
        }
    }
    __syncthreads();
    if (!(abl & 4) && (h & 15) == 0) { // 本 kv 头当前行写缓存 (每 kvh 恰一个块, 无读者竞争: 各块自用值走 smem)
        uint8_t* krow = kq + ((uint64_t)slot * KV_H + kvh) * HD;
        uint8_t* vrow = vq + ((uint64_t)slot * KV_H + kvh) * VHD;
        for (int i = tid; i < HD; i += NT) krow[i] = kq8[i];
        for (int i = tid; i < VHD; i += NT) vrow[i] = vq8[i];
        if (tid < HD / 32) ks[(uint64_t)slot * (KV_H * HD / 32) + kvh * (HD / 32) + tid] = kd[tid];
        else if (tid < HD / 32 + VHD / 32) vs[(uint64_t)slot * (KV_H * VHD / 32) + kvh * (VHD / 32) + tid - HD / 32] = vd[tid - HD / 32];
    }
    int par = tid & 1; // S: 两线程一个 key (半行点积 + 对偶合并), f32, K 反量化 fp16 d*q (同 k_attn_dec); 下一轮 GM 读与本轮计算重叠
    uint4 ku[HD / 32];
    __half ksc[3];
    {
        int jf = tid >> 1;
        if (jf < len - 1 && !(abl & 1)) { // 首轮预取
            int sl = (t0 + jf) & rsm;
            const uint4* krow = (const uint4*)(kq + ((uint64_t)sl * KV_H + kvh) * HD);
            const __half* srow = ks + (uint64_t)sl * (KV_H * HD / 32) + kvh * (HD / 32);
#pragma unroll
            for (int c2 = 0; c2 < HD / 32; c2++) ku[c2] = krow[par * (HD / 32) + c2];
#pragma unroll
            for (int s2 = 0; s2 < 3; s2++) ksc[s2] = srow[par * 3 + s2];
        }
    }
    for (int j0 = 0; j0 < len; j0 += NT / 2) { // 循环边界整块统一 (shuffle 需要全 warp 同步执行)
        int j = j0 + (tid >> 1), jn = j + NT / 2;
        uint4 nku[HD / 32];
        __half nksc[3];
        if (jn < len - 1 && !(abl & 1)) { // 预取下一轮
            int sl = (t0 + jn) & rsm;
            const uint4* krow = (const uint4*)(kq + ((uint64_t)sl * KV_H + kvh) * HD);
            const __half* srow = ks + (uint64_t)sl * (KV_H * HD / 32) + kvh * (HD / 32);
#pragma unroll
            for (int c2 = 0; c2 < HD / 32; c2++) nku[c2] = krow[par * (HD / 32) + c2];
#pragma unroll
            for (int s2 = 0; s2 < 3; s2++) nksc[s2] = srow[par * 3 + s2];
        }
        float acc = 0;
        if (j >= len) {
        } else if (j == len - 1) {
            for (int e = par * (HD / 2); e < (par + 1) * (HD / 2); e++) acc += skr[e] * sq[e];
        } else if (!(abl & 1)) {
#pragma unroll
            for (int c2 = 0; c2 < HD / 32; c2++) {
                float kv16[16];
                q8row16(ku[c2], ksc[c2 >> 1], kv16);
#pragma unroll
                for (int e = 0; e < 16; e++) acc += kv16[e] * sq[(par * (HD / 32) + c2) * 16 + e];
            }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (par == 0 && j < len) sS[j] = acc * scale;
#pragma unroll
        for (int c2 = 0; c2 < HD / 32; c2++) ku[c2] = nku[c2];
        ksc[0] = nksc[0], ksc[1] = nksc[1], ksc[2] = nksc[2];
    }
    __syncthreads();
    float L = 1.0f;
    if (!(abl & 8)) { // softmax (单遍, e 域): sink 只进分母
        float mx = sink ? sink[h] : -1e30f;
        for (int j = tid; j < len; j += NT) mx = fmaxf(mx, sS[j]);
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
        if (lane == 0) red[tid >> 5] = mx;
        __syncthreads();
        float M = red[0];
#pragma unroll
        for (int i = 1; i < NT / 32; i++) M = fmaxf(M, red[i]);
        __syncthreads();
        float sum = 0;
        for (int j = tid; j < len; j += NT) {
            float p = expf(sS[j] - M);
            sS[j] = p;
            sum += p;
        }
        sum = block_sum<NT>(sum, red);
        L = sum + (sink ? expf(sink[h] - M) : 0.0f);
    }
    float acc = 0; // PV: 128-key 大 tile 协作载入反量化到 smem (fp16 乘积, 值与逐元素路径一致), 再按 v 维累加
    int full = abl & 2 ? 0 : len - 1; // 缓存里的 key 数 (当前行走 svr)
    for (int tb = 0; tb < full; tb += 128) {
        int tl = full - tb < 128 ? full - tb : 128;
        __syncthreads(); // 等上一 tile 消费完
        for (int t2 = tid; t2 < 128 * (VHD / 16); t2 += NT) { // 任务 = (行 kr, 16B 段 g)
            int kr = t2 >> 3, g = t2 & 7;
            if (kr < tl) {
                int sl = (t0 + tb + kr) & rsm;
                __half2 w2[8];
                q8row16h(((const uint4*)(vq + ((uint64_t)sl * KV_H + kvh) * VHD))[g], vs[(uint64_t)sl * (KV_H * VHD / 32) + kvh * (VHD / 32) + (g >> 1)], w2);
                *(uint4*)&svt[kr][g * 16] = *(uint4*)w2;
                *(uint4*)&svt[kr][g * 16 + 8] = *(uint4*)(w2 + 4);
            }
        }
        __syncthreads();
        if (tid < VHD) for (int k = 0; k < tl; k++) acc += sS[tb + k] * __half2float(svt[k][tid]);
    }
    if (tid < VHD) attn_out[(uint64_t)h * VHD + tid] = __float2half((acc + sS[len - 1] * svr[tid]) / L);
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

// ---- W4 对称专家 (bits=4 盘上流式回退路径) ----

// W4 对称 (mimo_int4_g128_v3 §5) 行内积: w = s*(nib-8), nib 4bit 低 nibble 在前, s fp16@gsz (gate/up 128 / down 64)
// 每 lane 一个 32 子段 (16 字节), acc += s[组]*(Σ nib·x - 8Σx); 整 warp 一行
__device__ __forceinline__ float w4sym_row_dot(const uint8_t* u4, const uint8_t* s, int gsz, int k, const __half* x) {
    int lane = threadIdx.x & 31;
    float acc = 0;
    for (int j = lane; j < k / 32; j += 32) {
        const uint8_t* ub = u4 + j * 16;
        float su = 0, sx = 0;
#pragma unroll
        for (int bb = 0; bb < 16; bb++) {
            uint32_t v = ub[bb];
            float x0 = __half2float(x[j * 32 + bb * 2]), x1 = __half2float(x[j * 32 + bb * 2 + 1]);
            su += (float)(v & 15) * x0 + (float)(v >> 4) * x1;
            sx += x0 + x1;
        }
        acc += h2f(ld16(s + (size_t)(j * 32 / gsz) * 2)) * (su - 8.0f * sx);
    }
    return warp_sum(acc);
}

__global__ void __launch_bounds__(64) k_gemv_w4glu(const uint8_t* gu4, const uint8_t* gs, const uint8_t* uu4, const uint8_t* us, int k, int n, const __half* x, __half* h) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float g = w4sym_row_dot(gu4 + (size_t)row * (k / 2), gs + (size_t)row * (k / 64), 128, k, x);
    float u = w4sym_row_dot(uu4 + (size_t)row * (k / 2), us + (size_t)row * (k / 64), 128, k, x);
    if ((threadIdx.x & 31) == 0) h[row] = __float2half(g / (1.0f + expf(-g)) * u);
}

__global__ void __launch_bounds__(64) k_gemv_w4down(const uint8_t* u4, const uint8_t* s, int k, int n, const __half* h, float* y, float wgt, int acc_flag) {
    int row = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (row >= n) return;
    float acc = w4sym_row_dot(u4 + (size_t)row * (k / 2), s + (size_t)row * (k / 32), 64, k, h);
    if ((threadIdx.x & 31) == 0) y[row] = (acc_flag ? y[row] : 0.0f) + wgt * acc;
}

// ---- q5_K embed (bits=4 的 embed.q5k.bin, quant_format.md §10) ----

__device__ __forceinline__ float dq_q5k_one(const uint8_t* blk, int c) { // 块内列 c (0..255) 反量化
    int t = c >> 6, cm = c & 31, lo = (c & 63) < 32;
    int nib = lo ? (blk[48 + 32 * t + cm] & 0xF) : (blk[48 + 32 * t + cm] >> 4);
    int hbit = (blk[16 + cm] >> (2 * t + (lo ? 0 : 1))) & 1;
    float d6, m6;
    scale_min_k4(blk + 4, c >> 5, d6, m6);
    return h2f(*(const uint16_t*)blk) * d6 * (float)(nib + 16 * hbit) - h2f(*(const uint16_t*)(blk + 2)) * m6;
}

__global__ void __launch_bounds__(256) k_embed_q5k(const uint8_t* E, const int* dyn, float* x, int k) {
    const uint8_t* r = E + (uint64_t)dyn[0] * (uint64_t)(k / 256) * 176;
    for (int i = threadIdx.x; i < k; i += 256) x[i] = dq_q5k_one(r + (i >> 8) * 176, i & 255);
}

__global__ void __launch_bounds__(256) k_embed_q5k_pf(const uint8_t* E, const int* toks, float* X, int k) { // grid (T)
    const uint8_t* r = E + (uint64_t)toks[blockIdx.x] * (uint64_t)(k / 256) * 176;
    float* x = X + (uint64_t)blockIdx.x * k;
    for (int i = threadIdx.x; i < k; i += 256) x[i] = dq_q5k_one(r + (i >> 8) * 176, i & 255);
}

// embed bf16 行查表 -> x f32 (位转换无损, 与量化校准的 embed 口径逐位一致; q4k/q5k 路径保留不再默认使用)
__global__ void __launch_bounds__(256) k_embed_bf16(const uint16_t* E, const int* dyn, float* x, int k) {
    const uint16_t* r = E + (uint64_t)dyn[0] * (uint64_t)k;
    for (int i = threadIdx.x; i < k; i += 256) x[i] = __uint_as_float((uint32_t)r[i] << 16);
}

__global__ void __launch_bounds__(256) k_embed_bf16_pf(const uint16_t* E, const int* toks, float* X, int k) { // grid (T)
    const uint16_t* r = E + (uint64_t)toks[blockIdx.x] * (uint64_t)k;
    float* x = X + (uint64_t)blockIdx.x * k;
    for (int i = threadIdx.x; i < k; i += 256) x[i] = __uint_as_float((uint32_t)r[i] << 16);
}

// ==================== prefill 批量 (chunk) ====================
// y[t][n] f32 = W @ x[t][k] (tensor core, fp16 输入 fp32 累加), 自 glm5.3-mixed/kernels.cu gemm_body 原样移植
// grid (ceil(T/64), ceil(n/64)), block 128 = 2x2 warp

} // extern "C" 暂闭 (模板不能在 extern C 内)

__device__ __forceinline__ void dq8h_q4k(const uint8_t* row, int sb, int e8, half2* w) { // q4_K 第 sb 超块第 e8 组 8 个元素 -> fp16
    const uint8_t* b = row + (size_t)sb * 144;
    float d1, m1;
    scale_min_k4_bl(*(const uint4*)b, e8 >> 2, d1, m1);
    int g = e8 >> 3, o = (e8 & 7) * 8, sh = o >= 32 ? 4 : 0;
    uint2 q = *(const uint2*)(b + 16 + 32 * g + (o & 31));
    const half2 off = __float2half2_rn(1024.0f), dh = __float2half2_rn(d1), mh = __float2half2_rn(-m1);
    b4h((q.x >> sh) & 0x0F0F0F0Fu, off, w);
    b4h((q.y >> sh) & 0x0F0F0F0Fu, off, w + 2);
#pragma unroll
    for (int i = 0; i < 4; i++) w[i] = __hfma2(w[i], dh, mh);
}

constexpr int GB_S = 72; // gemm smem 行跨度 (64 + 8 防 bank 冲突)
template <bool F16W, bool YH> __device__ __forceinline__ void gemm_body(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, int T, void* y, uint64_t yrs) { // yrs: y 行距 (元素), YH: 输出 half
    __shared__ __align__(16) __half sw[64 * GB_S], sx[64 * GB_S];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, wm = wp >> 1, wn = wp & 1, g = lane >> 2, t4 = lane & 3;
    int t0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    float acc[2][4][4] = {};
    for (int k0 = 0; k0 < k; k0 += 64) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) { // 每线程 4 段: 行 r 的第 e 个 8 元素
            int idx = tid + i * 128, r = idx >> 3, e = idx & 7;
            uint4 wv = make_uint4(0, 0, 0, 0), xv = make_uint4(0, 0, 0, 0);
            if (n0 + r < n) {
                if constexpr (F16W) wv = *(const uint4*)(W + ((size_t)(n0 + r) * k + k0 + e * 8) * 2);
                else dq8h_q4k(W + (size_t)(n0 + r) * rb, k0 >> 8, ((k0 & 255) >> 3) + e, (half2*)&wv);
            }
            if (t0 + r < T) xv = *(const uint4*)(x + (size_t)(t0 + r) * k + k0 + e * 8);
            *(uint4*)&sw[r * GB_S + e * 8] = wv;
            *(uint4*)&sx[r * GB_S + e * 8] = xv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) ldm4(a[mi], &sw[(wm * 32 + mi * 16 + (lane & 15)) * GB_S + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                uint32_t r[4];
                ldm4(r, &sx[(wn * 32 + nj * 16 + (lane & 7) + (lane >> 4) * 8) * GB_S + kk + ((lane >> 3) & 1) * 8]);
                b[nj * 2][0] = r[0], b[nj * 2][1] = r[1], b[nj * 2 + 1][0] = r[2], b[nj * 2 + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 2; mi++)
#pragma unroll
                for (int ni = 0; ni < 4; ni++) mma16816(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1]);
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int row = n0 + wm * 32 + mi * 16 + g, tok = t0 + wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int rr = row + (e >> 1) * 8, tt = tok + (e & 1);
                if (rr < n && tt < T) {
                    if constexpr (YH) ((__half*)y)[(size_t)tt * yrs + rr] = __float2half(acc[mi][ni][e]);
                    else ((float*)y)[(size_t)tt * yrs + rr] = acc[mi][ni][e];
                }
            }
        }
}

extern "C" {

__global__ void __launch_bounds__(128) k_gemm_q4k(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, int T, float* y) { gemm_body<false, false>(W, rb, k, n, x, T, y, (uint64_t)n); }
__global__ void __launch_bounds__(128) k_gemm_q4k_h(const uint8_t* W, uint64_t rb, int k, int n, const __half* x, int T, __half* y) { gemm_body<false, true>(W, rb, k, n, x, T, y, (uint64_t)n); }

// ---- prefill 批量小 kernel (blockIdx.y = token) ----

__global__ void __launch_bounds__(256) k_embed_pf(const uint8_t* E, const int* toks, float* X, int k) { // grid (T): q4_K 行按 token 现场反量化
    int t = blockIdx.x;
    const uint8_t* r = E + (uint64_t)toks[t] * (uint64_t)(k / 256) * 144;
    float* x = X + (uint64_t)t * k;
    for (int i = threadIdx.x; i < k; i += 256) {
        const uint8_t* blk = r + (i >> 8) * 144;
        int c = i & 255, cc = c >> 6, b = c & 31, hi = (c >> 5) & 1;
        int q = (blk[16 + cc * 32 + b] >> (4 * hi)) & 0xF;
        float d6, m6;
        scale_min_k4(blk + 4, c >> 5, d6, m6);
        x[i] = h2f(*(const uint16_t*)blk) * d6 * q - h2f(*(const uint16_t*)(blk + 2)) * m6;
    }
}

// x[t] += a[t] (+b[t]), y[t] = rmsnorm(x[t])*w f16; a/b 可空; grid (T), block 1024
__global__ void __launch_bounds__(1024) k_addnorm_pf(float* X, const float* A, const float* B, const float* w, __half* Y, int n, float eps) {
    __shared__ float rsm[32];
    uint64_t base = (uint64_t)blockIdx.x * n;
    float* x = X + base;
    const float* a = A ? A + base : nullptr;
    const float* b = B ? B + base : nullptr;
    __half* y = Y + base;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) {
        float v = x[i] + (a ? a[i] : 0.0f) + (b ? b[i] : 0.0f);
        if (a || b) x[i] = v;
        ss += v * v;
    }
    ss = block_sum<1024>(ss, rsm);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) y[i] = __float2half(x[i] * inv * w[i]);
}

__global__ void __launch_bounds__(1024) k_norm_only_pf(const float* X, const float* w, __half* Y, int n, float eps) { // grid (T)
    __shared__ float rsm[32];
    const float* x = X + (uint64_t)blockIdx.x * n;
    __half* y = Y + (uint64_t)blockIdx.x * n;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 1024) ss += x[i] * x[i];
    ss = block_sum<1024>(ss, rsm);
    float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += 1024) y[i] = __float2half(x[i] * inv * w[i]);
}

__global__ void __launch_bounds__(128) k_rope_qkv_pf(float* QKV, int pos0, float theta, float vscale, uint8_t* kq, __half* ks, uint8_t* vq, __half* vs, int rsm, int qkvn) { // grid (34, T)
    rope_qkv_body(QKV + (uint64_t)blockIdx.y * qkvn, pos0 + blockIdx.y, theta, vscale, kq, ks, vq, vs, rsm, blockIdx.x, -2, 0, nullptr, nullptr);
}

// GQA prefill 注意力 (KV Q8_0 已含本 chunk): grid (8 kv头, T), block 128; 每块 = 一个 (token, kv头) 的 16 个 q 头
// win>0 为 SWA (keys [pos-win+1, pos]); sink 只进分母 (在线 softmax 初值 M=sink, L=1); 输出归一化 ATT f16 [T][16384] (o_proj k 序)
__global__ void __launch_bounds__(128) k_attn_pf(const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, const float* QKV, int pos0, float scale, int win, int rsm, const float* sink, __half* ATT, int qkvn) {
    __shared__ float sq[16 * HD];
    __shared__ float sp[16][128];
    __shared__ float sml[16][3]; // 运行 max / sumexp / 本 tile 重标因子
    int tid = threadIdx.x, kvh = blockIdx.x, t = blockIdx.y;
    int pos = pos0 + t, n = pos + 1;
    int t0 = (win && n > win) ? n - win : 0, len = n - t0;
    const float* q = QKV + (uint64_t)t * qkvn + (uint64_t)(kvh * 16) * HD;
    for (int i = tid; i < 16 * HD; i += 128) sq[i] = q[i];
    if (tid < 16) {
        sml[tid][0] = sink ? sink[kvh * 16 + tid] : -1e30f;
        sml[tid][1] = sink ? 1.0f : 0.0f;
    }
    __syncthreads();
    float o[16] = {}; // 每线程持有 v 维 tid, 16 个头
    for (int tb = 0; tb < len; tb += 128) {
        int tl = len - tb < 128 ? len - tb : 128;
        if (tid < tl) { // 每线程一个 key, 16 个头的分数
            int slot = (t0 + tb + tid) & rsm;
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
        for (int i = 0; i < tl; i++) { // 值累加: 行内 128 维被 128 线程合并读取
            int slot = (t0 + tb + i) & rsm;
            int8_t qv = (int8_t)vq[((uint64_t)slot * KV_H + kvh) * VHD + tid];
            __half d = vs[(uint64_t)slot * (KV_H * VHD / 32) + kvh * (VHD / 32) + (tid >> 5)];
            float v = __half2float(__hmul(__int2half_rn(qv), d));
#pragma unroll
            for (int h = 0; h < 16; h++) o[h] = o[h] * (i == 0 ? fac[h] : 1.0f) + sp[h][i] * v;
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 16; h++) ATT[(uint64_t)t * 16384 + (uint64_t)(kvh * 16 + h) * VHD + tid] = __float2half(o[h] / sml[h][1]);
}

// GQA prefill 注意力 mma 版: grid (8 kv头, ceil(T/8)), block 256 = 8 warp; 每 warp 一个 query 的 16 q 头 (warp 内闭合)
// 16-key tile: K/V 反量化一次 f16 入动态 smem (72704B, 需 set_smem) 由 8 个 query 共享 (深 ctx KV 流量 /8)
// 因果/窗口按 query 不同: key tile 取 8 个 query 的并集范围, 每 warp 按自己的 [lo, pos] 掩码; 精度 = f16 进 tensor core (业界标准, 用户定)
constexpr int PFA_NQ = 8, PFA_KB = 16, PFA_SK = HD + 8, PFA_SV = VHD + 8;
constexpr int PFA_NT = PFA_KB * (HD / 16) + PFA_KB * (VHD / 16); // K+V 反量化任务数 (192+128)
constexpr uint32_t PFA_K = PFA_NQ * 16 * PFA_SK * 2, PFA_V = PFA_K + 2 * PFA_KB * PFA_SK * 2, PFA_SMEM = PFA_V + 2 * PFA_KB * PFA_SV * 2; // K/V tile 双缓冲; = 72704 (S/P/M/L 全寄存器, 不占 smem)
__device__ __forceinline__ uint32_t pkh2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
// K/V tile 的 GM 预取 (每线程至多 2 个 16B 任务; latency 与上一 tile 的 compute 重叠) 与 反量化落 smem
__device__ __forceinline__ void pf_kv_ld(const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, int kvh, int lo0, int i0t, int ulen, int rsm, int tid, int abl, uint4* u4, __half* sc, int* ok) {
    int tl = ulen - i0t < PFA_KB ? ulen - i0t : PFA_KB;
#pragma unroll
    for (int tk = 0; tk < 2; tk++) {
        int id = tid + tk * 256;
        ok[tk] = 0;
        if (i0t >= ulen || id >= PFA_NT) continue;
        int isv = id >= PFA_KB * (HD / 16), kr, g;
        if (!isv) { kr = id / (HD / 16); g = id % (HD / 16); }
        else { int v = id - PFA_KB * (HD / 16); kr = v / (VHD / 16); g = v % (VHD / 16); }
        if (kr >= tl || (abl & (isv ? 2 : 1))) continue;
        int slot = (lo0 + i0t + kr) & rsm;
        if (!isv) {
            u4[tk] = ((const uint4*)(kq + ((uint64_t)slot * KV_H + kvh) * HD))[g];
            sc[tk] = ks[(uint64_t)slot * (KV_H * HD / 32) + kvh * (HD / 32) + (g >> 1)];
        } else {
            u4[tk] = ((const uint4*)(vq + ((uint64_t)slot * KV_H + kvh) * VHD))[g];
            sc[tk] = vs[(uint64_t)slot * (KV_H * VHD / 32) + kvh * (VHD / 32) + (g >> 1)];
        }
        ok[tk] = 1;
    }
}

__device__ __forceinline__ void pf_kv_st(__half (*sk)[PFA_SK], __half (*sv)[PFA_SV], int tid, const uint4* u4, const __half* sc, const int* ok) {
#pragma unroll
    for (int tk = 0; tk < 2; tk++) {
        int id = tid + tk * 256;
        if (id >= PFA_NT) continue;
        __half2 w[8];
        if (ok[tk]) q8row16h(u4[tk], sc[tk], w);
        else
#pragma unroll
            for (int p = 0; p < 8; p++) w[p] = __float2half2_rn(0.0f);
        __half* dst;
        if (id < PFA_KB * (HD / 16)) dst = &sk[id / (HD / 16)][(id % (HD / 16)) * 16];
        else { int v = id - PFA_KB * (HD / 16); dst = &sv[v / (VHD / 16)][(v % (VHD / 16)) * 16]; }
        *(uint4*)dst = *(uint4*)w;
        *(uint4*)(dst + 8) = *(uint4*)(w + 4);
    }
}

__global__ void __launch_bounds__(256) k_attn_pf_mma(const uint8_t* kq, const __half* ks, const uint8_t* vq, const __half* vs, const float* QKV, int pos0, float scale, int win, int rsm, const float* sink, __half* ATT, int qkvn, int T, int abl) { // abl 相位跳过掩码 (生产恒 0): 1 K反量化GM读 2 V同 4 S mma 8 softmax 16 PV mma
    extern __shared__ __align__(16) uint8_t pfsm[];
    __half (*sq)[PFA_SK] = (__half(*)[PFA_SK])pfsm; // [8q*16头][192]
    __half (*skb)[PFA_KB][PFA_SK] = (__half(*)[PFA_KB][PFA_SK])(pfsm + PFA_K); // [2 buf]
    __half (*svb)[PFA_KB][PFA_SV] = (__half(*)[PFA_KB][PFA_SV])(pfsm + PFA_V);
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, kvh = blockIdx.y; // grid (qtile, kvh): 同 kvh 的 block 连续发射, 并发共享同一份 KV 流 (L2 复用, 深 ctx 是 DRAM bound)
    int tbase = blockIdx.x * PFA_NQ, tq = tbase + wp; // 本 warp 的 query token
    bool live = tq < T;
    int pos = pos0 + (live ? tq : 0), n = pos + 1;
    int lo = (win && n > win) ? n - win : 0; // 本 warp 的 key 下界
    int n3 = pos0 + (tbase + PFA_NQ - 1 < T ? tbase + PFA_NQ - 1 : T - 1) + 1; // 块内最晚 query 的 n
    int lo0;
    { int nf = pos0 + tbase + 1; lo0 = (win && nf > win) ? nf - win : 0; } // 块内最早 query 的下界 = 并集起点
    int ulen = n3 - lo0; // 并集 key 数
    for (int i = tid; i < PFA_NQ * 16 * HD; i += 256) { // 8 个 query 的 q 入 smem (越界 query 清零)
        int r = i / HD, q = r >> 4;
        sq[r][i % HD] = tbase + q < T ? __float2half(QKV[(uint64_t)(tbase + q) * qkvn + (uint64_t)(kvh * 16) * HD + (r & 15) * HD + i % HD]) : __float2half(0.0f);
    }
    float lscale = scale * 1.4426950408889634f; // log2(e): softmax 走 log2 域 + exp2f (单条 SFU, expf 是 48% 的相位瓶颈)
    int qg = lane >> 2, t4 = lane & 3; // 本 lane 的 fragment 行 = 头 qg 与 qg+8 (quad 内 4 lane 冗余持有同一行的 M/L)
    float rM0 = sink ? sink[kvh * 16 + qg] * 1.4426950408889634f : -1e30f;
    float rM1 = sink ? sink[kvh * 16 + qg + 8] * 1.4426950408889634f : -1e30f;
    float rL0 = sink ? 1.0f : 0.0f, rL1 = rL0;
    float o[16][4] = {}; // 本 warp [16 头][128 v] 的 PV 累加器 (8 vt x 2 ntile)
    uint4 r_u4[2];
    __half r_sc[2];
    int r_ok[2];
    pf_kv_ld(kq, ks, vq, vs, kvh, lo0, 0, ulen, rsm, tid, abl, r_u4, r_sc, r_ok); // tile0 预取
    pf_kv_st(skb[0], svb[0], tid, r_u4, r_sc, r_ok);
    __syncthreads();
    uint32_t qa[HD / 16][4]; // q 的 A-fragment 常驻寄存器 (跨 tile 不变, 每 tile 省 12 次 ldm4)
#pragma unroll
    for (int g1 = 0; g1 < HD / 16; g1++) ldm4(qa[g1], &sq[wp * 16 + (lane & 15)][g1 * 16 + (lane >> 4) * 8]);
    for (int i0 = 0; i0 < ulen; i0 += PFA_KB) {
        int tl = ulen - i0 < PFA_KB ? ulen - i0 : PFA_KB;
        int bp = (i0 / PFA_KB) & 1;
        __half (*sk)[PFA_SK] = skb[bp];
        __half (*sv)[PFA_SV] = svb[bp];
        pf_kv_ld(kq, ks, vq, vs, kvh, lo0, i0 + PFA_KB, ulen, rsm, tid, abl, r_u4, r_sc, r_ok); // 下一 tile 的 GM 读与本 tile compute 重叠
        float cS[2][4] = {}; // S 的 C-fragment: c01 = 行 qg 列 nt*8+t4*2+{0,1}, c23 = 行 qg+8 — 布局恰为 PV 的 A-fragment, S/P 不落 smem
        { // S: 本 warp 的 16 头 x 16 key (12 ksteps 全自己做)
#pragma unroll
            for (int g1 = 0; g1 < (abl & 4 ? 0 : HD / 16); g1++) {
                int g = g1 * 16;
                uint32_t b[4];
                ldm4(b, &sk[(lane & 7) + (lane >> 4) * 8][g + ((lane >> 3) & 1) * 8]);
                mma16816(cS[0][0], cS[0][1], cS[0][2], cS[0][3], qa[g1][0], qa[g1][1], qa[g1][2], qa[g1][3], b[0], b[1]);
                mma16816(cS[1][0], cS[1][1], cS[1][2], cS[1][3], qa[g1][0], qa[g1][1], qa[g1][2], qa[g1][3], b[2], b[3]);
            }
        }
        int k0 = lo > lo0 + i0 ? lo - (lo0 + i0) : 0; // 本 query 有效 key 在 tile 内的 [k0, k1)
        int k1 = pos + 1 - (lo0 + i0);
        if (k1 > tl) k1 = tl;
        if (!live) k1 = 0;
        float f0 = 1.0f, f1 = 1.0f;
        uint32_t pa[4] = {};
        if (!(abl & 8)) { // 在线 softmax 全寄存器: 行归约 = quad 内 2 次 shfl (行 qg 的 16 列分布在 quad 4 lane), P 按 A-fragment 布局打包
            float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int k2 = nt * 8 + t4 * 2 + j;
                    if (k2 >= k0 && k2 < k1) { m0 = fmaxf(m0, cS[nt][j] * lscale); m1 = fmaxf(m1, cS[nt][2 + j] * lscale); }
                }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
            float nM0 = fmaxf(rM0, m0), nM1 = fmaxf(rM1, m1);
            f0 = exp2f(rM0 - nM0); f1 = exp2f(rM1 - nM1);
            float s0 = 0, s1 = 0, pv2[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    int k2 = nt * 8 + t4 * 2 + j;
                    int in = k2 >= k0 && k2 < k1;
                    float p0 = in ? exp2f(cS[nt][j] * lscale - nM0) : 0.0f;
                    float p1 = in ? exp2f(cS[nt][2 + j] * lscale - nM1) : 0.0f;
                    pv2[nt][j] = p0, pv2[nt][2 + j] = p1;
                    s0 += p0, s1 += p1;
                }
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            rL0 = rL0 * f0 + s0, rL1 = rL1 * f1 + s1;
            rM0 = nM0, rM1 = nM1;
            pa[0] = pkh2(pv2[0][0], pv2[0][1]), pa[1] = pkh2(pv2[0][2], pv2[0][3]);
            pa[2] = pkh2(pv2[1][0], pv2[1][1]), pa[3] = pkh2(pv2[1][2], pv2[1][3]);
        }
        { // O 重标 + PV: A = P fragment (寄存器), B = V (ldmatrix 转置), 本 warp 全 128 v 列
#pragma unroll
            for (int vt = 0; vt < (abl & 16 ? 0 : 8); vt++) {
                uint32_t b[4];
                ldm4t(b, &sv[lane & 15][vt * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    o[vt * 2][e] *= (e < 2 ? f0 : f1);
                    o[vt * 2 + 1][e] *= (e < 2 ? f0 : f1);
                }
                mma16816(o[vt * 2][0], o[vt * 2][1], o[vt * 2][2], o[vt * 2][3], pa[0], pa[1], pa[2], pa[3], b[0], b[1]);
                mma16816(o[vt * 2 + 1][0], o[vt * 2 + 1][1], o[vt * 2 + 1][2], o[vt * 2 + 1][3], pa[0], pa[1], pa[2], pa[3], b[2], b[3]);
            }
        }
        pf_kv_st(skb[bp ^ 1], svb[bp ^ 1], tid, r_u4, r_sc, r_ok); // 写对侧 buf 与本 tile compute (读本侧) 无冲突: buf 的读与写之间隔 tile 末一个 barrier 已足够
        __syncthreads(); // 下一 tile 的 smem 就绪
    }
    if (!live) return;
    float inv0 = 1.0f / rL0, inv1 = 1.0f / rL1;
#pragma unroll
    for (int nt = 0; nt < 16; nt++) { // o[头][v] -> ATT [tq][16384] (头 h 的 v 在 h*128+d)
        int col = (nt >> 1) * 16 + (nt & 1) * 8 + t4 * 2;
        *(half2*)(ATT + (uint64_t)tq * 16384 + (uint64_t)(kvh * 16 + qg) * VHD + col) = __floats2half2_rn(o[nt][0] * inv0, o[nt][1] * inv0);
        *(half2*)(ATT + (uint64_t)tq * 16384 + (uint64_t)(kvh * 16 + qg + 8) * VHD + col) = __floats2half2_rn(o[nt][2] * inv1, o[nt][3] * inv1);
    }
}

__global__ void __launch_bounds__(128) k_gemv_f32w_pf(const float* W, int k, int n, const __half* X, float* Y) { // grid (n/4, T): 路由批量
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const float* r = W + (uint64_t)row * k;
    const __half* x = X + (uint64_t)t * k;
    float acc = 0;
    for (int i = lane; i < k; i += 32) acc += r[i] * __half2float(x[i]);
    acc = warp_sum(acc);
    if (lane == 0) Y[(uint64_t)t * n + row] = acc;
}

__global__ void k_silu_mul(const float* g, const float* u, __half* h, int n) { // h = silu(g)*u (f32 链路过 f16 输出)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gv = g[i];
        h[i] = __float2half(gv / (1.0f + expf(-gv)) * u[i]);
    }
}

// L2 预取: 只读扫一遍把行拉进 L2 (NPU 等待窗里 DRAM 空闲, 预取下一层权重后 gemv 按 L2 速度跑, 实测 2.4TB/s vs DRAM 1.34)
__global__ void __launch_bounds__(256) k_l2_prefetch(const uint4* p, uint64_t n16, uint4* sink) {
    uint4 acc = {0, 0, 0, 0};
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (uint64_t)gridDim.x * blockDim.x) {
        uint4 w = __ldcg(p + i); // 绕 L1 直达 L2
        acc.x ^= w.x, acc.y ^= w.y, acc.z ^= w.z, acc.w ^= w.w;
    }
    if (acc.x == 0xdeadbeef && acc.y == 0x12345678) *sink = acc; // 防死代码消除, 不会真写
}

__global__ void k_half2float(const __half* src, float* dst, int n) { // xh2 -> f32 镜像等杂用
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = __half2float(src[i]);
}

// 采样快路径的 GPU 统计 (glm 同款): 三连发固定 128 block, k_lstat1 (文本段分块 max, 顺带清 S) -> k_lstat2 (块间 max + 分块 exp 求和原子加) -> k_lstat_wb (回写映射 pinned)
__global__ void k_lstat1(const float* l, float* blkmax, double* S) {
    const int N_TEXT = 151643;
    __shared__ float sm[256];
    float m = -1e30f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < N_TEXT; i += 128 * 256) m = fmaxf(m, l[i]);
    sm[threadIdx.x] = m;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
        __syncthreads();
    }
    if (!threadIdx.x) blkmax[blockIdx.x] = sm[0];
    if (!blockIdx.x && !threadIdx.x) *S = 0;
}

__global__ void k_lstat2(const float* l, const float* blkmax, float itemp, float* mxout, double* S) { // itemp 直接传参 (glm 走 dyn 是因为在 graph 里)
    const int N_TEXT = 151643;
    __shared__ float sm[128];
    __shared__ double sd[256];
    if (threadIdx.x < 128) sm[threadIdx.x] = blkmax[threadIdx.x];
    __syncthreads();
    for (int s = 64; s; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
        __syncthreads();
    }
    float mx = sm[0];
    double a = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < N_TEXT; i += 128 * 256) a += (double)expf((l[i] - mx) * itemp);
    sd[threadIdx.x] = a;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) sd[threadIdx.x] += sd[threadIdx.x + s];
        __syncthreads();
    }
    if (!threadIdx.x) atomicAdd(S, sd[0]);
    if (!blockIdx.x && !threadIdx.x) *mxout = mx;
}

__global__ void k_lstat_wb(const float* mx, const double* S, float* tail) { // tail = 映射 pinned 16B: [0] mx, [2..3] S (double)
    tail[0] = *mx;
    *(double*)(tail + 2) = *S;
}

} // extern "C"
} // namespace
