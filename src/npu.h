#ifndef MIMO_NPU_H
#define MIMO_NPU_H

// MiMo V2.6 Pro NPU 侧 (NCHIP x 310P3): 全部 384 个路由专家 W2A8 affine 纯 TP (每芯 gate/up 256 行 + down 256 列切片)
// 结构照搬 glm5.3-mixed/npu.h (worker/doorbell/BAR/加载流水), 格式换 W2 affine (repack_w2.h + kernels_mimo_npu.cpp)
// 每芯每层链: k_gemm_w2gu2 (每核独吞一专家, 尾部融合 silu+qx8+hrep/haux) -> k_gemm_w2sp -> done
// 权重源 = 自包含 checkpoint 的 layer safetensors (专家张量偏移由 mimo.cpp 解析传入), 加载期 repack, 磁盘只读
// 未来扩展 (6x 300i duo / W4A8 g128): 改 NCHIP/格式常量 + pack_expert_chip + enqueue_layer 的 kernel 选择; down kernel 目前按每芯 256k 切片 (2 组) 写死, 芯数变更需配套改
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>
#include "bar.h"
#include "repack_w2.h"
#include "aclrtlaunch_k_db_gate.h"
#include "aclrtlaunch_k_tagfill.h"
#include "aclrtlaunch_k_gemm_w2gu2.h"
#include "aclrtlaunch_k_gemm_w2sp.h"
#include "aclrtlaunch_k_pf_gu.h"
#include "aclrtlaunch_k_pf_down.h"
#include "aclrtlaunch_k_w8agv.h"
#include "aclrtlaunch_k_w8agv2.h"
#include "aclrtlaunch_k_kvdec1.h"
#include "aclrtlaunch_k_kvmrg1.h"
#include "aclrtlaunch_k_kvpf1.h"
#include "aclrtlaunch_k_kvdec.h"
#include "aclrtlaunch_k_kvmrg.h"

namespace {
namespace Npu {

const int NCHIP = 8, N_MOE = 69, TOPK_N = 8, N_NPU_EXP = 384, N_LAYER_ = 70;
const int D_ = 6144, FFE_ = 2048, ROWS_ = FFE_ / NCHIP; // 每芯 gu 行 / down 列 = 256
const uint64_t SPB_GU = 43008, GU_BLK = 12 * SPB_GU, GU_BYTES = 2 * GU_BLK; // 1032192
const uint64_t SPB_DN = 21504, DN_BYTES = 8 * 3 * SPB_DN; // 516096
const uint64_t EXP_BYTES = GU_BYTES + DN_BYTES; // 1548288 = 严格 2.625 bpw (Σu 片上用全 1 mmad 现算, 不存 W2 平面)
const uint64_t LAYER_BYTES = (uint64_t)N_NPU_EXP * EXP_BYTES;
// 上传 scratch 布局: CPU 预量化 [xu 紧凑 [KS][128B]][全 1 区 768B 补到 1024][xaux 5 平面] + 专家表 + 路由权
// (m=2 fractal 布局由 kernel 片上 strided DataCopy 散射生成, 上传保持紧凑)
const int KS_ = D_ / 128, XREP_B = D_ + 1024, XAUX_B = KS_ * 8 * 5 * 4, REPAUX_B = XREP_B + XAUX_B; // 7168 + 7680
const int UP_XREP = 0, UP_XAUX = XREP_B, UP_TGU = REPAUX_B, UP_TDN = UP_TGU + 64, UP_WV = UP_TDN + 64, UP_TOTAL = UP_WV + 32;
// prefill chunk 常量 (与 kernels_mimo_npu.cpp 的 PF_* 一致)
const int PF_T = 4096, PF_MC = 64;
const uint64_t PF_SCR = 48ull * 4 * 4096 + 64ull * 512 * 4; // 每核 x 打包区 + yg
const int PF_ETAB_B = N_NPU_EXP * 2 * 4, PF_TIX_B = (PF_T * 8 + 8) * 4, PF_HOFF_B = N_NPU_EXP * 4;
const int PF_META_B = PF_ETAB_B + 2 * PF_TIX_B + PF_HOFF_B; // [etab][tix][wrt][hoff]

// CPU 版 qx8 (与片上尾部/单测同语义): 每 128 组 sx=amax/127, q=lrintf(x*127/amax), xu=q+128;
// rep = 紧凑 [KS][128B]; 全 1 区 [k, k+768) 由调用方初始化一次, 本函数不碰
// aux 5 平面 [5][KS][8]: sx | sx*Sxj(4 个 per-32 子段和)
void qx8_cpu(const float* x, int k, uint8_t* rep, float* aux) {
    int KS = k / 128;
    for (int g = 0; g < KS; g++) {
        float amax = 1e-30f;
        for (int i = 0; i < 128; i++) amax = std::max(amax, std::fabs(x[g * 128 + i]));
        float sx = amax * (1.0f / 127.0f), inv = 127.0f / amax;
        int sxj[4] = {};
        for (int i = 0; i < 128; i++) {
            int q = (int)lrintf(x[g * 128 + i] * inv);
            rep[g * 128 + i] = (uint8_t)(q + 128);
            sxj[i >> 5] += q;
        }
        for (int j = 0; j < 8; j++) {
            aux[g * 8 + j] = sx;
            for (int p = 0; p < 4; p++) aux[(1 + p) * KS * 8 + g * 8 + j] = sx * (float)sxj[p];
        }
    }
}

bool G_avx512 = __builtin_cpu_supports("avx512f");

// 与 qx8_cpu 逐字节一致的 AVX512 版 (cvtps_epi32 RINT = ties-even, 同 lrintf; 整数和精确)
__attribute__((target("avx512f"))) void qx8_avx512(const float* x, int k, uint8_t* rep, float* aux) {
    int KS = k / 128;
    uint8_t* xu = rep; // 紧凑布局直接写
    for (int g = 0; g < KS; g++) {
        const float* xg = x + g * 128;
        __m512 vm = _mm512_setzero_ps();
        for (int j = 0; j < 128; j += 16) vm = _mm512_max_ps(vm, _mm512_abs_ps(_mm512_loadu_ps(xg + j)));
        float amax = _mm512_reduce_max_ps(vm);
        if (amax < 1e-30f) amax = 1e-30f;
        float sx = amax * (1.0f / 127.0f), inv = 127.0f / amax;
        __m512 vinv = _mm512_set1_ps(inv);
        __m512i v128 = _mm512_set1_epi32(128);
        int sxj[4];
        for (int j = 0; j < 128; j += 32) { // 每 32 元素一个子段: 两个 16-lane 归约
            __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xg + j), vinv));
            __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xg + j + 16), vinv));
            sxj[j >> 5] = _mm512_reduce_add_epi32(q0) + _mm512_reduce_add_epi32(q1);
            _mm_storeu_si128((__m128i*)(xu + g * 128 + j), _mm512_cvtepi32_epi8(_mm512_add_epi32(q0, v128)));
            _mm_storeu_si128((__m128i*)(xu + g * 128 + j + 16), _mm512_cvtepi32_epi8(_mm512_add_epi32(q1, v128)));
        }
        for (int j = 0; j < 8; j++) {
            aux[g * 8 + j] = sx;
            for (int p = 0; p < 4; p++) aux[(1 + p) * KS * 8 + g * 8 + j] = sx * (float)sxj[p];
        }
    }
}

void qx8_host(const float* x, int k, uint8_t* repaux) { // rep 与 aux 连续放置 (中间隔全 1 区 1024B, 调用方初始化)
    if (G_avx512) qx8_avx512(x, k, repaux, (float*)(repaux + k + 1024));
    else qx8_cpu(x, k, repaux, (float*)(repaux + k + 1024));
}

void ck(aclError r, const char* what) {
    if (r == ACL_SUCCESS) return;
    fprintf(stderr, "❌ ACL %s 失败: %d\n", what, (int)r);
    _Exit(1);
}

struct Chip {
    aclrtContext ctx = nullptr;
    aclrtStream st = nullptr;
    void* d_w = nullptr; // 权重 blob (LAYER_BYTES * 69 + 洞槽)
    void *d_scr = nullptr, *d_yall = nullptr, *d_hall = nullptr, *d_hrep = nullptr, *d_haux = nullptr, *d_y = nullptr, *d_flag = nullptr;
    void *d_aqw = nullptr, *d_aqsc = nullptr, *d_aqy = nullptr; // 注意力 qkv 行切份额: W8 [70层][blk][kf][16r][16k] + 每行 scale + y
    void *d_oww = nullptr, *d_osc = nullptr, *d_oy = nullptr; // o 列切份额 (同布局, 行=6144, k=本芯列切片)
    void* d_ax = nullptr; // 注意力回合 x 紧凑 f16 (qkv 12KB / o 切片共用)
    uint8_t* ax_pin = nullptr; // x 上传 staging (ACL pinned)
    float* aq_pin = nullptr; // qkv 行结果回收 (pinned, [aq_rc] f32)
    float* oy_pin = nullptr; // o partial 回收 (pinned, [D_] f32)
    void *d_kvk = nullptr, *d_kvks = nullptr, *d_kvv = nullptr, *d_kvvs = nullptr; // split-KV 分片 [10 全注意力层][8 头][cap] (K fractal 序/V 行/每行每头 scale)
    void *d_kvpo = nullptr, *d_kvpml = nullptr, *d_kvout = nullptr, *d_kvup = nullptr; // 核分片中间 / 芯级输出 (o 64KB + ml 1KB 连续) / qpkt 上传
    float* kvo_pin = nullptr; // 芯级 (o, M, L) 回收 (pinned, 64KB + 1KB; 按维度拆时 vw*16*4+128)
    uint8_t* kvp_pin = nullptr; // 按维度拆 kv 回合 payload staging (pinned, [3104 面板][192 K][4 scales][pad][vw V])
    void *d_pfqp1 = nullptr, *d_pfpo1 = nullptr, *d_pfpml1 = nullptr; // 按维度拆 prefill: 本头 q 面板 / partial (o^T, M, L)
    aclrtStream kvst = nullptr; // 按维度拆 prefill 独立流 (与 FFN 在飞批并行, v0 同步)
    int64_t kv_cap = 0; // 每层每头容量 (1024 对齐)
    void *d_pfx[2] = {}, *d_pfmeta[2] = {}, *d_pfscr = nullptr, *d_pfhp = nullptr, *d_pfout = nullptr, *d_pfy16[2] = {}; // prefill: x f16 池/meta (批奇偶双份)/每核 scr/hp 池/y f32/y f16 回传
    uint8_t* wpin[2] = {}; // 加载期 repack 输出 staging (pinned, 奇偶双缓冲, 载完释放)
    uint8_t* pin = nullptr; // UP_TOTAL 上传 staging (pinned)
    float* y_pin = nullptr; // [D_] partial 回收 (pinned)
    uint8_t* pf_pin = nullptr; // prefill meta 上传 staging (pinned)
    uint8_t* pfy_pin = nullptr; // prefill y f16 回收 (pinned, [PF_T][D_] f16)
    int32_t* f_pin = nullptr; // doorbell 轮询读缓冲 (pinned, 512B)
    volatile int32_t* barf = nullptr; // d_flag 的 BAR MMIO 直访指针 (探测命中时非空)
    int32_t hole = N_MOE * N_NPU_EXP; // 权重 blob 的洞槽 (全局专家序号), 默认在末尾 = 恒等
    int32_t seq = 0; // 门铃/完成序号 (单调, decode 与 prefill 共用, 两者不并发)
};
Chip G_chips[NCHIP];
bool G_npu_on = false;
uint8_t* G_pfx_pin[2] = {}; // prefill x 共享 ACL pinned (芯 0 填一份, 各芯直接 h2d), 批奇偶双份

void chip_bind(int c) { ck(aclrtSetCurrentContext(G_chips[c].ctx), "SetCurrentContext"); }

// ---- 注意力权重分摊 (MIMO_NPU_QKV / MIMO_NPU_O, mimo.cpp 校验后传入) ----
int G_aq_rows = 0; // qkv 行切 NPU 总份额 (尾部行), 每芯 aq_rc = /NCHIP
int G_o_cols = 0; // o 列切 NPU 总份额 (尾部列), 每芯 o_kc = /NCHIP
double G_aq_spin = 0, G_o_spin = 0; // 敲铃后首轮 poll 前的时钟自旋 (按实测速率估 kernel 时长, 省 poll 的 PCIe 占用)
const uint8_t* G_ax_sh = nullptr; // qkv 回合共享 x f16 [6144] (main 写, worker 读)
const uint8_t* G_ox_sh = nullptr; // o 回合共享 attn_out 尾段 f16 [o_cols] (芯 c 取 [c*o_kc, +o_kc))
const uint8_t* G_kvq_sh = nullptr; // kv 回合共享 qpkt (q A8 面板 24832 + 当前行 2592)
std::atomic<int64_t> G_tok_pos{0}; // 本 token 的 pos (worker 算归属/行数)
int G_diag = 0; // MIMO_NPU_DIAG=1: 芯 0 的 aq 回合相位计时 + 芯间 collect skew
double G_aq_t[4] = {};
int G_aq_tn = 0;
double G_aqc_t[NCHIP]; // 本回合各芯 collect 时刻 (diag)
double G_aqc_skew = 0, G_aqc_last = 0; // max-min / max-芯0 累计
int G_aqc_n = 0;
uint8_t* G_ax_pin = nullptr; // qkv 回合 x 的共享 ACL pinned (main 直接写, 各芯免 memcpy 直接 h2d; G_pfx_pin 同款)
// ---- split-KV (MIMO_KV_T0/X/Y): owner(p) = p<T0 ? GPU : 周期轮转 (周期 x+8y, 前 x 个 GPU, 其后每芯 y 个) ----
int64_t G_kv_t0 = 0;
int G_kv_x = 0, G_kv_y = 0;
uint8_t* G_kvq_pin = nullptr; // kv 回合 qpkt 共享 ACL pinned (24832 q 面板 + 2592 当前行)
int G_kv_nh = 0, G_kv_m = 1; // 按维度拆: NPU 头数 (尾部) x 每头芯数 (V 列均分, 每芯 128/m 列); 与 (T0,x,y) 互斥
const bool KV_GBL[70] = {1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,1}; // = !IS_SWA (10 个全注意力层)
inline int kv_owner(int64_t p) { // -1 = GPU, 0..7 = NPU 芯
    if (G_kv_y == 0 || p < G_kv_t0) return -1;
    int64_t r = (p - G_kv_t0) % (G_kv_x + 8 * G_kv_y);
    if (r < G_kv_x) return -1;
    return (int)((r - G_kv_x) / G_kv_y);
}
inline int64_t kv_gcount(int64_t n) { // [0, n) 中 GPU 行数
    if (G_kv_y == 0 || n <= G_kv_t0) return n;
    int64_t m = n - G_kv_t0, P = G_kv_x + 8 * G_kv_y, r = m % P;
    return G_kv_t0 + m / P * G_kv_x + (r < G_kv_x ? r : G_kv_x);
}
inline int64_t kv_ccount(int64_t n, int c) { // [0, n) 中芯 c 行数
    if (G_kv_y == 0 || n <= G_kv_t0) return 0;
    int64_t m = n - G_kv_t0, P = G_kv_x + 8 * G_kv_y, r = m % P - G_kv_x - (int64_t)c * G_kv_y;
    return m / P * G_kv_y + (r < 0 ? 0 : (r > G_kv_y ? G_kv_y : r));
}
inline int64_t kv_slot(int64_t p) { // 属主内紧凑槽号 (GPU 或芯)
    int c = kv_owner(p);
    if (c < 0) return kv_gcount(p);
    return kv_ccount(p, c);
}
int G_barpoll = 0; // MIMO_NPU_BARPOLL=1: 注意力回合 done 走 BAR 直读 — 已证伪 (2026-12-17 实测比 memcpy 慢 15µs/回合: MMIO 读抢 GM 仲裁拖慢 kernel + completion 挤上行, 与 glm FFN 场景结论一致), 仅留作对照

inline float h2f_full(uint16_t h) { // fp16 -> f32, 次正规精确展开 (q4_K 的 d/dmin 可能次正规)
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
    memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2h_rn(float f) { // f32 -> fp16 就近偶数舍入 (scale 都是正常数, 次正规不会出现)
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000, e = (u >> 23) & 0xFF, mnt = u & 0x7FFFFF;
    if (e == 0) return (uint16_t)s;
    int ne = (int)e - 127 + 15;
    if (ne <= 0) return (uint16_t)s;
    if (ne >= 31) return (uint16_t)(s | 0x7BFF);
    uint32_t mant = mnt >> 13, rest = mnt & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (mant & 1))) mant++;
    return (uint16_t)(s | ((uint32_t)(ne << 10) + mant));
}

// q4_K 行的列区间 [c0, c1) 解码到 out (c0/c1 为 32 的倍数); 布局与 kernels.cu gemv2_row/scale_min_k4_bl 同源:
// 超块 144B = d f16 + dmin f16 + 12B 6bit scale/min + 128B 4bit q (子块 2g/2g+1 共 32B 低/高 nibble), w = d*sc*q - dmin*mn
inline void dq_q4k_cols(const uint8_t* row, int c0, int c1, float* out) {
    for (int c = c0; c < c1;) {
        const uint8_t* b = row + (uint64_t)(c >> 8) * 144;
        int j = (c & 255) >> 5, jj = j - 4;
        int sc, mn;
        if (j < 4) { sc = b[4 + j] & 63; mn = b[8 + j] & 63; }
        else { sc = (b[12 + jj] & 15) | ((b[4 + jj] >> 6) << 4); mn = (b[12 + jj] >> 4) | ((b[8 + jj] >> 6) << 4); }
        uint16_t dh, mh;
        memcpy(&dh, b, 2);
        memcpy(&mh, b + 2, 2);
        float d1 = h2f_full(dh) * (float)sc, m1 = h2f_full(mh) * (float)mn;
        const uint8_t* qs = b + 16 + 32 * (j >> 1);
        int sh = (j & 1) * 4;
        for (int i = c & 31; i < 32 && c < c1; i++, c++) out[c - c0] = d1 * (float)((qs[i] >> sh) & 15) - m1;
    }
}

// 16 行 f32 (各 kk 列) -> 每行 int8 + f16 scale, fractal 打包 [kf][16r][16k] 进 wdst, scale 进 scdst[16]
inline void pack_w8_block(const float* rows, int kk, int8_t* wdst, uint16_t* scdst) {
    int nkf = kk / 16;
    for (int r = 0; r < 16; r++) {
        const float* w = rows + (uint64_t)r * kk;
        float amax = 1e-30f;
        for (int c = 0; c < kk; c++) amax = std::max(amax, std::fabs(w[c]));
        float sc0 = amax / 127.0f;
        uint16_t sh = f2h_rn(sc0 < 6.2e-5f ? 6.2e-5f : sc0); // fp16 次正规下限钳住 (片上 Cast 会 flush 0, 整行 y 变 0 的真实翻车)
        float scf = h2f_full(sh);
        scdst[r] = sh;
        for (int kf = 0; kf < nkf; kf++)
            for (int c = 0; c < 16; c++) {
                int v = (int)lrintf(w[kf * 16 + c] / scf);
                wdst[((uint64_t)kf * 16 + r) * 16 + c] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
            }
    }
}

// 加载 70 层注意力份额: 读 qkv 尾部行 / o 全行 (q4_K) -> 解码 + W8 量化 + 打包 -> 逐芯 h2d
// qkv_off/o_off = 各层 q4_K 张量绝对文件偏移 (mimo.cpp 解析); 行距 qkv 3456B / o 9216B
void attn_load(const int* fds, const uint64_t* qkv_off, const uint64_t* o_off) {
    if (!G_aq_rows && !G_o_cols) return;
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const int QKV_N_ = 27136, O_K_ = 16384;
    const uint64_t RB_Q = 3456, RB_O_ = 9216;
    int aq_rc = G_aq_rows / NCHIP, o_kc = G_o_cols / NCHIP;
    uint64_t aq_wst = (uint64_t)aq_rc * D_, o_wst = (uint64_t)D_ * o_kc; // 每层每芯 W8 字节
    std::vector<uint8_t> qraw((uint64_t)G_aq_rows * RB_Q), oraw(G_o_cols ? (uint64_t)D_ * RB_O_ : 0);
    std::vector<std::vector<uint8_t>> wst(NCHIP); // 每芯打包 staging: [qkv w][qkv sc][o w][o sc]
    uint64_t st_qsc = aq_wst, st_ow = st_qsc + (uint64_t)aq_rc * 2, st_osc = st_ow + o_wst;
    for (int c = 0; c < NCHIP; c++) wst[c].resize(st_osc + (uint64_t)D_ * 2);
    int aq_nb = aq_rc / 16, o_nb = G_o_cols ? D_ / 16 : 0;
    for (int L = 0; L < N_LAYER_; L++) {
        if (G_aq_rows) {
            uint64_t off = qkv_off[L] + (uint64_t)(QKV_N_ - G_aq_rows) * RB_Q, len = (uint64_t)G_aq_rows * RB_Q;
            for (uint64_t got = 0; got < len;) {
                ssize_t r = pread(fds[L], qraw.data() + got, len - got, off + got);
                if (r <= 0) { fprintf(stderr, "❌ 层 %d qkv 读失败\n", L); _Exit(1); }
                got += r;
            }
        }
        if (G_o_cols) {
            for (uint64_t got = 0; got < (uint64_t)D_ * RB_O_;) {
                ssize_t r = pread(fds[L], oraw.data() + got, (uint64_t)D_ * RB_O_ - got, o_off[L] + got);
                if (r <= 0) { fprintf(stderr, "❌ 层 %d o 读失败\n", L); _Exit(1); }
                got += r;
            }
        }
        int ntask = NCHIP * (aq_nb + o_nb);
        std::atomic<int> next{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < 32; t++) ths.emplace_back([&] {
            std::vector<float> buf((uint64_t)16 * D_);
            while (true) {
                int ti = next.fetch_add(1);
                if (ti >= ntask) break;
                int c = ti / (aq_nb + o_nb), b = ti % (aq_nb + o_nb);
                if (b < aq_nb) { // qkv 块: 本芯局部行 [c*aq_rc + b*16, +16), 全 6144 列
                    for (int r = 0; r < 16; r++) dq_q4k_cols(qraw.data() + ((uint64_t)c * aq_rc + b * 16 + r) * RB_Q, 0, D_, buf.data() + (uint64_t)r * D_);
                    pack_w8_block(buf.data(), D_, (int8_t*)(wst[c].data() + (uint64_t)b * 16 * D_), (uint16_t*)(wst[c].data() + st_qsc) + b * 16);
                } else { // o 块: 输出行 [b'*16, +16), 本芯列 [O_K - o_cols + c*o_kc, +o_kc)
                    int b2 = b - aq_nb, c0 = O_K_ - G_o_cols + c * o_kc;
                    for (int r = 0; r < 16; r++) dq_q4k_cols(oraw.data() + ((uint64_t)b2 * 16 + r) * RB_O_, c0, c0 + o_kc, buf.data() + (uint64_t)r * o_kc);
                    pack_w8_block(buf.data(), o_kc, (int8_t*)(wst[c].data() + st_ow + (uint64_t)b2 * 16 * o_kc), (uint16_t*)(wst[c].data() + st_osc) + b2 * 16);
                }
            }
        });
        for (auto& t : ths) t.join();
        std::vector<std::thread> h2d;
        for (int c = 0; c < NCHIP; c++) h2d.emplace_back([&, c] {
            Chip& ch = G_chips[c];
            ck(aclrtSetCurrentContext(ch.ctx), "attn ctx");
            if (G_aq_rows) {
                ck(aclrtMemcpy((char*)ch.d_aqw + (uint64_t)L * aq_wst, aq_wst, wst[c].data(), aq_wst, ACL_MEMCPY_HOST_TO_DEVICE), "aqw h2d");
                ck(aclrtMemcpy((char*)ch.d_aqsc + (uint64_t)L * aq_rc * 2, (uint64_t)aq_rc * 2, wst[c].data() + st_qsc, (uint64_t)aq_rc * 2, ACL_MEMCPY_HOST_TO_DEVICE), "aqsc h2d");
            }
            if (G_o_cols) {
                ck(aclrtMemcpy((char*)ch.d_oww + (uint64_t)L * o_wst, o_wst, wst[c].data() + st_ow, o_wst, ACL_MEMCPY_HOST_TO_DEVICE), "ow h2d");
                ck(aclrtMemcpy((char*)ch.d_osc + (uint64_t)L * D_ * 2, (uint64_t)D_ * 2, wst[c].data() + st_osc, (uint64_t)D_ * 2, ACL_MEMCPY_HOST_TO_DEVICE), "osc h2d");
            }
        });
        for (auto& t : h2d) t.join();
        if (L % 10 == 0) fprintf(stderr, "\rℹ️ 注意力份额层 %d/%d", L, N_LAYER_);
    }
    double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    fprintf(stderr, "\rℹ️ 注意力份额加载完成 (qkv %d 行 + o %d 列, 每芯 %.2fGB, %.1fs)\n", G_aq_rows, G_o_cols,
            (double)N_LAYER_ * (aq_wst + (uint64_t)aq_rc * 2 + o_wst + (uint64_t)D_ * 2) / 1e9, t1 - t0);
}

// 打包专家 e 在芯 c 的切片到 out (EXP_BYTES); raw = 该层文件专家区起点 (文件偏移 emin), off9 = 9 张量绝对文件偏移
void pack_expert_chip(const uint8_t* raw, uint64_t emin, const uint64_t* off9, int c, uint8_t* out) {
    const uint8_t* t[9];
    for (int i = 0; i < 9; i++) t[i] = raw + (off9[i] - emin);
    for (int ni = 0; ni < ROWS_ / 16; ni++) { // gate 块0 / up 块1: 行 [c*256 + ni*16, +16)
        uint64_t r0 = (uint64_t)c * ROWS_ + (uint64_t)ni * 16;
        RepackW2::pack_w2gu_16rows(D_, ROWS_ / 16, ni, t[0] + r0 * (D_ / 4), D_ / 4, (const uint16_t*)t[1] + r0 * (D_ / 128), D_ / 128, (const uint16_t*)t[2] + r0 * (D_ / 32), D_ / 32, out);
        RepackW2::pack_w2gu_16rows(D_, ROWS_ / 16, ni, t[3] + r0 * (D_ / 4), D_ / 4, (const uint16_t*)t[4] + r0 * (D_ / 128), D_ / 128, (const uint16_t*)t[5] + r0 * (D_ / 32), D_ / 32, out + GU_BLK);
    }
    uint8_t* dbase = out + GU_BYTES;
    for (int core = 0; core < 8; core++)
        for (int b = 0; b < 3; b++)
            for (int ni = 0; ni < 16; ni++) {
                uint64_t r0 = (uint64_t)core * 768 + (uint64_t)b * 256 + (uint64_t)ni * 16;
                RepackW2::pack_w2down_16rows(16, ni, c * ROWS_, t[6] + r0 * (FFE_ / 4), FFE_ / 4, (const uint16_t*)t[7] + r0 * (FFE_ / 128), FFE_ / 128, (const uint16_t*)t[8] + r0 * (FFE_ / 32), FFE_ / 32, dbase + ((uint64_t)core * 3 + b) * SPB_DN);
            }
}

// 全量权重加载: 逐层 读 layer 文件专家区 (预取线程, O_DIRECT) -> 32 线程 pack 成 NCHIP 芯 kernel 布局 -> h2d (与下层 pack 重叠)
// fds[70] 层文件 fd; eoff [69][384][9] 专家张量绝对偏移 (mimo.cpp 解析)
void load_all(const int* fds, const uint64_t* eoff) {
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    uint64_t emin[N_MOE], emax[N_MOE], rmax = 0;
    for (int m = 0; m < N_MOE; m++) {
        const uint64_t* eo = eoff + (uint64_t)m * N_NPU_EXP * 9;
        emin[m] = ~0ull;
        emax[m] = 0;
        const uint64_t len9[9] = {3145728, 196608, 786432, 3145728, 196608, 786432, 3145728, 196608, 786432};
        for (int i = 0; i < N_NPU_EXP * 9; i++) {
            emin[m] = std::min(emin[m], eo[i]);
            emax[m] = std::max(emax[m], eo[i] + len9[i % 9]);
        }
        emin[m] &= ~4095ull; // O_DIRECT 对齐
        emax[m] = (emax[m] + 4095) & ~4095ull;
        rmax = std::max(rmax, emax[m] - emin[m]);
    }
    uint8_t* raw[2];
    for (int b = 0; b < 2; b++) if (posix_memalign((void**)&raw[b], 4096, rmax)) { fprintf(stderr, "❌ 源缓冲分配失败\n"); _Exit(1); }
    std::atomic<int> rd_done{-1}, pk_done{-1};
    std::thread reader([&] {
        for (int m = 0; m < N_MOE; m++) {
            while (pk_done.load(std::memory_order_acquire) < m - 2) {}
            int fd0 = fds[m + 1];
            int fd = -1;
            { // 同一 fd 不能随意改 O_DIRECT, 用独立 fd 重开
                char path[64];
                snprintf(path, sizeof(path), "/proc/self/fd/%d", fd0);
                fd = open(path, O_RDONLY | O_DIRECT);
                if (fd < 0) fd = open(path, O_RDONLY);
            }
            if (fd < 0) { fprintf(stderr, "❌ 层 %d 专家区重开失败\n", m + 1); _Exit(1); }
            uint8_t* dst = raw[m & 1];
            uint64_t span = emax[m] - emin[m];
            std::vector<std::thread> rts;
            for (int t = 0; t < 8; t++) rts.emplace_back([&, t] {
                uint64_t a = span * t / 8 & ~4095ull, b = t == 7 ? span : (span * (t + 1) / 8 & ~4095ull);
                for (uint64_t got = a; got < b;) {
                    ssize_t r = pread(fd, dst + got, b - got, emin[m] + got);
                    if (r <= 0) { fprintf(stderr, "❌ pread 层 %d 专家区\n", m + 1); _Exit(1); }
                    got += r;
                }
            });
            for (auto& t2 : rts) t2.join();
            close(fd);
            rd_done.store(m, std::memory_order_release);
        }
    });
    std::vector<std::thread> h2d;
    for (int m = 0; m < N_MOE; m++) {
        while (rd_done.load(std::memory_order_acquire) < m) {}
        for (auto& t2 : h2d) t2.join(); // 等 m-1 层 h2d 完 (m+1 层 pack 复用其 pinned 奇偶)
        h2d.clear();
        const uint8_t* src = raw[m & 1];
        const uint64_t* eo = eoff + (uint64_t)m * N_NPU_EXP * 9;
        const int CHUNK = N_NPU_EXP / 4; // 96 专家/块: pack 完一块立即起该块 h2d, 与下一块 pack 重叠
        for (int k0 = 0; k0 < N_NPU_EXP; k0 += CHUNK) {
            std::atomic<int> next{k0};
            std::vector<std::thread> pk;
            for (int t = 0; t < 32; t++) pk.emplace_back([&] {
                while (true) {
                    int e = next.fetch_add(1);
                    if (e >= k0 + CHUNK) break;
                    for (int c = 0; c < NCHIP; c++) pack_expert_chip(src, emin[m], eo + (uint64_t)e * 9, c, G_chips[c].wpin[m & 1] + (uint64_t)e * EXP_BYTES);
                }
            });
            for (auto& t2 : pk) t2.join();
            for (int c = 0; c < NCHIP; c++) h2d.emplace_back([c, m, k0, CHUNK] {
                Chip& ch = G_chips[c];
                uint64_t off = (uint64_t)k0 * EXP_BYTES, len = (uint64_t)CHUNK * EXP_BYTES;
                ck(aclrtSetCurrentContext(ch.ctx), "load ctx");
                uint64_t lo = (uint64_t)m * LAYER_BYTES + off, hb = (uint64_t)ch.hole * EXP_BYTES; // 逻辑偏移 -> 物理 (跨洞拆两段)
                const uint8_t* src2 = ch.wpin[m & 1] + off;
                while (len) {
                    uint64_t seg = lo < hb && lo + len > hb ? hb - lo : len;
                    ck(aclrtMemcpy((char*)ch.d_w + lo + (lo >= hb ? EXP_BYTES : 0), seg, src2, seg, ACL_MEMCPY_HOST_TO_DEVICE), "h2d layer");
                    lo += seg;
                    src2 += seg;
                    len -= seg;
                }
            });
        }
        pk_done.store(m, std::memory_order_release);
        if (m % 10 == 0) fprintf(stderr, "\rℹ️ NPU 层 %d/%d", m + 1, N_MOE);
    }
    for (auto& t2 : h2d) t2.join();
    reader.join();
    free(raw[0]);
    free(raw[1]);
    std::vector<std::thread> fts;
    for (int c = 0; c < NCHIP; c++) fts.emplace_back([c] {
        ck(aclrtSetCurrentContext(G_chips[c].ctx), "free ctx");
        aclrtFreeHost(G_chips[c].wpin[0]);
        aclrtFreeHost(G_chips[c].wpin[1]);
        G_chips[c].wpin[0] = G_chips[c].wpin[1] = nullptr;
    });
    for (auto& t2 : fts) t2.join();
    double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    fprintf(stderr, "\rℹ️ NPU 权重加载+repack 完成 (%d 芯 x %.1fGB, %.1fs)\n", NCHIP, LAYER_BYTES * (double)N_MOE / 1e9, t1 - t0);
}

void init(const int* fds, const uint64_t* eoff, int aq_rows, int o_cols, const uint64_t* qkv_off, const uint64_t* o_off, int64_t kv_t0, int kv_x, int kv_y, int64_t ctx) {
    G_kv_t0 = kv_t0;
    G_kv_x = kv_x;
    G_kv_y = kv_y;
    G_aq_rows = aq_rows;
    G_o_cols = o_cols;
    auto agv_est = [](double bytes) { // kernel 时长估计: agv_test 实测分段速率 + 门铃观察/散射固定项; spin 对齐到首个 poll 读取点刚好晚于 done
        double rate = bytes < 4e6 ? 124e9 : (bytes < 8e6 ? 140e9 : (bytes < 13e6 ? 148e9 : 153e9));
        return bytes / rate + 4e-6;
    };
    G_aq_spin = aq_rows ? agv_est((double)(aq_rows / NCHIP) * (D_ + 2.0)) : 0;
    G_o_spin = o_cols ? agv_est((double)D_ * (o_cols / NCHIP + 2.0)) : 0;
    G_diag = getenv("MIMO_NPU_DIAG") ? atoi(getenv("MIMO_NPU_DIAG")) : 0;
    G_barpoll = getenv("MIMO_NPU_BARPOLL") ? atoi(getenv("MIMO_NPU_BARPOLL")) : 0; // 默认 memcpy 轮询 (BAR 直读已证伪)
    ck(aclInit(nullptr), "aclInit");
    std::vector<std::thread> ths;
    for (int c = 0; c < NCHIP; c++) ths.emplace_back([c, ctx] {
        Chip& ch = G_chips[c];
        ck(aclrtSetDevice(c), "SetDevice");
        ck(aclrtCreateContext(&ch.ctx, c), "CreateContext");
        ck(aclrtCreateStreamWithConfig(&ch.st, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC), "CreateStream");
        ck(aclrtMalloc(&ch.d_w, LAYER_BYTES * N_MOE + EXP_BYTES, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc blob"); // 多一个专家槽 = BAR 标志页的洞
        auto al = [&](void** p, size_t n) {
            aclError r = aclrtMalloc(p, n, ACL_MEM_MALLOC_NORMAL_ONLY);
            if (r != ACL_SUCCESS) {
                size_t fr = 0, tt = 0;
                aclrtGetMemInfo(ACL_DDR_MEM, &fr, &tt);
                fprintf(stderr, "❌ 芯 %d aclrtMalloc %.1fMB 失败 %d (free %.1fMB)\n", c, n / 1e6, (int)r, fr / 1e6);
                _Exit(1);
            }
            ck(aclrtMemset(*p, n, 0, n), "Memset");
        };
        al(&ch.d_scr, UP_TOTAL);
        al(&ch.d_yall, (uint64_t)TOPK_N * 2 * ROWS_ * 4);
        al(&ch.d_hall, FFE_ * 4);
        al(&ch.d_hrep, 32 * 1024); // 32 槽 x 1024B (2 fractal): 行0 = gu 尾部写 xu, 行1 = 全 1 (此处初始化一次)
        al(&ch.d_haux, 5 * 16 * 8 * 4);
        al(&ch.d_y, D_ * 4);
        {
            uint8_t hr[32 * 1024] = {};
            for (int f = 0; f < 64; f++) memset(hr + f * 512 + 32, 1, 32); // 每 fractal 行1 (字节 32..64) = 1
            ck(aclrtMemcpy(ch.d_hrep, sizeof(hr), hr, sizeof(hr), ACL_MEMCPY_HOST_TO_DEVICE), "hrep ones");
        }
        al(&ch.d_flag, 4096); // BAR 探测命中时 d_flag 会换成 blob 洞里的可见页, 此块留作回退
        if (G_aq_rows) { // 注意力份额 (显存不够在 al 内直接报错退出)
            int aq_rc = G_aq_rows / NCHIP;
            al(&ch.d_aqw, (uint64_t)N_LAYER_ * aq_rc * D_);
            al(&ch.d_aqsc, (uint64_t)N_LAYER_ * aq_rc * 2);
            al(&ch.d_aqy, (uint64_t)aq_rc * 4);
        }
        if (G_o_cols) {
            int o_kc = G_o_cols / NCHIP;
            al(&ch.d_oww, (uint64_t)N_LAYER_ * D_ * o_kc);
            al(&ch.d_osc, (uint64_t)N_LAYER_ * D_ * 2);
            al(&ch.d_oy, (uint64_t)D_ * 4);
        }
        if (G_aq_rows || G_o_cols) {
            al(&ch.d_ax, (uint64_t)D_ * 2);
            ck(aclrtMallocHost((void**)&ch.ax_pin, (uint64_t)D_ * 2), "MallocHost ax");
            ck(aclrtMallocHost((void**)&ch.aq_pin, (uint64_t)(G_aq_rows ? G_aq_rows / NCHIP : 1) * 4), "MallocHost aqy");
            ck(aclrtMallocHost((void**)&ch.oy_pin, (uint64_t)D_ * 4), "MallocHost oy");
        }
        if (G_kv_y > 0) { // split-KV 分片 (容量精确公式 + 1024 对齐, 启动即全分配)
            int64_t cc = kv_ccount(ctx, c);
            ch.kv_cap = cc ? (cc + 1023) / 1024 * 1024 : 1024;
            al(&ch.d_kvk, (uint64_t)10 * 8 * ch.kv_cap * 192);
            al(&ch.d_kvks, (uint64_t)10 * 8 * ch.kv_cap * 2);
            al(&ch.d_kvv, (uint64_t)10 * 8 * ch.kv_cap * 128);
            al(&ch.d_kvvs, (uint64_t)10 * 8 * ch.kv_cap * 2);
            al(&ch.d_kvpo, (uint64_t)64 * 2048 * 4);
            al(&ch.d_kvpml, (uint64_t)64 * 32 * 4);
            al(&ch.d_kvout, 66560);
            al(&ch.d_kvup, 27424);
            ck(aclrtMallocHost((void**)&ch.kvo_pin, 66560), "MallocHost kvo");
        }
        if (G_kv_nh > 0 && c < G_kv_nh * G_kv_m) { // 按维度拆分片 (本芯 1 个头的全上下文, V 只存本芯列切片)
            int vw = 128 / G_kv_m;
            ch.kv_cap = ((int64_t)ctx + 1023) / 1024 * 1024;
            al(&ch.d_kvk, (uint64_t)10 * ch.kv_cap * 192);
            al(&ch.d_kvks, (uint64_t)10 * ch.kv_cap * 2);
            al(&ch.d_kvv, (uint64_t)10 * ch.kv_cap * vw);
            al(&ch.d_kvvs, (uint64_t)10 * ch.kv_cap * 2);
            al(&ch.d_kvpo, (uint64_t)8 * vw * 16 * 4);
            al(&ch.d_kvpml, 8 * 32 * 4);
            al(&ch.d_kvout, (uint64_t)vw * 16 * 4 + 128);
            al(&ch.d_kvup, 3456);
            ck(aclrtMallocHost((void**)&ch.kvo_pin, (uint64_t)vw * 16 * 4 + 128), "MallocHost kvo1");
            ck(aclrtMallocHost((void**)&ch.kvp_pin, 3456), "MallocHost kvp");
            al(&ch.d_pfqp1, (uint64_t)(PF_T / 8) * 24832); // prefill: 本头面板 ~12.7MB + partial
            al(&ch.d_pfpo1, (uint64_t)(PF_T / 8) * 8 * vw * 16 * 4);
            al(&ch.d_pfpml1, (uint64_t)(PF_T / 8) * 256 * 4);
            ck(aclrtCreateStream(&ch.kvst), "kvpf1 stream");
        }
        for (int b = 0; b < 2; b++) {
            al(&ch.d_pfx[b], (uint64_t)PF_T * D_ * 2);
            al(&ch.d_pfmeta[b], PF_META_B);
            al(&ch.d_pfy16[b], (uint64_t)PF_T * D_ * 2);
        }
        al(&ch.d_pfscr, 8 * PF_SCR);
        al(&ch.d_pfhp, 32ull << 20);
        al(&ch.d_pfout, (uint64_t)PF_T * D_ * 4);
        ck(aclrtMallocHost((void**)&ch.pin, UP_TOTAL), "MallocHost pin");
        ck(aclrtMallocHost((void**)&ch.y_pin, D_ * 4), "MallocHost y");
        ck(aclrtMallocHost((void**)&ch.pf_pin, PF_META_B), "MallocHost pfmeta");
        ck(aclrtMallocHost((void**)&ch.pfy_pin, (uint64_t)PF_T * D_ * 2), "MallocHost pfy");
        ck(aclrtMallocHost((void**)&ch.f_pin, 512), "MallocHost flag");
        ck(aclrtMallocHost((void**)&ch.wpin[0], LAYER_BYTES), "MallocHost w0");
        ck(aclrtMallocHost((void**)&ch.wpin[1], LAYER_BYTES), "MallocHost w1");
    });
    for (auto& t : ths) t.join();
    ck(aclrtSetCurrentContext(G_chips[0].ctx), "pfx ctx");
    for (int b = 0; b < 2; b++) ck(aclrtMallocHost((void**)&G_pfx_pin[b], (uint64_t)PF_T * D_ * 2), "MallocHost pfx"); // 共享 ACL pinned (跨芯全速)
    if (G_aq_rows) ck(aclrtMallocHost((void**)&G_ax_pin, (uint64_t)D_ * 2), "MallocHost axsh");
    if (G_kv_y > 0 || G_kv_nh > 0) ck(aclrtMallocHost((void**)&G_kvq_pin, 27424), "MallocHost kvq");
    if (!getenv("MIMO_NPU_NOBAR") && Bar::open_map()) { // doorbell 标志页探测
        int32_t seeds[NCHIP];
        for (int c = 0; c < NCHIP; c++) {
            Chip& ch = G_chips[c];
            seeds[c] = (int32_t)(std::chrono::steady_clock::now().time_since_epoch().count() ^ (getpid() << 8) ^ (c << 28));
            chip_bind(c);
            ck(ACLRT_LAUNCH_KERNEL(k_tagfill)(8, ch.st, ch.d_w, (int32_t)((LAYER_BYTES * N_MOE + EXP_BYTES) / 4096), seeds[c]), "tagfill");
        }
        for (int c = 0; c < NCHIP; c++) { chip_bind(c); ck(aclrtSynchronizeStream(G_chips[c].st), "tagfill sync"); }
        uint64_t offs[NCHIP];
        volatile int32_t* bars[NCHIP];
        aclrtContext ctxs[NCHIP];
        void* blobs[NCHIP];
        for (int c = 0; c < NCHIP; c++) { ctxs[c] = G_chips[c].ctx; blobs[c] = G_chips[c].d_w; }
        Bar::probe_blob(NCHIP, ctxs, blobs, LAYER_BYTES * N_MOE + EXP_BYTES, seeds, offs, bars);
        for (int c = 0; c < NCHIP; c++) {
            if (!bars[c]) continue;
            Chip& ch = G_chips[c];
            ch.hole = (int32_t)(offs[c] / EXP_BYTES);
            ch.d_flag = (char*)ch.d_w + offs[c];
            ch.barf = bars[c];
            ck(aclrtMemset(ch.d_flag, 4096, 0, 4096), "flag 清零");
        }
    }
    load_all(fds, eoff);
    attn_load(fds, qkv_off, o_off);
    G_npu_on = true;
}

// 入队一个注意力 gemv 回合 (which 0=qkv 行切 1=o 列切), 门铃 gate=done=seq
void enqueue_agv(int c, int L, int which, int32_t seq) {
    Chip& ch = G_chips[c];
    if (which == 0) {
        int aq_rc = G_aq_rows / NCHIP;
        ck(ACLRT_LAUNCH_KERNEL(k_w8agv)(8, ch.st, (char*)ch.d_aqw + (uint64_t)L * aq_rc * D_, (char*)ch.d_aqsc + (uint64_t)L * aq_rc * 2, ch.d_ax, ch.d_aqy, aq_rc / 16, D_, ch.d_flag, seq, seq), "agv qkv");
        return;
    }
    int o_kc = G_o_cols / NCHIP;
    ck(ACLRT_LAUNCH_KERNEL(k_w8agv)(8, ch.st, (char*)ch.d_oww + (uint64_t)L * D_ * o_kc, (char*)ch.d_osc + (uint64_t)L * D_ * 2, ch.d_ax, ch.d_oy, D_ / 16, o_kc, ch.d_flag, seq, seq), "agv o");
}

void enqueue_kv(int c, int gl, int64_t nrows, int32_t ins_slot, int32_t seq) { // split-KV 扫描回合: k_kvdec (门铃) + k_kvmrg (完成)
    Chip& ch = G_chips[c];
    int64_t lk = (int64_t)gl * 8 * ch.kv_cap; // 层偏移 (行单位)
    ck(ACLRT_LAUNCH_KERNEL(k_kvdec)(8, ch.st, (char*)ch.d_kvk + lk * 192, (char*)ch.d_kvks + lk * 2, (char*)ch.d_kvv + lk * 128, (char*)ch.d_kvvs + lk * 2,
                                    ch.d_kvup, ch.d_kvpo, ch.d_kvpml, (int32_t)nrows, (int32_t)ch.kv_cap, ins_slot, ch.d_flag, seq, 0), "kvdec");
    ck(ACLRT_LAUNCH_KERNEL(k_kvmrg)(8, ch.st, ch.d_kvpo, ch.d_kvpml, ch.d_kvout, (char*)ch.d_kvout + 65536, ch.d_flag, seq), "kvmrg");
}

void enqueue_kvh(int c, int gl, int64_t nrows, int32_t ins_slot, int32_t seq) { // 按维度拆扫描回合: k_kvdec1 (门铃) + k_kvmrg1 (完成)
    Chip& ch = G_chips[c];
    int vw = 128 / G_kv_m;
    int64_t lk = (int64_t)gl * ch.kv_cap;
    ck(ACLRT_LAUNCH_KERNEL(k_kvdec1)(8, ch.st, (char*)ch.d_kvk + lk * 192, (char*)ch.d_kvks + lk * 2, (char*)ch.d_kvv + lk * vw, (char*)ch.d_kvvs + lk * 2,
                                     ch.d_kvup, ch.d_kvpo, ch.d_kvpml, (int32_t)nrows, (int32_t)ch.kv_cap, ins_slot, vw, ch.d_flag, seq, 0), "kvdec1");
    ck(ACLRT_LAUNCH_KERNEL(k_kvmrg1)(8, ch.st, ch.d_kvpo, ch.d_kvpml, ch.d_kvout, (char*)ch.d_kvout + (uint64_t)vw * 16 * 4, vw, ch.d_flag, seq), "kvmrg1");
}

// ---- 按维度拆 prefill (v0 同步版): 批量 KV 行上传 + k_kvpf1 独立流 ----
// stg: GPU rope_pf 产出的行 staging [T][2592] (尾部头有效); 本芯取头 h 的 K/scales + V 列切片, 槽 = 位置 (p0+t)
void kvh_pf_upload(int gl, int64_t p0, int T, const uint8_t* stg) {
    int vw = 128 / G_kv_m;
    for (int c = 0; c < G_kv_nh * G_kv_m; c++) {
        Chip& ch = G_chips[c];
        int h = 8 - G_kv_nh + c / G_kv_m, j = c % G_kv_m;
        chip_bind(c);
        int64_t g0 = p0 / 16, ng = (p0 + T - 1) / 16 - g0 + 1;
        static thread_local std::vector<uint8_t> img, vimg, scimg;
        img.resize((size_t)ng * 3072);
        vimg.resize((size_t)T * vw);
        scimg.resize((size_t)T * 2);
        uint8_t* kb = (uint8_t*)ch.d_kvk + (uint64_t)gl * ch.kv_cap * 192;
        ck(aclrtMemcpy(img.data(), img.size(), kb + (uint64_t)g0 * 3072, img.size(), ACL_MEMCPY_DEVICE_TO_HOST), "kvhpf k d2h"); // 边缘组保旧行
        for (int t = 0; t < T; t++) {
            const uint8_t* src = stg + (uint64_t)t * 2592 + (uint64_t)h * 192;
            int64_t sl = p0 + t;
            uint8_t* grp = img.data() + (sl / 16 - g0) * 3072 + (sl % 16) * 32;
            for (int kk = 0; kk < 192; kk += 32) memcpy(grp + (kk / 32) * 512, src + kk, 32);
        }
        ck(aclrtMemcpy(kb + (uint64_t)g0 * 3072, img.size(), img.data(), img.size(), ACL_MEMCPY_HOST_TO_DEVICE), "kvhpf k h2d");
        for (int t = 0; t < T; t++) memcpy(vimg.data() + (size_t)t * vw, stg + (uint64_t)t * 2592 + 1568 + (uint64_t)h * 128 + (uint64_t)j * vw, vw);
        ck(aclrtMemcpy((uint8_t*)ch.d_kvv + ((uint64_t)gl * ch.kv_cap + p0) * vw, vimg.size(), vimg.data(), vimg.size(), ACL_MEMCPY_HOST_TO_DEVICE), "kvhpf v h2d");
        for (int t = 0; t < T; t++) memcpy(scimg.data() + (size_t)t * 2, stg + (uint64_t)t * 2592 + 1536 + (uint64_t)h * 2, 2);
        ck(aclrtMemcpy((uint8_t*)ch.d_kvks + ((uint64_t)gl * ch.kv_cap + p0) * 2, scimg.size(), scimg.data(), scimg.size(), ACL_MEMCPY_HOST_TO_DEVICE), "kvhpf ks h2d");
        for (int t = 0; t < T; t++) memcpy(scimg.data() + (size_t)t * 2, stg + (uint64_t)t * 2592 + 1552 + (uint64_t)h * 2, 2);
        ck(aclrtMemcpy((uint8_t*)ch.d_kvvs + ((uint64_t)gl * ch.kv_cap + p0) * 2, scimg.size(), scimg.data(), scimg.size(), ACL_MEMCPY_HOST_TO_DEVICE), "kvhpf vs h2d");
    }
}

void kvh_pf_launch(int gl, int64_t p0, int T, const uint8_t* panels) { // panels [8 头][ntile][24832]; 每芯传本头切片, 独立流 seq=0
    int ntile = (T + 7) / 8, vw = 128 / G_kv_m;
    for (int c = 0; c < G_kv_nh * G_kv_m; c++) {
        Chip& ch = G_chips[c];
        int h = 8 - G_kv_nh + c / G_kv_m;
        chip_bind(c);
        ck(aclrtMemcpy(ch.d_pfqp1, (uint64_t)ntile * 24832, panels + (uint64_t)h * (PF_T / 8) * 24832, (uint64_t)ntile * 24832, ACL_MEMCPY_HOST_TO_DEVICE), "kvhpf qp h2d");
        int64_t lk = (int64_t)gl * ch.kv_cap;
        ck(ACLRT_LAUNCH_KERNEL(k_kvpf1)(8, ch.kvst, (char*)ch.d_kvk + lk * 192, (char*)ch.d_kvks + lk * 2, (char*)ch.d_kvv + lk * vw, (char*)ch.d_kvvs + lk * 2,
                                        ch.d_pfqp1, ch.d_pfpo1, ch.d_pfpml1, ntile, T, (int32_t)p0, (int32_t)ch.kv_cap, vw, ch.d_flag, 0, 0), "kvpf1");
    }
}

void kvh_pf_fetch(int c, int T, float* po, float* pml) { // 同步该芯 kvpf1 流并回读 partial
    int ntile = (T + 7) / 8, vw = 128 / G_kv_m;
    Chip& ch = G_chips[c];
    chip_bind(c);
    ck(aclrtSynchronizeStream(ch.kvst), "kvpf1 sync");
    ck(aclrtMemcpy(po, (uint64_t)ntile * 8 * vw * 16 * 4, ch.d_pfpo1, (uint64_t)ntile * 8 * vw * 16 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "kvpf1 po d2h");
    ck(aclrtMemcpy(pml, (uint64_t)ntile * 256 * 4, ch.d_pfpml1, (uint64_t)ntile * 256 * 4, ACL_MEMCPY_DEVICE_TO_HOST), "kvpf1 pml d2h");
}

void enqueue_agv2(int c, int L, int32_t seq_q, int32_t seq_o) { // qkv+o 两相合并 (省一次入队/派发)
    Chip& ch = G_chips[c];
    int aq_rc = G_aq_rows / NCHIP, o_kc = G_o_cols / NCHIP;
    ck(ACLRT_LAUNCH_KERNEL(k_w8agv2)(8, ch.st,
                                     (char*)ch.d_aqw + (uint64_t)L * aq_rc * D_, (char*)ch.d_aqsc + (uint64_t)L * aq_rc * 2, ch.d_aqy, aq_rc / 16, D_, seq_q,
                                     (char*)ch.d_oww + (uint64_t)L * D_ * o_kc, (char*)ch.d_osc + (uint64_t)L * D_ * 2, ch.d_oy, D_ / 16, o_kc, seq_o,
                                     ch.d_ax, ch.d_flag), "agv2");
}

void ring_seq(int c, int32_t seq) { // 数据 h2d 落地后敲铃
    Chip& ch = G_chips[c];
    if (ch.barf) *ch.barf = seq;
    else ck(aclrtMemcpy(ch.d_flag, 4, &seq, 4, ACL_MEMCPY_HOST_TO_DEVICE), "ring");
}


// 入队一层的 kernel 链 (x 已由 CPU 预量化); 层首由 w2gu2 挂门铃
void enqueue_layer(int c, int gate_seq, int done_seq) {
    Chip& ch = G_chips[c];
    char* scr = (char*)ch.d_scr;
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2gu2)(8, ch.st, ch.d_w, scr + UP_TGU, scr + UP_XREP, scr + UP_XAUX, ch.d_yall, scr + UP_WV, ch.d_hall, ch.d_hrep, ch.d_haux, 2 * ROWS_, D_, ch.d_flag, gate_seq, 0), "w2gu2");
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2sp)(8, ch.st, ch.d_w, scr + UP_TDN, ch.d_hrep, ch.d_haux, ch.d_y, D_, FFE_, ch.d_flag, 0, done_seq), "w2sp");
}

// host 侧: 填上传 staging 并 h2d + 敲铃. eids[i] = 专家 id (0..383), wv = 路由权重, repaux = CPU 预量化的 [xrep|xaux]
void upload_ring(int c, int m, const int* eids, const float* wv, const uint8_t* repaux, int gate_seq) {
    Chip& ch = G_chips[c];
    memcpy(ch.pin + UP_XREP, repaux, REPAUX_B);
    int64_t* tg = (int64_t*)(ch.pin + UP_TGU);
    int64_t* td = (int64_t*)(ch.pin + UP_TDN);
    for (int i = 0; i < TOPK_N; i++) {
        uint64_t g = (uint64_t)m * N_NPU_EXP + eids[i]; // 全局专家序号 -> 物理槽 (洞槽之后 +1)
        uint64_t base = (g + (g >= (uint64_t)ch.hole ? 1 : 0)) * EXP_BYTES;
        tg[i] = (int64_t)base;
        td[i] = (int64_t)(base + GU_BYTES);
    }
    memcpy(ch.pin + UP_WV, wv, 32);
    ck(aclrtMemcpy(ch.d_scr, UP_TOTAL, ch.pin, UP_TOTAL, ACL_MEMCPY_HOST_TO_DEVICE), "h2d scr");
    if (ch.barf) *ch.barf = gate_seq; // BAR MMIO 敲铃 (数据 h2d 同步拷贝已落地; UC 写有序)
    else ck(aclrtMemcpy(ch.d_flag, 4, &gate_seq, 4, ACL_MEMCPY_HOST_TO_DEVICE), "ring");
}

bool poll_done(int c, int32_t seq) { // 8 个 block 槽全部 >= seq (轮询不走 BAR 直读, 见 glm 实测)
    Chip& ch = G_chips[c];
    ck(aclrtMemcpy(ch.f_pin, 512, (char*)ch.d_flag + 64, 512, ACL_MEMCPY_DEVICE_TO_HOST), "poll");
    for (int b = 0; b < 8; b++) if (ch.f_pin[b * 16] < seq) return false;
    return true;
}

// ---- prefill chunk: 上传本层 x (f16 [T][6144], 须为 ACL pinned) + meta ([etab][tix][wrt][hoff]), 入队 k_pf_gu + k_pf_down ----
void pf_upload(int c, int par, const uint8_t* xh, int T, const uint8_t* meta) { // par = 批奇偶 (gen&1)
    Chip& ch = G_chips[c];
    memcpy(ch.pf_pin, meta, PF_META_B);
    ck(aclrtMemcpy(ch.d_pfx[par], (uint64_t)T * D_ * 2, xh, (uint64_t)T * D_ * 2, ACL_MEMCPY_HOST_TO_DEVICE), "pf x");
    ck(aclrtMemcpy(ch.d_pfmeta[par], PF_META_B, ch.pf_pin, PF_META_B, ACL_MEMCPY_HOST_TO_DEVICE), "pf meta");
}

void pf_run_layer(int c, int m, int T, int par, int32_t done_seq) { // 入队本层 chunk FFN (gu + down, 流内串行即交接同步)
    Chip& ch = G_chips[c];
    char* meta = (char*)ch.d_pfmeta[par];
    char* tix = meta + PF_ETAB_B;
    char* wrt = tix + PF_TIX_B;
    char* hoff = wrt + PF_TIX_B;
    ck(ACLRT_LAUNCH_KERNEL(k_pf_gu)(8, ch.st, ch.d_w, meta, hoff, tix, wrt, ch.d_pfx[par], ch.d_pfscr, ch.d_pfhp, m, T, ch.hole, ch.d_flag, 0, 0), "pf_gu");
    ck(ACLRT_LAUNCH_KERNEL(k_pf_down)(8, ch.st, ch.d_w, meta, hoff, tix, ch.d_pfhp, ch.d_pfout, ch.d_pfy16[par], m, T, ch.hole, ch.d_flag, 0, done_seq), "pf_down");
}

// ---- 每芯常驻 worker (整 token 预下发 + 自旋流水), main 只发布数据与收归约 ----
std::atomic<uint64_t> G_tok_gen{0};
std::atomic<int> G_pub{-1}; // 本 token 已发布的 moe 层号
std::atomic<int> G_collect{0}; // 已收 partial 计数 (NCHIP x 层)
std::atomic<bool> G_stop{false};
std::atomic<int> G_moe_cnt{0};
int G_slots_sh[TOPK_N];
float G_wv_sh[TOPK_N];
const uint8_t* G_repaux_sh = nullptr;
std::vector<std::thread> G_workers;
std::atomic<bool> G_run{false}; // true = worker 热自旋等工作, false = 停靠睡眠
std::mutex G_run_mu;
std::condition_variable G_run_cv;

void workers_run(bool on) {
    {
        std::lock_guard<std::mutex> lk(G_run_mu);
        G_run.store(on, std::memory_order_release);
    }
    if (on) G_run_cv.notify_all();
}

void worker_park() {
    std::unique_lock<std::mutex> lk(G_run_mu);
    G_run_cv.wait(lk, [] { return G_run.load(std::memory_order_relaxed) || G_stop.load(std::memory_order_relaxed); });
}

double npu_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void wait_done_attn(int c, int32_t seq, double spin) { // 注意力回合等完成: 贴身时钟自旋 + BAR 直读 (退回 memcpy 轮询)
    Chip& ch = G_chips[c];
    if (ch.barf) for (double tr = npu_now(); npu_now() - tr < spin;) {}
    if (G_barpoll && ch.barf) {
        for (int b = 0; b < 8; b++) while (ch.barf[16 + 16 * b] < seq) {}
        return;
    }
    while (!poll_done(c, seq)) {}
}

void worker_main(int c) {
    ck(aclrtSetCurrentContext(G_chips[c].ctx), "worker ctx");
    uint64_t seen = 0;
    while (!G_stop.load(std::memory_order_relaxed)) {
        uint64_t g = G_tok_gen.load(std::memory_order_acquire);
        if (g == seen) {
            if (!G_run.load(std::memory_order_relaxed)) worker_park();
            continue;
        }
        seen = g;
        Chip& ch = G_chips[c];
        int cnt = G_moe_cnt.load(std::memory_order_relaxed);
        int aq = G_aq_rows ? 1 : 0, o = G_o_cols ? 1 : 0;
        int aq_rc = G_aq_rows / NCHIP, o_kc = G_o_cols / NCHIP;
        int64_t pos = G_tok_pos.load(std::memory_order_relaxed);
        bool kva = G_kv_y > 0 && pos >= G_kv_t0; // 本 token kv 回合是否激活
        int64_t kv_n = kva ? kv_ccount(pos + 1, c) : 0;
        int kv_ow = kva ? kv_owner(pos) : -2;
        int32_t kv_ins = (kva && kv_ow == c) ? (int32_t)(kv_n - 1) : -1;
        bool kvhm = G_kv_nh > 0, kvhA = kvhm && c < G_kv_nh * G_kv_m; // 按维度拆模式 / 本芯持切片
        int32_t base = ch.seq, s = 0;
        int gl = 0;
        for (int L = 0; L < N_LAYER_; L++) { // 整 token 预下发: 每层 [qkv][kv][o][ffn] 回合, 流内顺序 = 发布顺序
            bool kvl = kva && KV_GBL[L];
            if (aq && o && !kvl) { enqueue_agv2(c, L, base + s + 1, base + s + 2); s += 2; }
            else {
                if (aq) enqueue_agv(c, L, 0, base + ++s);
                if (kvl) { s++; enqueue_kv(c, gl, kv_n, kv_ins, base + s); }
                if (o) enqueue_agv(c, L, 1, base + ++s);
            }
            if (kvhm && KV_GBL[L] && kvhA) { s++; enqueue_kvh(c, gl, pos + 1, (int32_t)pos, base + s); }
            if (KV_GBL[L]) gl++;
            if (L >= 1 && L <= cnt) { s++; enqueue_layer(c, base + s, base + s); }
        }
        ch.seq = base + s;
        int ridx = 0;
        s = 0;
        for (int L = 0; L < N_LAYER_; L++) {
            if (aq) {
                s++;
                double t0 = c == 0 && G_diag ? npu_now() : 0;
                while (G_pub.load(std::memory_order_acquire) < ridx) {}
                double t1 = c == 0 && G_diag ? npu_now() : 0;
                ck(aclrtMemcpy(ch.d_ax, (uint64_t)D_ * 2, G_ax_sh, (uint64_t)D_ * 2, ACL_MEMCPY_HOST_TO_DEVICE), "ax h2d"); // G_ax_sh = 共享 ACL pinned, 免 staging
                ring_seq(c, base + s);
                double t2 = c == 0 && G_diag ? npu_now() : 0;
                wait_done_attn(c, base + s, G_aq_spin);
                double t3 = c == 0 && G_diag ? npu_now() : 0;
                ck(aclrtMemcpy(ch.aq_pin, (uint64_t)aq_rc * 4, ch.d_aqy, (uint64_t)aq_rc * 4, ACL_MEMCPY_DEVICE_TO_HOST), "aqy d2h");
                if (G_diag) G_aqc_t[c] = npu_now();
                G_collect.fetch_add(1, std::memory_order_release);
                if (c == 0 && G_diag) {
                    double t4 = npu_now();
                    G_aq_t[0] += t1 - t0; G_aq_t[1] += t2 - t1; G_aq_t[2] += t3 - t2; G_aq_t[3] += t4 - t3;
                    if (++G_aq_tn % (70 * 32) == 0) fprintf(stderr, "🔬 aq 回合(芯0 均值 µs): 等发布 %.1f 上传+铃 %.1f 自旋+poll %.1f 回读 %.1f\n", G_aq_t[0] / G_aq_tn * 1e6, G_aq_t[1] / G_aq_tn * 1e6, G_aq_t[2] / G_aq_tn * 1e6, G_aq_t[3] / G_aq_tn * 1e6);
                }
                ridx++;
            }
            if (kva && KV_GBL[L]) { // kv 扫描回合: 上传 qpkt (+属主行) -> 铃 -> 等 -> 回收芯级 (o, M, L)
                s++;
                while (G_pub.load(std::memory_order_acquire) < ridx) {}
                uint64_t up = 24832 + (kv_ow == c ? 2592 : 0);
                ck(aclrtMemcpy(ch.d_kvup, up, G_kvq_sh, up, ACL_MEMCPY_HOST_TO_DEVICE), "kv h2d");
                ring_seq(c, base + s);
                double est = (double)kv_n * 2592.0 / 70e9 + 6e-6;
                if (ch.barf) for (double tr = npu_now(); npu_now() - tr < est;) {}
                while (!poll_done(c, base + s)) {}
                ck(aclrtMemcpy(ch.kvo_pin, 66560, ch.d_kvout, 66560, ACL_MEMCPY_DEVICE_TO_HOST), "kvo d2h");
                G_collect.fetch_add(1, std::memory_order_release);
                ridx++;
            }
            if (kvhm && KV_GBL[L]) { // 按维度拆 kv 回合: 上传 payload -> 铃 -> 等 -> 回收 (o 切片, M, L); 不持切片的芯只对齐计数
                while (G_pub.load(std::memory_order_acquire) < ridx) {}
                if (kvhA) {
                    s++;
                    ck(aclrtMemcpy(ch.d_kvup, 3456, ch.kvp_pin, 3456, ACL_MEMCPY_HOST_TO_DEVICE), "kvh h2d");
                    ring_seq(c, base + s);
                    double est = (double)(pos + 1) * (194.0 + 128.0 / G_kv_m) / 60e9 + 6e-6; // 本芯扫描字节量 / 实测速率
                    if (ch.barf) for (double tr = npu_now(); npu_now() - tr < est;) {}
                    while (!poll_done(c, base + s)) {}
                    int vw = 128 / G_kv_m;
                    ck(aclrtMemcpy(ch.kvo_pin, (uint64_t)vw * 16 * 4 + 128, ch.d_kvout, (uint64_t)vw * 16 * 4 + 128, ACL_MEMCPY_DEVICE_TO_HOST), "kvh d2h");
                }
                G_collect.fetch_add(1, std::memory_order_release);
                ridx++;
            }
            if (o) {
                s++;
                while (G_pub.load(std::memory_order_acquire) < ridx) {}
                memcpy(ch.ax_pin, G_ox_sh + (uint64_t)c * o_kc * 2, (uint64_t)o_kc * 2);
                ck(aclrtMemcpy(ch.d_ax, (uint64_t)o_kc * 2, ch.ax_pin, (uint64_t)o_kc * 2, ACL_MEMCPY_HOST_TO_DEVICE), "ox h2d");
                ring_seq(c, base + s);
                wait_done_attn(c, base + s, G_o_spin);
                ck(aclrtMemcpy(ch.oy_pin, (uint64_t)D_ * 4, ch.d_oy, (uint64_t)D_ * 4, ACL_MEMCPY_DEVICE_TO_HOST), "oy d2h");
                G_collect.fetch_add(1, std::memory_order_release);
                ridx++;
            }
            if (L >= 1 && L <= cnt) {
                s++;
                while (G_pub.load(std::memory_order_acquire) < ridx) {} // 等 main 发布本层数据 (热自旋)
                upload_ring(c, L - 1, G_slots_sh, G_wv_sh, G_repaux_sh, base + s);
                if (ch.barf) for (double tr = npu_now(); npu_now() - tr < 90e-6;) {} // 链 ~119µs: 前段纯时钟自旋, 不去挤邻芯传输
                while (!poll_done(c, base + s)) {}
                ck(aclrtMemcpy(ch.y_pin, D_ * 4, ch.d_y, D_ * 4, ACL_MEMCPY_DEVICE_TO_HOST), "worker d2h");
                G_collect.fetch_add(1, std::memory_order_release);
                ridx++;
            }
        }
    }
}

// ---- prefill chunk worker (每芯一个常驻线程): 新批优先上传+排队 (与在飞 kernel 重叠), 空闲时轮询收最老批的 y (结构自 glm pf_worker) ----
struct PfPub { int layer, T; const uint8_t* x; const uint8_t* meta; };
PfPub G_pfl_slot[2]; // 按 gen 奇偶的发布参数槽 (host 最多领先在飞批 1 个)
std::atomic<uint64_t> G_pfl_gen{0}; // 已发布批数 (单调)
std::atomic<uint64_t> G_pfl_done{0}; // 已完成 (批 x 芯) 累计数 (单调)
std::atomic<uint64_t> G_pfx_done{0}; // 共享 pinned x 已就绪的最新 gen (芯 0 填, 其余芯等标志后 h2d)
double G_pf_t[NCHIP][4] = {}; // 每芯相位累计秒: 0 等共享x+上传 1 入队 2 空poll (在飞等待) 3 y d2h; 批数 = G_pf_tn
int G_pf_tn = 0;

void pf_worker(int c) {
    ck(aclrtSetCurrentContext(G_chips[c].ctx), "pf ctx");
    Chip& ch = G_chips[c];
    uint64_t gen = 0;
    struct { int32_t seq; int par, T; } pend[2];
    int np = 0; // 在飞批数 (host 保证 <= 2)
    while (!G_stop.load(std::memory_order_relaxed)) {
        if (np < 2 && G_pfl_gen.load(std::memory_order_acquire) > gen) {
            gen++;
            const PfPub& pb = G_pfl_slot[gen & 1];
            double t0 = npu_now();
            if (c == 0) { // x 入共享 ACL pinned 只做一份; 槽位复用间隔 >= 2 批, join 纪律保证 h2d 已完成
                memcpy(G_pfx_pin[gen & 1], pb.x, (uint64_t)pb.T * D_ * 2);
                G_pfx_done.store(gen, std::memory_order_release);
            } else while (G_pfx_done.load(std::memory_order_acquire) < gen) {}
            pf_upload(c, (int)(gen & 1), G_pfx_pin[gen & 1], pb.T, pb.meta);
            double t1 = npu_now();
            ch.seq++;
            pf_run_layer(c, pb.layer, pb.T, (int)(gen & 1), ch.seq);
            G_pf_t[c][0] += t1 - t0;
            G_pf_t[c][1] += npu_now() - t1;
            if (c == 0) G_pf_tn++;
            pend[np].seq = ch.seq;
            pend[np].par = (int)(gen & 1);
            pend[np++].T = pb.T;
            continue;
        }
        if (np == 0) {
            if (!G_run.load(std::memory_order_relaxed)) worker_park(); // 有在飞批时不停靠
            continue;
        }
        double t2 = npu_now();
        bool okp = poll_done(c, pend[0].seq);
        G_pf_t[c][2] += npu_now() - t2;
        if (!okp) continue;
        double t3 = npu_now();
        ck(aclrtMemcpy(ch.pfy_pin, (uint64_t)pend[0].T * D_ * 2, ch.d_pfy16[pend[0].par], (uint64_t)pend[0].T * D_ * 2, ACL_MEMCPY_DEVICE_TO_HOST), "pf y d2h");
        G_pf_t[c][3] += npu_now() - t3;
        G_pfl_done.fetch_add(1, std::memory_order_release);
        pend[0] = pend[1];
        np--;
    }
}

void pf_publish(int m, int T, const uint8_t* xh, const uint8_t* meta) { // 发布一批 (不等); host 缓冲 join 前不改写
    if (!G_run.load(std::memory_order_relaxed)) workers_run(true);
    uint64_t g = G_pfl_gen.load(std::memory_order_relaxed) + 1;
    G_pfl_slot[g & 1] = {m, T, xh, meta};
    G_pfl_gen.store(g, std::memory_order_release);
}
uint64_t pf_published() { return G_pfl_gen.load(std::memory_order_relaxed); }
void pf_join_upto(uint64_t k) { while (G_pfl_done.load(std::memory_order_acquire) < (uint64_t)NCHIP * k) {} } // 等前 k 批全部完成 (含 y 回读)

void start_workers() { for (int c = 0; c < NCHIP; c++) { G_workers.emplace_back(worker_main, c); G_workers.back().detach(); G_workers.emplace_back(pf_worker, c); G_workers.back().detach(); } }
int G_pub_cnt = 0; // main 线程本 token 已发布回合数 (worker 侧按 ridx 对齐)
void start_token(int moe_cnt, int64_t pos) {
    if (!G_run.load(std::memory_order_relaxed)) workers_run(true);
    G_moe_cnt.store(moe_cnt, std::memory_order_relaxed);
    G_tok_pos.store(pos, std::memory_order_relaxed);
    G_pub.store(-1, std::memory_order_relaxed);
    G_collect.store(0, std::memory_order_relaxed);
    G_pub_cnt = 0;
    G_tok_gen.fetch_add(1, std::memory_order_release);
}
int publish(int m, const int* eids, const float* wv, const uint8_t* repaux) { // 返回回合号 (配 wait_round)
    (void)m;
    memcpy(G_slots_sh, eids, sizeof(G_slots_sh));
    memcpy(G_wv_sh, wv, sizeof(G_wv_sh));
    G_repaux_sh = repaux;
    G_pub.store(G_pub_cnt, std::memory_order_release);
    return G_pub_cnt++;
}
int publish_ax(const uint8_t* x16) { // qkv 回合: x f16 [6144]
    G_ax_sh = x16;
    G_pub.store(G_pub_cnt, std::memory_order_release);
    return G_pub_cnt++;
}
int publish_ox(const uint8_t* ox16) { // o 回合: attn_out 尾段 f16 [o_cols]
    G_ox_sh = ox16;
    G_pub.store(G_pub_cnt, std::memory_order_release);
    return G_pub_cnt++;
}
int publish_kv(const uint8_t* qpkt) { // kv 扫描回合: qpkt = q A8 面板 + 当前行
    G_kvq_sh = qpkt;
    G_pub.store(G_pub_cnt, std::memory_order_release);
    return G_pub_cnt++;
}
int publish_kvh() { // 按维度拆 kv 回合: payload 已由 main 写进各芯 kvp_pin
    G_pub.store(G_pub_cnt, std::memory_order_release);
    return G_pub_cnt++;
}
void wait_round(int r) { while (G_collect.load(std::memory_order_acquire) < NCHIP * (r + 1)) {} }

} // namespace Npu
} // namespace

#endif
