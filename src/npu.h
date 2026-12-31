#ifndef MIMO_NPU_H
#define MIMO_NPU_H

// MiMo V2.6 Pro NPU 侧 (NCHIP x 310P3): 全部 384 个路由专家 W2A8 affine 纯 TP (每芯 gate/up 256 行 + down 256 列切片)
// 结构照搬 glm5.3-mixed/npu.h (worker/doorbell/BAR/加载流水), 格式换 W2 affine (repack_w2.h + kernels_mimo_npu.cpp)
// 每芯每层链: k_gemm_w2gu2 (每核独吞一专家, 尾部融合 silu+qx8+hrep/haux) -> k_gemm_w2sp -> done
// 权重源 = 自包含 checkpoint 的 npu_experts_2bit/layer_NN.bin (v3 纯二进制, 专家张量偏移由 mimo.cpp 按固定布局算出传入), 加载期 repack, 磁盘只读
// bits=4 (W4A8 对称, 12 芯, 64 粒度切分 8x192+4x128 轻芯轮转) 与 bits=2 共存于本文件 (G_bits 分支), 布局/推导见 notes/w4_12chip.md
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <cstdint>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>
#include "bar.h"
#include "repack_w2.h"
#include "repack_w4.h"
#include "aclrtlaunch_k_db_gate.h"
#include "aclrtlaunch_k_tagfill.h"
#include "aclrtlaunch_k_gemm_w2gu2.h"
#include "aclrtlaunch_k_gemm_w2sp.h"
#include "aclrtlaunch_k_gemm_w4gu2.h"
#include "aclrtlaunch_k_gemm_w4sp.h"
#include "aclrtlaunch_k_pf_gu4.h"
#include "aclrtlaunch_k_pf_down4.h"
#include "aclrtlaunch_k_pf_gu.h"
#include "aclrtlaunch_k_pf_down.h"

namespace {
namespace Npu {

const int NCHIP = 8, N_MOE = 69, TOPK_N = 8, N_NPU_EXP = 384, N_LAYER_ = 70; // NCHIP = bits=2 的芯数 (W2 几何常量用)
const int MAXCHIP = 12; // bits=4 用 12 芯; 数组按最大芯数定
int G_nchip = NCHIP; // 运行时芯数 (bits=2: 8, bits=4: 12)
int G_bits = 2;
const int D_ = 6144, FFE_ = 2048, ROWS_ = FFE_ / NCHIP; // bits=2: 每芯 gu 行 / down 列 = 256
const uint64_t SPB_GU = 43008, GU_BLK = 12 * SPB_GU, GU_BYTES = 2 * GU_BLK; // 1032192
const uint64_t SPB_DN = 21504, DN_BYTES = 8 * 3 * SPB_DN; // 516096
const uint64_t EXP_BYTES = GU_BYTES + DN_BYTES; // 1548288 = 严格 2.625 bpw (Σu 片上用全 1 mmad 现算, 不存 W2 平面)
const uint64_t LAYER_BYTES = (uint64_t)N_NPU_EXP * EXP_BYTES;
// ---- bits=4 (W4A8 对称, 64 粒度切分, 见 notes/w4_12chip.md): 每专家 8 芯 x192 + 4 芯 x128, 轻芯按专家号轮转 ----
inline int w4_w(int e, int c) { return ((c - e) % 12 + 12) % 12 < 8 ? 192 : 128; } // 芯 c 为专家 e 的列宽
inline int w4_col0(int e, int c) { int o = 0; for (int i = 0; i < c; i++) o += w4_w(e, i); return o; } // 列起点
const uint64_t W4_LAYER_B = 256ull * RepackW4::exp_bytes4(192) + 128ull * RepackW4::exp_bytes4(128); // 每芯每层 629145600 (均匀)
uint64_t G_e4off[MAXCHIP][N_NPU_EXP]; // 层内专家槽偏移 (变长槽前缀和, 与层无关; init 填)
// 上传 scratch 布局: CPU 预量化 [xu 紧凑 [KS][128B]][全 1 区 768B 补到 1024][xaux 5 平面] + 专家表 + 路由权 (+W4 列宽表)
// (m=2 fractal 布局由 kernel 片上 strided DataCopy 散射生成, 上传保持紧凑)
const int KS_ = D_ / 128, XREP_B = D_ + 1024, XAUX_B = KS_ * 8 * 5 * 4, REPAUX_B = XREP_B + XAUX_B; // 7168 + 7680
const int UP_XREP = 0, UP_XAUX = XREP_B, UP_TGU = REPAUX_B, UP_TDN = UP_TGU + 64, UP_WV = UP_TDN + 64, UP_WD = UP_WV + 32, UP_TOTAL = UP_WD + 32; // UP_WD 仅 bits=4 用
// prefill chunk 常量 (与 kernels_mimo_npu.cpp 的 PF_* 一致)
const int PF_T = 4096, PF_MC = 64;
const uint64_t PF_SCR = 48ull * 4 * 4096 + 64ull * 512 * 4 + 12ull * 4 * 512; // 每核 x 打包区 + yg + xs 池 (末项与 kernel 侧 PF_XS 对齐; 此前漏算导致核 7 的 yg 区超出分配 ~172KB, 靠分配粒度余量未出事)
const int PF_ETAB_B = N_NPU_EXP * 2 * 4, PF_TIX_B = (PF_T * 8 + 8) * 4, PF_HOFF_B = N_NPU_EXP * 4;
const int PF_META_B = PF_ETAB_B + 2 * PF_TIX_B + PF_HOFF_B; // [etab][tix][wrt][hoff]
const int PF_W4EXT_B = N_NPU_EXP * 8 + N_NPU_EXP * 4 + 32; // bits=4 per-chip 扩展段 [wgu 层内槽偏移 i64 [384]][wexp 列宽 i32 [384]][holeb i64][holesz i64][16B pad] (凑 32B 整倍数供 DataCopy; init 时写入 d_pfmeta 两份, 之后不变)
const int PF_META4_B = PF_META_B + PF_W4EXT_B;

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
    void *d_pfx[2] = {}, *d_pfmeta[2] = {}, *d_pfscr = nullptr, *d_pfhp = nullptr, *d_pfout = nullptr, *d_pfy16[2] = {}; // prefill: x f16 池/meta (批奇偶双份)/每核 scr/hp 池/y f32/y f16 回传
    uint8_t* wpin[2] = {}; // 加载期 repack 输出 staging (pinned, 奇偶双缓冲, 载完释放)
    uint8_t* pin = nullptr; // UP_TOTAL 上传 staging (pinned)
    float* y_pin = nullptr; // [D_] partial 回收 (pinned)
    uint8_t* pf_pin = nullptr; // prefill meta 上传 staging (pinned)
    uint8_t* pfy_pin = nullptr; // prefill y f16 回收 (pinned, [PF_T][D_] f16)
    int32_t* f_pin = nullptr; // doorbell 轮询读缓冲 (pinned, 512B)
    volatile int32_t* barf = nullptr; // d_flag 的 BAR MMIO 直访指针 (探测命中时非空)
    int32_t hole = N_MOE * N_NPU_EXP; // 权重 blob 的洞槽 (全局专家序号), 默认在末尾 = 恒等 (bits=2 槽均匀, kernel 侧也用)
    uint64_t holeb = ~0ull, holesz = 0; // 洞的字节起点与长度 (两种 bits 的 host 侧统一表达; bits=2 时 = hole*EXP_BYTES/EXP_BYTES)
    int32_t seq = 0; // 门铃/完成序号 (单调, decode 与 prefill 共用, 两者不并发)
};
Chip G_chips[MAXCHIP];
bool G_npu_on = false;
uint8_t* G_pfx_pin[2] = {}; // prefill x 共享 ACL pinned (芯 0 填一份, 各芯直接 h2d), 批奇偶双份

void chip_bind(int c) { ck(aclrtSetCurrentContext(G_chips[c].ctx), "SetCurrentContext"); }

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

// bits=4: 打包专家 e 在芯 c 的切片 (列宽 w4_w(e,c)) 到 out; off6 = [gate.u4|gate.s|up.u4|up.s|down.u4|down.s] 绝对文件偏移
void pack_expert_chip_w4(const uint8_t* raw, uint64_t emin, const uint64_t* off6, int e, int c, uint8_t* out) {
    const uint8_t* t[6];
    for (int i = 0; i < 6; i++) t[i] = raw + (off6[i] - emin);
    int w = w4_w(e, c), NI = w / 16, u = w / 64, col0 = w4_col0(e, c);
    uint64_t gub = 24 * RepackW4::spb_gu4(NI);
    for (int ni = 0; ni < NI; ni++) { // gate 块 / up 块: 行 [col0 + ni*16, +16)
        uint64_t r0 = (uint64_t)col0 + (uint64_t)ni * 16;
        RepackW4::pack_w4gu_16rows(D_, NI, ni, t[0] + r0 * (D_ / 2), D_ / 2, (const uint16_t*)t[1] + r0 * (D_ / 128), D_ / 128, out);
        RepackW4::pack_w4gu_16rows(D_, NI, ni, t[2] + r0 * (D_ / 2), D_ / 2, (const uint16_t*)t[3] + r0 * (D_ / 128), D_ / 128, out + gub);
    }
    uint8_t* dbase = out + 2 * gub;
    for (int core = 0; core < 8; core++)
        for (int b = 0; b < 3; b++)
            for (int ni = 0; ni < 16; ni++) {
                uint64_t r0 = (uint64_t)core * 768 + (uint64_t)b * 256 + (uint64_t)ni * 16;
                RepackW4::pack_w4down_16rows(ni, col0, u, t[4] + r0 * (FFE_ / 2), FFE_ / 2, (const uint16_t*)t[5] + r0 * (FFE_ / 64), FFE_ / 64, dbase + ((uint64_t)core * 3 + b) * u * RepackW4::SPB_DN4);
            }
}

// 全量权重加载: 全部层装配内存一次 mmap 虚拟分配 (不触碰, pack 完逐层 madvise 归还); 8 读 worker 动态领块 (每任务独立 fd + O_DIRECT, 目标地址随任务, 直接读到位) -> 有界完成队列 (满则读阻塞) -> 32 线程 pack 成 NCHIP 芯 kernel 布局 -> h2d (与下层 pack 重叠)
// fds[70] 层文件 fd; eoff [69][384][9] 专家张量绝对偏移 (mimo.cpp 解析)
void load_all(const int* fds, const uint64_t* eoff) {
    double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const int NSEG = G_bits == 4 ? 6 : 9; // eoff 每专家段数
    const uint64_t len9[9] = {3145728, 196608, 786432, 3145728, 196608, 786432, 3145728, 196608, 786432};
    const uint64_t len6[6] = {6291456, 196608, 6291456, 196608, 6291456, 393216};
    const uint64_t* lent = G_bits == 4 ? len6 : len9;
    uint64_t emin[N_MOE], emax[N_MOE], rmax = 0;
    for (int m = 0; m < N_MOE; m++) {
        const uint64_t* eo = eoff + (uint64_t)m * N_NPU_EXP * NSEG;
        emin[m] = ~0ull;
        emax[m] = 0;
        for (int i = 0; i < N_NPU_EXP * NSEG; i++) {
            emin[m] = std::min(emin[m], eo[i]);
            emax[m] = std::max(emax[m], eo[i] + lent[i % NSEG]);
        }
        emin[m] &= ~4095ull; // O_DIRECT 对齐
        emax[m] = (emax[m] + 4095) & ~4095ull;
        rmax = std::max(rmax, emax[m] - emin[m]);
    }
    uint8_t* base = (uint8_t*)mmap(nullptr, (uint64_t)N_MOE * rmax, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) { fprintf(stderr, "❌ 装配内存 mmap 失败\n"); _Exit(1); } // 306GB 纯虚拟地址 (层跨距 rmax), 不预触碰, 物理页由读入时产生
    const uint64_t RD_CHUNK_B = 64ull << 20; // 读任务粒度 (4K 整倍数, 满足 O_DIRECT 对齐)
    const int CPL = (int)((rmax + RD_CHUNK_B - 1) / RD_CHUNK_B); // 每层任务数上限 (span 不足的任务空转)
    const int BQ_CAP = 48; // 完成队列容量: 读最多领先 pack 消费 48+8 块 (~3.5GB 物理页在飞)
    std::deque<int> bq; // 完成通知队列 (元素 = 块所属层号)
    std::mutex bq_mu;
    std::condition_variable cv_push, cv_pop;
    std::atomic<int> rd_left[N_MOE]; // 每层未完成块数 (pack 主循环弹队列时递减), 归零即该层就绪
    for (int m = 0; m < N_MOE; m++) rd_left[m].store((int)((emax[m] - emin[m] + RD_CHUNK_B - 1) / RD_CHUNK_B)); // 真实块数 (空任务不计)
    std::atomic<uint64_t> rd_next{0}; // 全局任务号: worker 动态领取, 层 = t/CPL, 块 = t%CPL
    std::vector<std::thread> rws;
    for (int w = 0; w < 8; w++) rws.emplace_back([&] {
        while (true) {
            uint64_t t = rd_next.fetch_add(1);
            if (t >= (uint64_t)N_MOE * CPL) break;
            int m = (int)(t / CPL), c = (int)(t % CPL);
            uint64_t span = emax[m] - emin[m], off = (uint64_t)c * RD_CHUNK_B;
            if (off >= span) continue; // 该层 span 不足 CPL 块的空任务
            uint64_t len = std::min(RD_CHUNK_B, span - off);
            uint8_t* dst = base + (uint64_t)m * rmax + off; // 目标地址随任务确定, 直接读到位
            char path[64];
            snprintf(path, sizeof(path), "/proc/self/fd/%d", fds[m + 1]); // 同一 fd 不能随意改 O_DIRECT, 每任务独立重开
            int fd = open(path, O_RDONLY | O_DIRECT);
            if (fd < 0) fd = open(path, O_RDONLY); // 文件系统不支持 O_DIRECT 则回退
            if (fd < 0) { fprintf(stderr, "❌ 层 %d 专家区重开失败\n", m + 1); _Exit(1); }
            for (uint64_t got = 0; got < len;) {
                ssize_t r = pread(fd, dst + got, len - got, emin[m] + off + got);
                if (r == 0) break; // v3 布局: 整个文件就是专家区, emax 的 4096 对齐尾巴可越过 EOF, 该段不会被 pack 使用
                if (r < 0) { fprintf(stderr, "❌ pread 层 %d 专家区\n", m + 1); _Exit(1); }
                got += r;
            }
            close(fd);
            std::unique_lock<std::mutex> lk(bq_mu);
            cv_push.wait(lk, [&] { return (int)bq.size() < BQ_CAP; }); // 唯一的读侧阻塞点: 队列满
            bq.push_back(m);
            cv_pop.notify_one();
        }
    });
    std::vector<std::thread> h2d;
    for (int m = 0; m < N_MOE; m++) {
        while (rd_left[m].load(std::memory_order_relaxed) > 0) { // 弹完成队列直到本层就绪 (附带推进后面层的计数)
            int im;
            {
                std::unique_lock<std::mutex> lk(bq_mu);
                cv_pop.wait(lk, [&] { return !bq.empty(); });
                im = bq.front();
                bq.pop_front();
                cv_push.notify_one();
            }
            rd_left[im].fetch_sub(1, std::memory_order_relaxed);
        }
        for (auto& t2 : h2d) t2.join(); // 等 m-1 层 h2d 完 (m+1 层 pack 复用其 pinned 奇偶)
        h2d.clear();
        const uint8_t* src = base + (uint64_t)m * rmax;
        const uint64_t* eo = eoff + (uint64_t)m * N_NPU_EXP * NSEG;
        const uint64_t layb = G_bits == 4 ? W4_LAYER_B : LAYER_BYTES;
        const int CHUNK = N_NPU_EXP / 4; // 96 专家/块: pack 完一块立即起该块 h2d, 与下一块 pack 重叠
        for (int k0 = 0; k0 < N_NPU_EXP; k0 += CHUNK) {
            std::atomic<int> next{k0};
            std::vector<std::thread> pk;
            for (int t = 0; t < 32; t++) pk.emplace_back([&] {
                while (true) {
                    int e = next.fetch_add(1);
                    if (e >= k0 + CHUNK) break;
                    for (int c = 0; c < G_nchip; c++) {
                        if (G_bits == 4) pack_expert_chip_w4(src, emin[m], eo + (uint64_t)e * 6, e, c, G_chips[c].wpin[m & 1] + G_e4off[c][e]);
                        else pack_expert_chip(src, emin[m], eo + (uint64_t)e * 9, c, G_chips[c].wpin[m & 1] + (uint64_t)e * EXP_BYTES);
                    }
                }
            });
            for (auto& t2 : pk) t2.join();
            for (int c = 0; c < G_nchip; c++) h2d.emplace_back([c, m, k0, CHUNK, layb] {
                Chip& ch = G_chips[c];
                uint64_t off = G_bits == 4 ? G_e4off[c][k0] : (uint64_t)k0 * EXP_BYTES;
                uint64_t end = G_bits == 4 ? (k0 + CHUNK >= N_NPU_EXP ? W4_LAYER_B : G_e4off[c][k0 + CHUNK]) : (uint64_t)(k0 + CHUNK) * EXP_BYTES;
                uint64_t len = end - off;
                ck(aclrtSetCurrentContext(ch.ctx), "load ctx");
                uint64_t lo = (uint64_t)m * layb + off, hb = ch.holeb; // 逻辑偏移 -> 物理 (跨洞拆两段)
                const uint8_t* src2 = ch.wpin[m & 1] + off;
                while (len) {
                    uint64_t seg = lo < hb && lo + len > hb ? hb - lo : len;
                    ck(aclrtMemcpy((char*)ch.d_w + lo + (lo >= hb ? ch.holesz : 0), seg, src2, seg, ACL_MEMCPY_HOST_TO_DEVICE), "h2d layer");
                    lo += seg;
                    src2 += seg;
                    len -= seg;
                }
            });
        }
        madvise(base + (uint64_t)m * rmax, rmax, MADV_DONTNEED); // 本层已 pack 进 pinned, 立即归还物理页
        if (m % 10 == 0) fprintf(stderr, "\rℹ️ NPU 层 %d/%d", m + 1, N_MOE);
    }
    for (auto& t2 : h2d) t2.join();
    for (auto& t2 : rws) t2.join();
    munmap(base, (uint64_t)N_MOE * rmax);
    std::vector<std::thread> fts;
    for (int c = 0; c < G_nchip; c++) fts.emplace_back([c] {
        ck(aclrtSetCurrentContext(G_chips[c].ctx), "free ctx");
        aclrtFreeHost(G_chips[c].wpin[0]);
        aclrtFreeHost(G_chips[c].wpin[1]);
        G_chips[c].wpin[0] = G_chips[c].wpin[1] = nullptr;
    });
    for (auto& t2 : fts) t2.join();
    double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    fprintf(stderr, "\rℹ️ NPU 权重加载+repack 完成 (%d 芯 x %.1fGB, %.1fs)\n", G_nchip, (G_bits == 4 ? W4_LAYER_B : LAYER_BYTES) * (double)N_MOE / 1e9, t1 - t0);
}

int G_chip_dev[MAXCHIP]; // 槽位 c -> ACL 逻辑设备号 (pick_cards 按整卡填充)

// 以整卡为单位选 G_nchip/2 张卡 (bits=2: 4 张, bits=4: 6 张; 每卡 2 芯, 不允许拆卡)。MIMO_NPU_CARDS=逗号分隔卡号 (npu-smi info -m 的 NPU ID) 显式指定,
// 数量必须正好 G_nchip/2、卡号必须存在且不重复; 不传则默认从卡号 58000 起升序选, 到头回绕到更小的卡号继续升序。
// 卡号/逻辑号通过驱动 dcmi 枚举 (libdcmi.so 无头文件, 按官方 DCMI API 原型 dlsym, 行为已在本机对照 npu-smi info -m 验证)
void pick_cards() {
    void* h = dlopen("libdcmi.so", RTLD_NOW);
    if (!h) h = dlopen("/usr/local/Ascend/driver/lib64/driver/libdcmi.so", RTLD_NOW); // 驱动默认安装路径
    if (!h) { fprintf(stderr, "❌ 打不开 libdcmi.so (需要 NPU 驱动): %s\n", dlerror()); _Exit(1); }
    int (*d_init)(void) = (int (*)(void))dlsym(h, "dcmi_init");
    int (*d_cards)(int*, int*, int) = (int (*)(int*, int*, int))dlsym(h, "dcmi_get_card_list");
    int (*d_ndev)(int, int*) = (int (*)(int, int*))dlsym(h, "dcmi_get_device_num_in_card");
    int (*d_lid)(int*, int, int) = (int (*)(int*, int, int))dlsym(h, "dcmi_get_device_logic_id");
    if (!d_init || !d_cards || !d_ndev || !d_lid) { fprintf(stderr, "❌ libdcmi.so 缺少所需符号\n"); _Exit(1); }
    int r = d_init();
    if (r != 0) { fprintf(stderr, "❌ dcmi_init 失败: %d\n", r); _Exit(1); }
    int n = 0, ids[64];
    r = d_cards(&n, ids, 64);
    if (r != 0 || n <= 0) { fprintf(stderr, "❌ dcmi 枚举 NPU 卡失败 (ret=%d, n=%d)\n", r, n); _Exit(1); }
    std::vector<int> sel;
    const char* env = getenv("MIMO_NPU_CARDS");
    if (env) {
        char buf[512];
        snprintf(buf, sizeof(buf), "%s", env);
        for (char* t = strtok(buf, ","); t; t = strtok(nullptr, ",")) sel.push_back(atoi(t));
        if ((int)sel.size() != G_nchip / 2) { fprintf(stderr, "❌ MIMO_NPU_CARDS 需要正好 %d 个卡号 (每卡 2 芯 x %d 芯), 实际给了 %d 个\n", G_nchip / 2, G_nchip, (int)sel.size()); _Exit(1); }
        for (int i = 0; i < G_nchip / 2; i++) {
            if (std::find(ids, ids + n, sel[i]) == ids + n) { fprintf(stderr, "❌ 卡号 %d 不存在 (机器上有:", sel[i]); for (int j = 0; j < n; j++) fprintf(stderr, " %d", ids[j]); fprintf(stderr, ")\n"); _Exit(1); }
            for (int j = 0; j < i; j++) if (sel[j] == sel[i]) { fprintf(stderr, "❌ 卡号 %d 重复\n", sel[i]); _Exit(1); }
        }
    } else {
        if (n < G_nchip / 2) { fprintf(stderr, "❌ 机器上只有 %d 张卡, 需要 %d 张\n", n, G_nchip / 2); _Exit(1); }
        std::vector<int> all(ids, ids + n);
        auto grp = [](int x) { return x >= 58000 ? 0 : 1; }; // 组0 = >=58000 升序优先, 组1 = 回绕到更小的卡号
        std::sort(all.begin(), all.end(), [&](int a, int b) { return grp(a) != grp(b) ? grp(a) < grp(b) : a < b; });
        sel.assign(all.begin(), all.begin() + G_nchip / 2);
    }
    for (int i = 0; i < G_nchip / 2; i++) {
        int nd = 0;
        r = d_ndev(sel[i], &nd);
        if (r != 0 || nd != 2) { fprintf(stderr, "❌ 卡 %d 芯片数 %d != 2 (ret=%d), 必须整卡使用\n", sel[i], nd, r); _Exit(1); }
        for (int d = 0; d < 2; d++) {
            r = d_lid(&G_chip_dev[i * 2 + d], sel[i], d);
            if (r != 0) { fprintf(stderr, "❌ 卡 %d 取芯 %d 逻辑号失败: %d\n", sel[i], d, r); _Exit(1); }
        }
    }
    fprintf(stderr, "ℹ️ NPU 选卡%s:", env ? " (MIMO_NPU_CARDS)" : " (默认: 从 58000 起升序回绕)");
    for (int i = 0; i < G_nchip / 2; i++) fprintf(stderr, " %d(芯%d,%d)", sel[i], G_chip_dev[i * 2], G_chip_dev[i * 2 + 1]);
    fprintf(stderr, "\n");
}

void init(const int* fds, const uint64_t* eoff, int bits) {
    G_bits = bits;
    G_nchip = bits == 4 ? 12 : NCHIP;
    if (bits == 4) // 层内变长槽偏移表 (与层无关)
        for (int c = 0; c < 12; c++) {
            uint64_t cum = 0;
            for (int e = 0; e < N_NPU_EXP; e++) { G_e4off[c][e] = cum; cum += RepackW4::exp_bytes4(w4_w(e, c)); }
            if (cum != W4_LAYER_B) { fprintf(stderr, "❌ W4 槽偏移表不自洽: 芯 %d 层字节 %llu != %llu\n", c, (unsigned long long)cum, (unsigned long long)W4_LAYER_B); _Exit(1); }
        }
    const uint64_t layb = bits == 4 ? W4_LAYER_B : LAYER_BYTES; // 每芯每层 blob 字节
    const uint64_t holemax = bits == 4 ? RepackW4::exp_bytes4(192) : EXP_BYTES; // 洞预留 (最大专家槽)
    const uint64_t blobb = layb * N_MOE + holemax;
    pick_cards();
    ck(aclInit(nullptr), "aclInit");
    std::vector<std::thread> ths;
    for (int c = 0; c < G_nchip; c++) ths.emplace_back([c, layb, blobb] {
        Chip& ch = G_chips[c];
        ck(aclrtSetDevice(G_chip_dev[c]), "SetDevice");
        ck(aclrtCreateContext(&ch.ctx, G_chip_dev[c]), "CreateContext");
        ck(aclrtCreateStreamWithConfig(&ch.st, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC), "CreateStream");
        ck(aclrtMalloc(&ch.d_w, blobb, ACL_MEM_MALLOC_HUGE_FIRST), "Malloc blob"); // 多一个专家槽 = BAR 标志页的洞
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
        for (int b = 0; b < 2; b++) {
            al(&ch.d_pfx[b], (uint64_t)PF_T * D_ * 2);
            al(&ch.d_pfmeta[b], PF_META4_B);
            al(&ch.d_pfy16[b], (uint64_t)PF_T * D_ * 2);
        }
        al(&ch.d_pfscr, 8 * PF_SCR);
        al(&ch.d_pfhp, 32ull << 20);
        al(&ch.d_pfout, (uint64_t)PF_T * D_ * 4);
        ck(aclrtMallocHost((void**)&ch.pin, UP_TOTAL), "MallocHost pin");
        ck(aclrtMallocHost((void**)&ch.y_pin, D_ * 4), "MallocHost y");
        ck(aclrtMallocHost((void**)&ch.pf_pin, PF_META4_B), "MallocHost pfmeta");
        ck(aclrtMallocHost((void**)&ch.pfy_pin, (uint64_t)PF_T * D_ * 2), "MallocHost pfy");
        ck(aclrtMallocHost((void**)&ch.f_pin, 512), "MallocHost flag");
        ck(aclrtMallocHost((void**)&ch.wpin[0], layb), "MallocHost w0");
        ck(aclrtMallocHost((void**)&ch.wpin[1], layb), "MallocHost w1");
    });
    for (auto& t : ths) t.join();
    ck(aclrtSetCurrentContext(G_chips[0].ctx), "pfx ctx");
    for (int b = 0; b < 2; b++) ck(aclrtMallocHost((void**)&G_pfx_pin[b], (uint64_t)PF_T * D_ * 2), "MallocHost pfx"); // 共享 ACL pinned (跨芯全速)
    for (int c = 0; c < G_nchip; c++) { // 洞默认在 blob 末尾预留区 (= 无数据后移)
        G_chips[c].holeb = layb * N_MOE;
        G_chips[c].holesz = holemax;
        G_chips[c].hole = N_MOE * N_NPU_EXP;
    }
    if (getenv("MIMO_NPU_NOBAR")) fprintf(stderr, "ℹ️ MIMO_NPU_NOBAR 已设置, doorbell 全走 memcpy\n");
    if (!getenv("MIMO_NPU_NOBAR") && Bar::open_map()) { // doorbell 标志页探测
        int32_t seeds[MAXCHIP];
        for (int c = 0; c < G_nchip; c++) {
            Chip& ch = G_chips[c];
            seeds[c] = (int32_t)(std::chrono::steady_clock::now().time_since_epoch().count() ^ (getpid() << 8) ^ (c << 28));
            chip_bind(c);
            ck(ACLRT_LAUNCH_KERNEL(k_tagfill)(8, ch.st, ch.d_w, (int32_t)(blobb / 4096), seeds[c]), "tagfill");
        }
        for (int c = 0; c < G_nchip; c++) { chip_bind(c); ck(aclrtSynchronizeStream(G_chips[c].st), "tagfill sync"); }
        uint64_t offs[MAXCHIP];
        volatile int32_t* bars[MAXCHIP];
        aclrtContext ctxs[MAXCHIP];
        void* blobs[MAXCHIP];
        for (int c = 0; c < G_nchip; c++) { ctxs[c] = G_chips[c].ctx; blobs[c] = G_chips[c].d_w; }
        Bar::probe_blob(G_nchip, ctxs, blobs, blobb, seeds, offs, bars);
        for (int c = 0; c < G_nchip; c++) {
            if (!bars[c]) continue;
            Chip& ch = G_chips[c];
            if (bits == 4) { // 命中页所在 (层, 专家) 变长槽空出, 其后数据整体后移该槽大小 (全部由 host 地址函数修正)
                uint64_t m = offs[c] / W4_LAYER_B;
                if (m >= (uint64_t)N_MOE) { ch.holeb = W4_LAYER_B * N_MOE; ch.holesz = holemax; } // 命中尾部预留区, 数据不动
                else {
                    uint64_t rem = offs[c] - m * W4_LAYER_B;
                    int he = N_NPU_EXP - 1;
                    while (he > 0 && G_e4off[c][he] > rem) he--;
                    ch.holeb = m * W4_LAYER_B + G_e4off[c][he];
                    ch.holesz = RepackW4::exp_bytes4(w4_w(he, c));
                }
            } else {
                ch.hole = (int32_t)(offs[c] / EXP_BYTES);
                ch.holeb = (uint64_t)ch.hole * EXP_BYTES;
                ch.holesz = EXP_BYTES;
            }
            ch.d_flag = (char*)ch.d_w + offs[c];
            ch.barf = bars[c];
            ck(aclrtMemset(ch.d_flag, 4096, 0, 4096), "flag 清零");
        }
    } else {
        fprintf(stderr, "⚠️ BAR 标志页探测: 0/%d 芯命中 (无 BAR 窗口), 全部 doorbell 走 memcpy\n", G_nchip);
    }
    if (bits == 4) // pf meta 扩展段 (洞已定, 写入两份 d_pfmeta 尾部, 之后不再变)
        for (int c = 0; c < G_nchip; c++) {
            Chip& ch = G_chips[c];
            std::vector<uint8_t> ext(PF_W4EXT_B);
            int64_t* wo = (int64_t*)ext.data();
            int32_t* we = (int32_t*)(ext.data() + N_NPU_EXP * 8);
            for (int e = 0; e < N_NPU_EXP; e++) { wo[e] = (int64_t)G_e4off[c][e]; we[e] = w4_w(e, c); }
            ((int64_t*)(ext.data() + N_NPU_EXP * 12))[0] = (int64_t)ch.holeb;
            ((int64_t*)(ext.data() + N_NPU_EXP * 12))[1] = (int64_t)ch.holesz;
            chip_bind(c);
            for (int b = 0; b < 2; b++) ck(aclrtMemcpy((char*)ch.d_pfmeta[b] + PF_META_B, PF_W4EXT_B, ext.data(), PF_W4EXT_B, ACL_MEMCPY_HOST_TO_DEVICE), "pf w4 ext");
        }
    load_all(fds, eoff);
    G_npu_on = true;
}


// 入队一层的 kernel 链 (x 已由 CPU 预量化); 层首由 gu kernel 挂门铃
void enqueue_layer(int c, int gate_seq, int done_seq) {
    Chip& ch = G_chips[c];
    char* scr = (char*)ch.d_scr;
    if (G_bits == 4) {
        ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4gu2)(8, ch.st, ch.d_w, scr + UP_TGU, scr + UP_WD, scr + UP_XREP, scr + UP_XAUX, ch.d_yall, scr + UP_WV, ch.d_hall, ch.d_hrep, ch.d_haux, D_, ch.d_flag, gate_seq, 0), "w4gu2");
        ck(ACLRT_LAUNCH_KERNEL(k_gemm_w4sp)(8, ch.st, ch.d_w, scr + UP_TDN, scr + UP_WD, ch.d_hrep, ch.d_haux, ch.d_y, D_, ch.d_flag, 0, done_seq), "w4sp");
        return;
    }
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2gu2)(8, ch.st, ch.d_w, scr + UP_TGU, scr + UP_XREP, scr + UP_XAUX, ch.d_yall, scr + UP_WV, ch.d_hall, ch.d_hrep, ch.d_haux, 2 * ROWS_, D_, ch.d_flag, gate_seq, 0), "w2gu2");
    ck(ACLRT_LAUNCH_KERNEL(k_gemm_w2sp)(8, ch.st, ch.d_w, scr + UP_TDN, ch.d_hrep, ch.d_haux, ch.d_y, D_, FFE_, ch.d_flag, 0, done_seq), "w2sp");
}

// host 侧: 填上传 staging 并 h2d + 敲铃. eids[i] = 专家 id (0..383), wv = 路由权重, repaux = CPU 预量化的 [xrep|xaux]
void upload_ring(int c, int m, const int* eids, const float* wv, const uint8_t* repaux, int gate_seq) {
    Chip& ch = G_chips[c];
    memcpy(ch.pin + UP_XREP, repaux, REPAUX_B);
    int64_t* tg = (int64_t*)(ch.pin + UP_TGU);
    int64_t* td = (int64_t*)(ch.pin + UP_TDN);
    if (G_bits == 4) {
        int32_t* wd = (int32_t*)(ch.pin + UP_WD);
        for (int i = 0; i < TOPK_N; i++) {
            int w = w4_w(eids[i], c);
            uint64_t base = (uint64_t)m * W4_LAYER_B + G_e4off[c][eids[i]];
            base += base >= ch.holeb ? ch.holesz : 0; // 洞修正
            tg[i] = (int64_t)base;
            td[i] = (int64_t)(base + RepackW4::gu_bytes4(w));
            wd[i] = w;
        }
    } else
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
    if (G_bits == 4) {
        char* wtab = meta + PF_META_B; // [wgu i64 384][wexp i32 384][holeb][holesz] (init 写好)
        ck(ACLRT_LAUNCH_KERNEL(k_pf_gu4)(8, ch.st, ch.d_w, meta, hoff, tix, wrt, ch.d_pfx[par], ch.d_pfscr, ch.d_pfhp, wtab, m, T, ch.d_flag, 0, 0), "pf_gu4");
        ck(ACLRT_LAUNCH_KERNEL(k_pf_down4)(8, ch.st, ch.d_w, meta, hoff, tix, ch.d_pfhp, ch.d_pfout, ch.d_pfy16[par], wtab, m, T, ch.d_flag, 0, done_seq), "pf_down4");
        return;
    }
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
        int32_t base = ch.seq, s = 0;
        for (int L = 1; L <= cnt; L++) { s++; enqueue_layer(c, base + s, base + s); } // 整 token 预下发
        ch.seq = base + s;
        int ridx = 0;
        s = 0;
        for (int L = 1; L <= cnt; L++) {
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

// ---- prefill chunk worker (每芯一个常驻线程): 新批优先上传+排队 (与在飞 kernel 重叠), 空闲时轮询收最老批的 y (结构自 glm pf_worker) ----
struct PfPub { int layer, T; const uint8_t* x; const uint8_t* meta; };
PfPub G_pfl_slot[2]; // 按 gen 奇偶的发布参数槽 (host 最多领先在飞批 1 个)
std::atomic<uint64_t> G_pfl_gen{0}; // 已发布批数 (单调)
std::atomic<uint64_t> G_pfl_done{0}; // 已完成 (批 x 芯) 累计数 (单调)
std::atomic<uint64_t> G_pfx_done{0}; // 共享 pinned x 已就绪的最新 gen (芯 0 填, 其余芯等标志后 h2d)
double G_pf_t[MAXCHIP][4] = {}; // 每芯相位累计秒: 0 等共享x+上传 1 入队 2 空poll (在飞等待) 3 y d2h; 批数 = G_pf_tn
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
void pf_join_upto(uint64_t k) { while (G_pfl_done.load(std::memory_order_acquire) < (uint64_t)G_nchip * k) {} } // 等前 k 批全部完成 (含 y 回读)

void start_workers() { for (int c = 0; c < G_nchip; c++) { G_workers.emplace_back(worker_main, c); G_workers.back().detach(); G_workers.emplace_back(pf_worker, c); G_workers.back().detach(); } }
int G_pub_cnt = 0; // main 线程本 token 已发布回合数 (worker 侧按 ridx 对齐)
void start_token(int moe_cnt) {
    if (!G_run.load(std::memory_order_relaxed)) workers_run(true);
    G_moe_cnt.store(moe_cnt, std::memory_order_relaxed);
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
void wait_round(int r) { while (G_collect.load(std::memory_order_acquire) < G_nchip * (r + 1)) {} }

} // namespace Npu
} // namespace

#endif
