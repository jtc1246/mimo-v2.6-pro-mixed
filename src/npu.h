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

namespace {
namespace Npu {

const int NCHIP = 8, N_MOE = 69, TOPK_N = 8, N_NPU_EXP = 384;
const int D_ = 6144, FFE_ = 2048, ROWS_ = FFE_ / NCHIP; // 每芯 gu 行 / down 列 = 256
const uint64_t SPB_GU = 43008, GU_BLK = 12 * SPB_GU, GU_BYTES = 2 * GU_BLK; // 1032192
const uint64_t SPB_DN = 21504, DN_BYTES = 8 * 3 * SPB_DN; // 516096
const uint64_t EXP_BYTES = GU_BYTES + DN_BYTES; // 1548288 = 严格 2.625 bpw (Σu 片上用全 1 mmad 现算, 不存 W2 平面)
const uint64_t LAYER_BYTES = (uint64_t)N_NPU_EXP * EXP_BYTES;
// 上传 scratch 布局: CPU 预量化 [xu 紧凑 [KS][128B]][全 1 区 768B 补到 1024][xaux 5 平面] + 专家表 + 路由权
// (m=2 fractal 布局由 kernel 片上 strided DataCopy 散射生成, 上传保持紧凑)
const int KS_ = D_ / 128, XREP_B = D_ + 1024, XAUX_B = KS_ * 8 * 5 * 4, REPAUX_B = XREP_B + XAUX_B; // 7168 + 7680
const int UP_XREP = 0, UP_XAUX = XREP_B, UP_TGU = REPAUX_B, UP_TDN = UP_TGU + 64, UP_WV = UP_TDN + 64, UP_TOTAL = UP_WV + 32;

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
    uint8_t* wpin[2] = {}; // 加载期 repack 输出 staging (pinned, 奇偶双缓冲, 载完释放)
    uint8_t* pin = nullptr; // UP_TOTAL 上传 staging (pinned)
    float* y_pin = nullptr; // [D_] partial 回收 (pinned)
    int32_t* f_pin = nullptr; // doorbell 轮询读缓冲 (pinned, 512B)
    volatile int32_t* barf = nullptr; // d_flag 的 BAR MMIO 直访指针 (探测命中时非空)
    int32_t hole = N_MOE * N_NPU_EXP; // 权重 blob 的洞槽 (全局专家序号), 默认在末尾 = 恒等
    int32_t seq = 0; // 门铃/完成序号 (单调)
};
Chip G_chips[NCHIP];
bool G_npu_on = false;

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

void init(const int* fds, const uint64_t* eoff) {
    ck(aclInit(nullptr), "aclInit");
    std::vector<std::thread> ths;
    for (int c = 0; c < NCHIP; c++) ths.emplace_back([c] {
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
        ck(aclrtMallocHost((void**)&ch.pin, UP_TOTAL), "MallocHost pin");
        ck(aclrtMallocHost((void**)&ch.y_pin, D_ * 4), "MallocHost y");
        ck(aclrtMallocHost((void**)&ch.f_pin, 512), "MallocHost flag");
        ck(aclrtMallocHost((void**)&ch.wpin[0], LAYER_BYTES), "MallocHost w0");
        ck(aclrtMallocHost((void**)&ch.wpin[1], LAYER_BYTES), "MallocHost w1");
    });
    for (auto& t : ths) t.join();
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
    G_npu_on = true;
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
        int32_t base = ch.seq;
        for (int m = 0; m < cnt; m++) enqueue_layer(c, base + m + 1, base + m + 1); // 整 token 预下发
        ch.seq = base + cnt;
        for (int m = 0; m < cnt; m++) {
            while (G_pub.load(std::memory_order_acquire) < m) {} // 等 main 发布本层数据 (热自旋)
            upload_ring(c, m, G_slots_sh, G_wv_sh, G_repaux_sh, base + m + 1);
            if (ch.barf) for (double tr = npu_now(); npu_now() - tr < 90e-6;) {} // 链 ~119µs: 前段纯时钟自旋, 不去挤邻芯传输
            while (!poll_done(c, base + m + 1)) {}
            ck(aclrtMemcpy(ch.y_pin, D_ * 4, ch.d_y, D_ * 4, ACL_MEMCPY_DEVICE_TO_HOST), "worker d2h");
            G_collect.fetch_add(1, std::memory_order_release);
        }
    }
}

void start_workers() { for (int c = 0; c < NCHIP; c++) { G_workers.emplace_back(worker_main, c); G_workers.back().detach(); } }
void start_token(int moe_cnt) {
    if (!G_run.load(std::memory_order_relaxed)) workers_run(true);
    G_moe_cnt.store(moe_cnt, std::memory_order_relaxed);
    G_pub.store(-1, std::memory_order_relaxed);
    G_collect.store(0, std::memory_order_relaxed);
    G_tok_gen.fetch_add(1, std::memory_order_release);
}
void publish(int m, const int* eids, const float* wv, const uint8_t* repaux) {
    memcpy(G_slots_sh, eids, sizeof(G_slots_sh));
    memcpy(G_wv_sh, wv, sizeof(G_wv_sh));
    G_repaux_sh = repaux;
    G_pub.store(m, std::memory_order_release);
}
void wait_layer(int m) { while (G_collect.load(std::memory_order_acquire) < NCHIP * (m + 1)) {} }

} // namespace Npu
} // namespace

#endif
