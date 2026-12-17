// MiMo V2.6 Pro 混合推理引擎 (里程碑1: GPU 单设备 decode + 专家盘上流式, 正确性优先), extern "C" 给 python ctypes 调用
// 权重 = 自包含量化 checkpoint mimo_int2_aff_v1 (safetensors, 格式见 mimo_quant/quant_format.md), 全部格式转换在加载期, 磁盘只读
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "cu.h"
#include "npu.h"

using std::string;
using std::vector;

__asm__(".pushsection .rodata\n.balign 64\n.globl mimo_fatbin\n.hidden mimo_fatbin\nmimo_fatbin:\n.incbin \"" FATBIN_PATH "\"\n.byte 0\n.popsection\n");
extern "C" const unsigned char mimo_fatbin[];

namespace {

const int D = 6144, VOCAB = 152576, N_LAYER = 70, N_MOE = 69; // 层 0 dense, 层 1..69 MoE
const int N_HEAD = 128, KV_H = 8, HD = 192, VHD = 128;
const int QKV_N = 27136, O_K = 16384; // qkv 融合行数 (q 24576 | k 1536 | v 1024), o_proj k = 128*128
const int FF_DENSE = 16384, FF_EXP = 2048, N_EXP = 384, TOPK = 8;
const int WIN = 128; // SWA 窗口 (含当前 token)
const int SWA_RS = 8192; // SWA 层 KV 环形槽数 (2 的幂; >= prefill chunk + 窗口, 否则 chunk 内晚 token 覆写早 token 窗口)
const float EPS_LN = 1e-5f, VSCALE = 0.612f, ROUTE_SCALE = 1.0f;
const float SCALE = 0.07216878364870322f; // 192^-0.5
const float THETA_FULL = 1e7f, THETA_SWA = 1e4f;
const bool IS_SWA[N_LAYER] = {0,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,1,1,0}; // config hybrid_layer_pattern (1=SWA)
inline uint64_t q4k_rb(int k) { return (uint64_t)k / 256 * 144; }
const uint64_t RB_D = q4k_rb(D), RB_O = q4k_rb(O_K); // 3456 / 9216
const uint64_t QKV_B = (uint64_t)QKV_N * RB_D, O_B = (uint64_t)D * RB_O;
// 专家槽布局 (与 checkpoint 张量字节一致, 顺序 [gate|up|down] x [u2|s|b])
const uint64_t SEG_U2 = 3145728, SEG_S = 196608, SEG_B = 786432; // gate/up: 2048x1536 / 2048x48x2 / 2048x192x2; down 字节数相同
const uint64_t EOFF[9] = {0, SEG_U2, SEG_U2 + SEG_S, 4128768, 4128768 + SEG_U2, 4128768 + SEG_U2 + SEG_S, 8257536, 8257536 + SEG_U2, 8257536 + SEG_U2 + SEG_S};
const uint64_t SLOT_B = 12386304;

string G_dir;
int G_ctx = 1048576; // 全注意力层 KV 容量 (SWA 层恒为 SWA_RS 环形)
int G_pos = 0;
int G_fbase = 0;
int G_aqn = 0, G_ocn = 0; // 注意力分摊 NPU 份额: qkv 尾部行数 (MIMO_NPU_QKV) / o 尾部列数 (MIMO_NPU_O)
uint64_t G_qkvoff[70], G_ooff[70]; // qkv/o q4_K 张量文件偏移 (NPU 份额加载用)
float* G_axmir = nullptr; // 注意力前 xh 的 f32 镜像 (映射 pinned, add_norm#1 直写)
CUdeviceptr G_axmir_d = 0;
int32_t* G_af_h = nullptr; // add_norm#1 完成标志 (映射 pinned, k_flag 写)
CUdeviceptr G_af_d = 0;
int32_t* G_of_h = nullptr; // attn_mrg 完成标志
CUdeviceptr G_of_d = 0;
float* G_aqstage = nullptr; // NPU qkv 行结果拼装 (CUDA pinned, h2d 进 G_qkv 尾部)
uint8_t* G_ox_h = nullptr; // attn_out 尾段 d2h staging (CUDA pinned, worker 按芯取切片)
float* G_ored = nullptr; // NPU o partial 归约 (pinned 零拷贝, add_norm#2 折入)
CUdeviceptr G_ored_d = 0;
// ---- CPU 残差流 (份额开启时启用): norm 单源在 CPU, CUDA/NPU 对称收同一份 xh f16 ----
bool G_cpu_res = false;
alignas(64) float G_xres[6144]; // 唯一残差流 (f32)
alignas(64) float G_xh32[6144]; // 本次 norm 输出 f16 回展的 f32 (qx8 输入, 与 k_add_norm mirror 同口径)
uint8_t* G_xh_pin = nullptr; // xh f16 的 CUDA pinned (h2d 给 GPU)
float* G_aoutmir = nullptr; // GPU o partial 的 f32 镜像 (k_copyf 写)
CUdeviceptr G_aoutmir_d = 0;
float* G_fmir = nullptr; // L0 dense fout 的 f32 镜像
CUdeviceptr G_fmir_d = 0;
int32_t* G_og_h = nullptr; // 镜像就绪标志 ([0] o partial, [4] L0 fout)
CUdeviceptr G_og_d = 0;
vector<float> G_nw; // norm 权重 host 副本 [70][2][D]
vector<float> G_mnw; // model.norm host 副本 [D]
// ---- split-KV (MIMO_KV_T0/X/Y, 公式见 npu.h) ----
int64_t G_kvt0 = 0;
int G_kvx = 0, G_kvy = 0;
int G_kvnh = 0, G_kvm = 1; // 按维度拆: NPU 头数 (尾部) x 每头芯数 (V 列均分); 与 (T0,x,y) 互斥
CUdeviceptr P_kvstg = 0, P_qpk = 0; // 按维度拆 prefill: 行 staging [T][2592] / q 面板 [8头][ntile][24832]
uint8_t *H_kvstg = nullptr, *H_qpk = nullptr, *H_atttail = nullptr;
float *H_npo = nullptr, *H_npml = nullptr;
float* G_qmir = nullptr; // rope 后完整 q 的 f32 镜像 (映射 pinned, 全注意力层)
CUdeviceptr G_qmir_d = 0;
uint8_t* G_kvstage = nullptr; // NPU 归属当前行 staging (映射 pinned [10 全注意力层][2592])
CUdeviceptr G_kvstage_d = 0;
int32_t* G_kf_h = nullptr; // rope 完成标志
CUdeviceptr G_kf_d = 0;
int32_t* G_mf_h = nullptr; // GPU 扫描 partial (mrg) 完成标志
CUdeviceptr G_mf_d = 0;
float* G_gpart = nullptr; // GPU 扫描 partial (o [128][128] f32 + ml [128][2] @16384, 映射 pinned)
CUdeviceptr G_gpart_d = 0;
uint8_t* G_att_h = nullptr; // CPU 归并后的 attn f16 [16384] (CUDA pinned, h2d 回 G_att16)
const int KV_GL[10] = {0, 7, 15, 23, 31, 39, 47, 55, 62, 69}; // 全注意力层号
int G_glidx[70]; // 层号 -> 全注意力层序号 (-1 = SWA)
CUdeviceptr G_embed = 0, G_lmq8 = 0, G_mnorm = 0;
CUdeviceptr G_qkvw = 0, G_ow = 0, G_norms = 0, G_sink = 0, G_gate = 0, G_dense = 0;
CUdeviceptr G_kq = 0, G_ks = 0, G_vq = 0, G_vs = 0; // KV Q8_0 四平面: 行 = [8头*192 (q u8 / 块 scale fp16)] / [8头*128]
uint64_t G_kvoff[N_LAYER]; // 每层在平面里的行起点 (全注意力层 ctx 行, SWA 层 SWA_RS 行)
CUdeviceptr G_x = 0, G_xh = 0, G_qkv = 0, G_att16 = 0, G_aout = 0, G_fout = 0, G_h16 = 0, G_logits = 0, G_po = 0, G_pml = 0, G_expd = 0, G_dyn = 0;
int32_t* G_dyn_h = nullptr;
float* G_scores_h = nullptr; // gate 分数映射 pinned [384 f32][flag i32]
CUdeviceptr G_scores_d = 0;
uint8_t* G_exph = nullptr; // 专家 pinned staging (8 槽, 回退模式用)
float* G_red = nullptr; // NPU partial 归约结果 (pinned, 下一层 add_norm 零拷贝折入)
CUdeviceptr G_red_d = 0;
float* G_xmir = nullptr; // xh 的 f32 镜像 (映射 pinned, add_norm 直写, CPU qx8 的输入)
CUdeviceptr G_xmir_d = 0;
alignas(64) uint8_t G_repaux[Npu::REPAUX_B]; // CPU 预量化的 [xrep|xaux] (main 写, worker 读)
vector<float> G_bias; // e_score_correction_bias [69][384]
vector<int> G_lfd; // 70 个层文件 fd (专家流式读)
vector<uint64_t> G_eoff; // 专家绝对偏移 [69][384][9]
int s_route[N_MOE][TOPK]; // 最近一个 token 的路由 (dbg)
float s_rw[N_MOE][TOPK];
// prefill 批量 (chunk <= PF_T): 跨 chunk 错层流水 (glm v18 方案), 残差 P_x 与 NPU 在读的 host 缓冲按 chunk 双份, 其余为 front 内瞬态 (流内序安全)
CUdeviceptr P_toks = 0, P_xh = 0, P_qkv = 0, P_att = 0, P_aout = 0, P_xh2 = 0, P_g = 0, P_u = 0, P_h16 = 0, P_fout = 0, P_gate = 0, P_ynpu = 0;
CUdeviceptr P_x[2] = {};
float* P_gate_h = nullptr;
uint8_t* P_xh16_h[2] = {};
uint8_t* P_meta_h[2] = {};
float* P_ynpu_h = nullptr;
int s_sel8[Npu::PF_T][TOPK];
float s_w8[Npu::PF_T][TOPK];
bool G_pf_pipe = true; // MIMO_PF_PIPE=0 退回串行 (单 chunk 在飞)
bool G_attn_mma = true; // MIMO_ATTN_MMA=0 退回标量 prefill 注意力
int G_pf_abl = 0; // MIMO_PF_ABL 相位跳过掩码 (prefill 注意力 kernel 诊断用, 每次 mimo_prefill 重读; 32 = 整个不发射)
int G_dec_attn = 1; // MIMO_DEC_ATTN: 1=mma (默认, q/P 过 f16 = 业界精度标准, 用户批准) 0=原 f32 标量 (对照)
int G_prof_lv = 0; // MIMO_PROF=1 相位分解 (逐相位同步, 本身拖慢)
int G_attn_shadow = 0; // MIMO_ATTN_SHADOW=1: 注意力分摊影子对拍 (GPU 全量 + NPU 并行, 只比较不回填, 调试用)
double G_prof[8] = {}; // 相位累计秒: 0 attn+norm 1 route(含qx8/发布) 2 dense/回退专家 3 等npu 4 归约 5 lm_head
int G_prof_n = 0;
double G_pfprof[8] = {}; // prefill 相位累计秒 (与 decode 分开): 0 gpu前段 1 路由+meta 3 等npu 4 归约
int G_pfprof_n = 0; // 已累计的 (chunk, moe层) 数
CUfunction F_gemv_q4k, F_gemv_q8, F_gemv_glu, F_gemv_q4k_sk, F_repack_q8, F_quant_q8, F_gemv_f32w, F_add_norm, F_copyf, F_flag, F_add;
CUfunction F_embed, F_dq_q6k, F_rope, F_attn, F_attn_mrg, F_w2glu, F_w2down;
CUfunction F_gemm_q4k, F_embed_pf, F_addnorm_pf, F_norm_only_pf, F_rope_pf, F_attn_pf, F_attn_pf_mma, F_attn_dec_mma, F_f32w_pf, F_silu_mul, F_qpack_pf;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- safetensors 最小解析 (格式自产固定: 名字无转义, 嵌套只有 __metadata__ 一层) ----
struct St {
    int fd = -1;
    uint64_t base = 0;
    std::unordered_map<string, std::pair<uint64_t, uint64_t>> ents; // name -> (绝对偏移, 字节数)
};

St st_open(const string& path) {
    St st;
    st.fd = open(path.c_str(), O_RDONLY);
    if (st.fd < 0) { fprintf(stderr, "❌ 打不开 %s\n", path.c_str()); _Exit(1); }
    uint64_t hlen = 0;
    if (pread(st.fd, &hlen, 8, 0) != 8) { fprintf(stderr, "❌ 读头失败 %s\n", path.c_str()); _Exit(1); }
    string h(hlen, 0);
    for (uint64_t got = 0; got < hlen;) {
        ssize_t r = pread(st.fd, h.data() + got, hlen - got, 8 + got);
        if (r <= 0) { fprintf(stderr, "❌ 读头失败 %s\n", path.c_str()); _Exit(1); }
        got += r;
    }
    st.base = 8 + hlen;
    size_t p = 0;
    while (true) {
        size_t q0 = h.find('"', p);
        if (q0 == string::npos) break;
        size_t q1 = h.find('"', q0 + 1);
        string name = h.substr(q0 + 1, q1 - q0 - 1);
        size_t ob = h.find('{', q1);
        int depth = 1; // 找匹配 '}' (值里无字符串内花括号)
        size_t e = ob + 1;
        for (; depth; e++) depth += h[e] == '{' ? 1 : (h[e] == '}' ? -1 : 0);
        if (name != "__metadata__") {
            size_t dp = h.find("\"data_offsets\"", ob);
            if (dp == string::npos || dp >= e) { fprintf(stderr, "❌ %s 无 data_offsets: %s\n", path.c_str(), name.c_str()); _Exit(1); }
            uint64_t o0 = strtoull(h.c_str() + h.find('[', dp) + 1, nullptr, 10);
            uint64_t o1 = strtoull(h.c_str() + h.find(',', dp) + 1, nullptr, 10);
            st.ents[name] = {st.base + o0, o1 - o0};
        }
        p = e;
    }
    return st;
}

std::pair<uint64_t, uint64_t> st_ent(const St& st, const string& name, uint64_t expect) {
    auto it = st.ents.find(name);
    if (it == st.ents.end()) { fprintf(stderr, "❌ 缺张量 %s\n", name.c_str()); _Exit(1); }
    if (expect && it->second.second != expect) { fprintf(stderr, "❌ %s 字节 %lu != 期望 %lu\n", name.c_str(), it->second.second, expect); _Exit(1); }
    return it->second;
}

void read_all(int fd, uint64_t off, void* dst, uint64_t len) {
    for (uint64_t got = 0; got < len;) {
        ssize_t r = pread(fd, (char*)dst + got, len - got, off + got);
        if (r <= 0) { fprintf(stderr, "❌ pread off=%lu\n", off); _Exit(1); }
        got += r;
    }
}

// 多线程 pread -> pinned -> h2d 到 dst (dst 预分配); 大张量用
void load_dev(int fd, uint64_t off, uint64_t len, CUdeviceptr dst) {
    const uint64_t CHUNK = 32 << 20;
    std::atomic<uint64_t> next{0};
    vector<std::thread> ths;
    int nth = len > CHUNK * 2 ? 8 : 1;
    for (int t = 0; t < nth; t++) ths.emplace_back([&] {
        Cu::ck(cuCtxSetCurrent(Cu::G_ctx), "ctx");
        CUstream st;
        Cu::ck(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING), "stream");
        void* buf = nullptr;
        Cu::ck(cuMemAllocHost(&buf, CHUNK), "pinned");
        while (true) {
            uint64_t o = next.fetch_add(CHUNK);
            if (o >= len) break;
            uint64_t l = o + CHUNK <= len ? CHUNK : len - o;
            read_all(fd, off + o, buf, l);
            Cu::ck(cuMemcpyHtoDAsync(dst + o, buf, l, st), "h2d");
            Cu::ck(cuStreamSynchronize(st), "sync");
        }
        cuMemFreeHost(buf);
        cuStreamDestroy(st);
    });
    for (auto& t : ths) t.join();
}

vector<float> read_bf16_f32(int fd, uint64_t off, uint64_t n) { // bf16 张量 -> host f32
    vector<uint16_t> raw(n);
    read_all(fd, off, raw.data(), n * 2);
    vector<float> out(n);
    for (uint64_t i = 0; i < n; i++) { uint32_t u = (uint32_t)raw[i] << 16; memcpy(&out[i], &u, 4); }
    return out;
}

// ---- 专家流式读: 8 线程各读一个专家的 9 段进 pinned ----
void read_experts(int m, const int* eids) {
    int fd = G_lfd[m + 1];
    const uint64_t* eo = G_eoff.data() + ((uint64_t)m * N_EXP) * 9;
    vector<std::thread> ths;
    for (int i = 0; i < TOPK; i++) ths.emplace_back([&, i] {
        const uint64_t* o9 = eo + (uint64_t)eids[i] * 9;
        uint8_t* dst = G_exph + (uint64_t)i * SLOT_B;
        const uint64_t len[9] = {SEG_U2, SEG_S, SEG_B, SEG_U2, SEG_S, SEG_B, SEG_U2, SEG_S, SEG_B};
        for (int s = 0; s < 9; s++) read_all(fd, o9[s], dst + EOFF[s], len[s]);
    });
    for (auto& t : ths) t.join();
}

// 自旋等层 m 的 gate 分数 -> CPU sigmoid + bias top8 + norm_topk (官方 MiMoV2MoEGate 语义, n_group=1) -> NPU 发布 (返回回合号)
int route_layer(int m) {
    while (*(volatile int32_t*)(G_scores_h + N_EXP) < G_fbase + m) {}
    float s[N_EXP];
    int idx[N_EXP];
    for (int i = 0; i < N_EXP; i++) { s[i] = 1.0f / (1.0f + expf(-G_scores_h[i])); idx[i] = i; }
    const float* bias = G_bias.data() + (uint64_t)m * N_EXP;
    std::partial_sort(idx, idx + TOPK, idx + N_EXP, [&](int a2, int b2) { return s[a2] + bias[a2] > s[b2] + bias[b2]; });
    float wsum = 1e-20f;
    for (int i = 0; i < TOPK; i++) wsum += s[idx[i]];
    for (int i = 0; i < TOPK; i++) {
        s_route[m][i] = idx[i];
        s_rw[m][i] = s[idx[i]] / wsum * ROUTE_SCALE;
    }
    if (Npu::G_npu_on) {
        Npu::qx8_host(G_xmir, D, G_repaux);
        return Npu::publish(m, s_route[m], s_rw[m], G_repaux);
    }
    return -1;
}

int G_dbgq_layer = -1; // dbg: 捕获该层 decode 的 rope 后 q (精度实验用)
std::vector<float> G_dbgq;

// CPU 版 rmsnorm (与 k_add_norm 同语义): y16 = f16(x*rsqrt(mean x²+eps)*w), y32 = y16 回展 f32
void cpu_norm(const float* x, const float* w, uint8_t* y16, float* y32) {
    __m256 vs = _mm256_setzero_ps();
    for (int i = 0; i < D; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        vs = _mm256_add_ps(vs, _mm256_mul_ps(v, v));
    }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vs), _mm256_extractf128_ps(vs, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float inv = 1.0f / sqrtf(_mm_cvtss_f32(s4) / D + EPS_LN);
    __m256 vi = _mm256_set1_ps(inv);
    for (int i = 0; i < D; i += 8) {
        __m256 vy = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vi), _mm256_loadu_ps(w + i));
        __m128i ph = _mm256_cvtps_ph(vy, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i*)(y16 + (uint64_t)i * 2), ph);
        _mm256_storeu_ps(y32 + i, _mm256_cvtph_ps(ph));
    }
}

void upload_dyn(int token);
void ffn(int L);

// q f32 镜像 -> A8 面板 (探针转置打包) + qsc, 写进 G_kvq_pin (kv 回合上传体)
void kv_qpack(const float* qmir, uint8_t* pin) {
    for (int h = 0; h < KV_H; h++) {
        uint8_t* qb = pin + (uint64_t)h * 3104;
        uint16_t* qs = (uint16_t*)(qb + 3072);
        int8_t qi[16 * 192];
        for (int n = 0; n < 16; n++) {
            const float* r = qmir + ((uint64_t)h * 16 + n) * 192;
            float amax = 1e-30f;
            for (int j = 0; j < 192; j++) amax = std::max(amax, fabsf(r[j]));
            float d = amax / 127.0f;
            __m128i dh = _mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            float df = _mm_cvtss_f32(_mm_cvtph_ps(dh)); // 用 f16 回展值量化 (与存储口径一致)
            __m128i sh = _mm_cvtps_ph(_mm_set_ss(df * SCALE), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); // attention scale 折进 qsc (设备 S = i32*qsc*ksc)
            qs[n] = (uint16_t)_mm_extract_epi16(sh, 0);
            float id = df > 0 ? 1.0f / df : 0.0f;
            for (int j = 0; j < 192; j++) {
                int v = (int)lrintf(r[j] * id);
                qi[n * 192 + j] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
            }
        }
        for (int f = 0; f < 6; f++) // 探针转置打包: byte(f*512 + 32r + 2n + p) = q[n][f*32 + p*16 + r]
            for (int r = 0; r < 16; r++)
                for (int n = 0; n < 16; n++)
                    for (int p = 0; p < 2; p++) qb[f * 512 + 32 * r + 2 * n + p] = (uint8_t)qi[n * 192 + f * 32 + p * 16 + r];
    }
}

// 跨设备归并: GPU partial (G_gpart, 可空) + 8 芯 kvo_pin -> attn f16 (G_att_h)
void kv_merge(bool has_gpu) {
    for (int hk = 0; hk < KV_H; hk++) {
        float Mv[16], Lv[16], acc[128 * 16];
        for (int s = 0; s < 16; s++) {
            Mv[s] = has_gpu ? G_gpart[128 * VHD + (hk * 16 + s) * 2] : -3e38f;
            for (int c = 0; c < Npu::NCHIP; c++) Mv[s] = std::max(Mv[s], Npu::G_chips[c].kvo_pin[65536 / 4 + hk * 32 + s]);
        }
        memset(acc, 0, sizeof(acc));
        if (has_gpu) {
            for (int s = 0; s < 16; s++) {
                float f = expf(G_gpart[128 * VHD + (hk * 16 + s) * 2] - Mv[s]);
                Lv[s] = G_gpart[128 * VHD + (hk * 16 + s) * 2 + 1] * f;
                const float* gp = G_gpart + (uint64_t)(hk * 16 + s) * VHD;
                for (int v = 0; v < VHD; v++) acc[v * 16 + s] = gp[v] * f;
            }
        } else
            for (int s = 0; s < 16; s++) Lv[s] = 0.0f;
        for (int c = 0; c < Npu::NCHIP; c++) {
            const float* kp = Npu::G_chips[c].kvo_pin;
            const float* ml = kp + 65536 / 4 + hk * 32;
            __m256 f0, f1;
            float fs[16];
            for (int s = 0; s < 16; s++) {
                fs[s] = expf(ml[s] - Mv[s]);
                Lv[s] += ml[16 + s] * fs[s];
            }
            f0 = _mm256_loadu_ps(fs);
            f1 = _mm256_loadu_ps(fs + 8);
            const float* oc = kp + (uint64_t)hk * 2048;
            for (int v = 0; v < VHD; v++) { // [v][16] += o_c[v][16] * f
                _mm256_storeu_ps(acc + v * 16, _mm256_add_ps(_mm256_loadu_ps(acc + v * 16), _mm256_mul_ps(_mm256_loadu_ps(oc + v * 16), f0)));
                _mm256_storeu_ps(acc + v * 16 + 8, _mm256_add_ps(_mm256_loadu_ps(acc + v * 16 + 8), _mm256_mul_ps(_mm256_loadu_ps(oc + v * 16 + 8), f1)));
            }
        }
        for (int s = 0; s < 16; s++) {
            float il = Lv[s] > 0 ? 1.0f / Lv[s] : 0.0f;
            uint16_t* dst = (uint16_t*)G_att_h + ((uint64_t)hk * 16 + s) * VHD;
            for (int v = 0; v < VHD; v += 8) {
                __m256 vv = _mm256_mul_ps(_mm256_set_ps(acc[(v + 7) * 16 + s], acc[(v + 6) * 16 + s], acc[(v + 5) * 16 + s], acc[(v + 4) * 16 + s], acc[(v + 3) * 16 + s], acc[(v + 2) * 16 + s], acc[(v + 1) * 16 + s], acc[v * 16 + s]), _mm256_set1_ps(il));
                _mm_storeu_si128((__m128i*)(dst + v), _mm256_cvtps_ph(vv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
        }
    }
}

// CPU 残差流 decode (份额开启时): CPU 持 x_res, norm1 单源在 CPU (CUDA/NPU 对称收同一份 xh f16);
// norm2 留 GPU (直接消费者 route gemv 在 GPU, CPU 经镜像在 FFN 等待阴影里免费拿), 设备 x 由 add_norm#2 的 red 参数折上层 FFN;
// CPU 的 aout/fout 镜像消费全部推迟到 FFN collect 之后 (标志早已置位, 零等待)。resid/aout/fout 非空时兼作 dbg 回读
void step_cpu_res(int token, float* out_logits, float* resid, float* aoutd, float* foutd) {
    upload_dyn(token);
    Npu::start_token(N_MOE, G_pos);
    Cu::launch(F_embed, 1, 1, 256, G_embed, G_dyn, G_x, D);
    Cu::d2h(G_xres, G_x, D * 4);
    if (resid) memcpy(resid, G_xres, D * 4);
    bool anpu = G_aqn > 0, onpu = G_ocn > 0;
    int n_cuda = QKV_N - G_aqn, k_cuda = O_K - G_ocn;
    int aq_rc = anpu ? G_aqn / Npu::NCHIP : 0;
    int gl = 0; // 全注意力层序号
    for (int L = 0; L < N_LAYER; L++) {
        double ta = G_prof_lv ? now_s() : 0;
        bool swa = IS_SWA[L];
        int rsm = swa ? SWA_RS - 1 : 0x7FFFFFFF;
        CUdeviceptr kq_l = G_kq + G_kvoff[L] * KV_H * HD;
        CUdeviceptr ks_l = G_ks + G_kvoff[L] * (KV_H * HD / 32) * 2;
        CUdeviceptr vq_l = G_vq + G_kvoff[L] * KV_H * VHD;
        CUdeviceptr vs_l = G_vs + G_kvoff[L] * (KV_H * VHD / 32) * 2;
        CUdeviceptr norms_l = G_norms + (uint64_t)L * 2 * D * 4;
        if (L >= 1) Cu::launch(F_add, 24, 1, 256, G_x, L == 1 ? G_fout : G_red_d, D); // 上层 FFN 折进设备 x (供 add_norm#2)
        // ---- 注意力: norm1 (CPU 单源) -> 对称投递 -> 两份额并行 ----
        cpu_norm(G_xres, G_nw.data() + (uint64_t)L * 2 * D, G_xh_pin, G_xh32);
        int r = -1;
        if (anpu) {
            memcpy(Npu::G_ax_pin, G_xh_pin, (uint64_t)D * 2);
            r = Npu::publish_ax(Npu::G_ax_pin); // NPU 回合先发 (不等 GPU 任何东西)
        }
        Cu::h2d(G_xh, G_xh_pin, (uint64_t)D * 2);
        if (n_cuda) Cu::launch(F_gemv_q4k, (n_cuda + 1) / 2, 1, 64, G_qkvw + QKV_B * L, RB_D, D, n_cuda, G_xh, G_qkv);
        if (anpu) {
            Npu::wait_round(r);
            if (Npu::G_diag) {
                double mn = 1e30, mx = 0;
                for (int c = 0; c < Npu::NCHIP; c++) { mn = std::min(mn, Npu::G_aqc_t[c]); mx = std::max(mx, Npu::G_aqc_t[c]); }
                Npu::G_aqc_skew += mx - mn;
                Npu::G_aqc_last += mx - Npu::G_aqc_t[0];
                if (++Npu::G_aqc_n % (70 * 32) == 0) fprintf(stderr, "🔬 aq collect skew(均值 µs): max-min %.1f 最慢-芯0 %.1f\n", Npu::G_aqc_skew / Npu::G_aqc_n * 1e6, Npu::G_aqc_last / Npu::G_aqc_n * 1e6);
            }
            for (int c = 0; c < Npu::NCHIP; c++) memcpy(G_aqstage + (uint64_t)c * aq_rc, Npu::G_chips[c].aq_pin, (uint64_t)aq_rc * 4);
            Cu::h2d(G_qkv + (uint64_t)n_cuda * 4, G_aqstage, (uint64_t)G_aqn * 4);
        }
        if (G_prof_lv) G_prof[5] += now_s() - ta;
        bool kvl = G_kvy > 0 && !swa; // split-KV 全注意力层 (rope 需要 qmir/staging)
        bool kvround = kvl && G_pos >= G_kvt0;
        bool kvh = G_kvnh > 0 && !swa; // 按维度拆全注意力层
        int gh = 8 - G_kvnh; // GPU 保留头数
        Cu::launch(F_rope, 34, 1, 128, G_qkv, G_dyn, swa ? THETA_SWA : THETA_FULL, VSCALE, kq_l, ks_l, vq_l, vs_l, rsm,
                   (kvl || kvh) ? G_qmir_d : (CUdeviceptr)0, (kvl || kvh) ? G_kvstage_d + (uint64_t)gl * 2592 : (CUdeviceptr)0, kvh ? gh : 8);
        if (L == G_dbgq_layer) { Cu::sync(); G_dbgq.resize((uint64_t)N_HEAD * HD); Cu::d2h(G_dbgq.data(), G_qkv, (uint64_t)N_HEAD * HD * 4); }
        if (kvround) { // KV 分片两边并行扫描 + CPU 跨设备归并
            double tk = G_prof_lv ? now_s() : 0;
            bool gscan = G_dyn_h[3] > 0;
            Cu::launch(F_flag, 1, 1, 1, G_kf_d, G_fbase + L);
            if (gscan) {
                Cu::launch(G_dec_attn ? F_attn_dec_mma : F_attn, KV_H, 128, 128, kq_l, ks_l, vq_l, vs_l, G_qkv, G_dyn, SCALE, 0, rsm, G_po, G_pml);
                Cu::launch(F_attn_mrg, N_HEAD, 1, 128, G_po, G_pml, G_dyn, 0, (CUdeviceptr)0, G_att16, G_gpart_d);
                Cu::launch(F_flag, 1, 1, 1, G_mf_d, G_fbase + L);
            }
            while (*(volatile int32_t*)G_kf_h < G_fbase + L) {} // rope 完成 -> q 镜像/行 staging 就绪
            kv_qpack(G_qmir, Npu::G_kvq_pin);
            if (G_dyn_h[5] >= 0) memcpy(Npu::G_kvq_pin + 24832, G_kvstage + (uint64_t)gl * 2592, 2592);
            int rkv = Npu::publish_kv(Npu::G_kvq_pin);
            if (gscan) while (*(volatile int32_t*)G_mf_h < G_fbase + L) {}
            Npu::wait_round(rkv);
            kv_merge(gscan);
            Cu::h2d(G_att16, G_att_h, (uint64_t)O_K * 2);
            if (G_prof_lv) G_prof[7] += now_s() - tk;
        } else if (kvh) { // 按维度拆: GPU 自己 gh 个头照常全量扫, NPU 头回合并行, 输出按列拼接 (无跨设备归并)
            double tk = G_prof_lv ? now_s() : 0;
            Cu::launch(F_flag, 1, 1, 1, G_kf_d, G_fbase + L);
            if (gh) {
                Cu::launch(G_dec_attn ? F_attn_dec_mma : F_attn, (unsigned)gh, 128, 128, kq_l, ks_l, vq_l, vs_l, G_qkv, G_dyn, SCALE, 0, rsm, G_po, G_pml);
                Cu::launch(F_attn_mrg, (unsigned)(gh * 16), 1, 128, G_po, G_pml, G_dyn, 0, (CUdeviceptr)0, G_att16, (CUdeviceptr)0);
            }
            while (*(volatile int32_t*)G_kf_h < G_fbase + L) {} // rope 完成 -> q 镜像/行 staging 就绪
            kv_qpack(G_qmir, Npu::G_kvq_pin); // 8 头 A8 面板 (下面取尾部头)
            int vw = 128 / G_kvm;
            const uint8_t* row = G_kvstage + (uint64_t)gl * 2592;
            for (int c = 0; c < G_kvnh * G_kvm; c++) { // 每芯 payload: [3104 面板][192 K][4 scales][pad][vw V @224]
                int h = gh + c / G_kvm, j = c % G_kvm;
                uint8_t* p = Npu::G_chips[c].kvp_pin;
                memcpy(p, Npu::G_kvq_pin + (uint64_t)h * 3104, 3104);
                memcpy(p + 3104, row + h * 192, 192);
                memcpy(p + 3104 + 192, row + 1536 + h * 2, 2);
                memcpy(p + 3104 + 194, row + 1552 + h * 2, 2);
                memcpy(p + 3104 + 224, row + 1568 + h * 128 + j * vw, vw);
            }
            int rkv = Npu::publish_kvh();
            Npu::wait_round(rkv);
            for (int t = 0; t < G_kvnh; t++) // 归一化 (o/L) 并按列写进 att 尾部头区
                for (int j = 0; j < G_kvm; j++) {
                    const float* kv = Npu::G_chips[t * G_kvm + j].kvo_pin;
                    const float* Lp = kv + (size_t)vw * 16 + 16;
                    for (int nn = 0; nn < 16; nn++) {
                        float inv = 1.0f / Lp[nn];
                        uint16_t* dst = (uint16_t*)G_att_h + (size_t)((gh + t) * 16 + nn) * VHD + (size_t)j * vw;
                        for (int v = 0; v < vw; v++) dst[v] = _cvtss_sh(kv[(size_t)v * 16 + nn] * inv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    }
                }
            Cu::h2d(G_att16 + (uint64_t)gh * 16 * VHD * 2, (uint8_t*)G_att_h + (uint64_t)gh * 16 * VHD * 2, (uint64_t)G_kvnh * 16 * VHD * 2);
            if (G_prof_lv) G_prof[7] += now_s() - tk;
        } else {
            Cu::launch(G_dec_attn ? F_attn_dec_mma : F_attn, KV_H, 128, 128, kq_l, ks_l, vq_l, vs_l, G_qkv, G_dyn, SCALE, swa ? WIN : 0, rsm, G_po, G_pml);
            Cu::launch(F_attn_mrg, N_HEAD, 1, 128, G_po, G_pml, G_dyn, swa ? WIN : 0, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, G_att16, (CUdeviceptr)0);
        }
        if (!swa) gl++;
        // ---- o: 两份额并行, GPU partial 顺手镜像 (copyf+flag, CPU 稍后消费) ----
        double tb = G_prof_lv ? now_s() : 0;
        int r2 = -1;
        if (onpu && kvround) { // 归并结果就在 CPU, 直接发布 o 回合 (免 flag/d2h)
            r2 = Npu::publish_ox(G_att_h + (uint64_t)k_cuda * 2);
        } else if (onpu) {
            Cu::launch(F_flag, 1, 1, 1, G_of_d, G_fbase + L);
            while (*(volatile int32_t*)G_of_h < G_fbase + L) {}
            Cu::d2h(G_ox_h, G_att16 + (uint64_t)k_cuda * 2, (uint64_t)G_ocn * 2); // 先 d2h 再排 GPU o gemv
        }
        if (k_cuda) {
            Cu::launch(F_gemv_q4k_sk, D, 1, 128, G_ow + O_B * L, RB_O, k_cuda, D, G_att16, G_aout);
            Cu::launch(F_copyf, 24, 1, 256, G_aoutmir_d, G_aout, D);
            Cu::launch(F_flag, 1, 1, 1, G_og_d, G_fbase + L);
        }
        if (onpu) {
            if (r2 < 0) r2 = Npu::publish_ox(G_ox_h);
            Npu::wait_round(r2);
            for (int i = 0; i < D; i += 8) {
                __m256 acc = _mm256_loadu_ps(Npu::G_chips[0].oy_pin + i);
                for (int c = 1; c < Npu::NCHIP; c++) acc = _mm256_add_ps(acc, _mm256_loadu_ps(Npu::G_chips[c].oy_pin + i));
                _mm256_storeu_ps(G_ored + i, acc);
            }
        }
        if (G_prof_lv) G_prof[6] += now_s() - tb;
        // ---- FFN: norm2 留 GPU (镜像给 qx8), 路径与 legacy 相同 ----
        CUdeviceptr aoutp = k_cuda ? G_aout : (CUdeviceptr)0;
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, aoutp, onpu ? G_ored_d : (CUdeviceptr)0, norms_l + (uint64_t)D * 4, G_xh, L >= 1 ? G_xmir_d : (CUdeviceptr)0, D, EPS_LN);
        ffn(L); // L0 dense -> G_fout; MoE: 路由 + NPU 回合 + 归约进 G_red
        if (L == 0) {
            Cu::launch(F_copyf, 24, 1, 256, G_fmir_d, G_fout, D);
            Cu::launch(F_flag, 1, 1, 1, G_og_d + 16, G_fbase + L);
            while (*(volatile int32_t*)(G_og_h + 4) < G_fbase + L) {} // 真实依赖: dense FFN 完成 (legacy 同样串行)
        }
        // ---- CPU x_res 更新 (aout 镜像标志此时早已置位, 零等待) ----
        if (k_cuda) while (*(volatile int32_t*)G_og_h < G_fbase + L) {}
        const float* fsrc = L == 0 ? G_fmir : G_red;
        for (int i = 0; i < D; i += 8) {
            __m256 a = k_cuda ? _mm256_loadu_ps(G_aoutmir + i) : _mm256_setzero_ps();
            if (onpu) a = _mm256_add_ps(a, _mm256_loadu_ps(G_ored + i));
            if (aoutd) _mm256_storeu_ps(aoutd + (uint64_t)L * D + i, a);
            if (foutd) _mm256_storeu_ps(foutd + (uint64_t)L * D + i, _mm256_loadu_ps(fsrc + i));
            a = _mm256_add_ps(a, _mm256_loadu_ps(fsrc + i));
            _mm256_storeu_ps(G_xres + i, _mm256_add_ps(_mm256_loadu_ps(G_xres + i), a));
        }
        if (resid) memcpy(resid + (uint64_t)(1 + L) * D, G_xres, D * 4);
    }
    G_pos++;
    if (G_prof_lv && ++G_prof_n % 16 == 0)
        fprintf(stderr, "ℹ️ prof(每token ms): route %.1f 等npu %.1f 归约 %.1f qkv回合 %.1f o回合 %.1f\n", G_prof[1] / G_prof_n * 1e3, G_prof[3] / G_prof_n * 1e3, G_prof[4] / G_prof_n * 1e3, G_prof[5] / G_prof_n * 1e3, G_prof[6] / G_prof_n * 1e3);
    if (!out_logits) { Cu::sync(); return; }
    cpu_norm(G_xres, G_mnw.data(), G_xh_pin, G_xh32);
    Cu::h2d(G_xh, G_xh_pin, (uint64_t)D * 2);
    Cu::launch(F_gemv_q8, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::d2h(out_logits, G_logits, (uint64_t)VOCAB * 4);
}

void attention(int L) {
    bool swa = IS_SWA[L];
    int rsm = swa ? SWA_RS - 1 : 0x7FFFFFFF; // 槽 = pos & rsm
    CUdeviceptr kq_l = G_kq + G_kvoff[L] * KV_H * HD;
    CUdeviceptr ks_l = G_ks + G_kvoff[L] * (KV_H * HD / 32) * 2;
    CUdeviceptr vq_l = G_vq + G_kvoff[L] * KV_H * VHD;
    CUdeviceptr vs_l = G_vs + G_kvoff[L] * (KV_H * VHD / 32) * 2;
    bool anpu = Npu::G_npu_on && G_aqn > 0, onpu = Npu::G_npu_on && G_ocn > 0;
    if (!anpu) {
        Cu::launch(F_gemv_q4k, (QKV_N + 1) / 2, 1, 64, G_qkvw + QKV_B * L, RB_D, D, QKV_N, G_xh, G_qkv);
    } else { // qkv 回合: GPU 算头部行, NPU 算尾部 G_aqn 行 (x 走 add_norm#1 的 f32 镜像)
        Cu::launch(F_flag, 1, 1, 1, G_af_d, G_fbase + L); // add_norm#1 完成标志 (调用方已带镜像)
        int n_cuda = G_attn_shadow ? QKV_N : QKV_N - G_aqn; // shadow: GPU 全量, NPU 结果只对拍不回填
        if (n_cuda) Cu::launch(F_gemv_q4k, (n_cuda + 1) / 2, 1, 64, G_qkvw + QKV_B * L, RB_D, D, n_cuda, G_xh, G_qkv);
        double ta = G_prof_lv ? now_s() : 0;
        while (*(volatile int32_t*)G_af_h < G_fbase + L) {}
        for (int i = 0; i < D; i += 8) _mm_storeu_si128((__m128i*)(Npu::G_ax_pin + (uint64_t)i * 2), _mm256_cvtps_ph(_mm256_loadu_ps(G_axmir + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        int r = Npu::publish_ax(Npu::G_ax_pin);
        Npu::wait_round(r);
        int aq_rc = G_aqn / Npu::NCHIP;
        for (int c = 0; c < Npu::NCHIP; c++) memcpy(G_aqstage + (uint64_t)c * aq_rc, Npu::G_chips[c].aq_pin, (uint64_t)aq_rc * 4);
        if (G_attn_shadow) {
            Cu::sync();
            vector<float> gy(G_aqn);
            Cu::d2h(gy.data(), G_qkv + (uint64_t)(QKV_N - G_aqn) * 4, (uint64_t)G_aqn * 4);
            double err = 0, mag = 0;
            int bad = -1;
            for (int i = 0; i < G_aqn; i++) {
                double e = std::fabs((double)gy[i] - G_aqstage[i]);
                if (e > err) { err = e; bad = i; }
                mag = std::max(mag, std::fabs((double)gy[i]));
            }
            fprintf(stderr, "🔍 L%d qkv shadow: 最大误差 %.4g @%d (量级 %.4g, 相对 %.3g) gpu %.5g npu %.5g\n", L, err, bad, mag, err / (mag > 1e-30 ? mag : 1e-30), bad >= 0 ? gy[bad] : 0.0f, bad >= 0 ? G_aqstage[bad] : 0.0f);
        } else Cu::h2d(G_qkv + (uint64_t)n_cuda * 4, G_aqstage, (uint64_t)G_aqn * 4); // 流序在 rope 之前
        if (G_prof_lv) G_prof[5] += now_s() - ta;
    }
    Cu::launch(F_rope, 34, 1, 128, G_qkv, G_dyn, swa ? THETA_SWA : THETA_FULL, VSCALE, kq_l, ks_l, vq_l, vs_l, rsm, (CUdeviceptr)0, (CUdeviceptr)0, 8);
    if (L == G_dbgq_layer) { Cu::sync(); G_dbgq.resize((uint64_t)N_HEAD * HD); Cu::d2h(G_dbgq.data(), G_qkv, (uint64_t)N_HEAD * HD * 4); }
    Cu::launch(G_dec_attn ? F_attn_dec_mma : F_attn, KV_H, 128, 128, kq_l, ks_l, vq_l, vs_l, G_qkv, G_dyn, SCALE, swa ? WIN : 0, rsm, G_po, G_pml); // 段数与 kernels.cu NSEG 一致
    Cu::launch(F_attn_mrg, N_HEAD, 1, 128, G_po, G_pml, G_dyn, swa ? WIN : 0, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, G_att16, (CUdeviceptr)0);
    if (!onpu) {
        Cu::launch(F_gemv_q4k_sk, D, 1, 128, G_ow + O_B * L, RB_O, O_K, D, G_att16, G_aout);
        return;
    }
    // o 回合: GPU 算头部 k_cuda 列 (q4_K 超块对齐, 校验保证 1024 倍数), NPU 算尾部列, partial CPU 归约进 G_ored
    int k_cuda = O_K - G_ocn;
    Cu::launch(F_flag, 1, 1, 1, G_of_d, G_fbase + L);
    double tb = G_prof_lv ? now_s() : 0;
    while (*(volatile int32_t*)G_of_h < G_fbase + L) {}
    Cu::d2h(G_ox_h, G_att16 + (uint64_t)k_cuda * 2, (uint64_t)G_ocn * 2); // 先 d2h 再排 GPU gemv, 避免 d2h 被自己的 gemv 卡住
    if (k_cuda) Cu::launch(F_gemv_q4k_sk, D, 1, 128, G_ow + O_B * L, RB_O, k_cuda, D, G_att16, G_aout);
    int r2 = Npu::publish_ox(G_ox_h);
    Npu::wait_round(r2);
    for (int i = 0; i < D; i += 8) {
        __m256 acc = _mm256_loadu_ps(Npu::G_chips[0].oy_pin + i);
        for (int c = 1; c < Npu::NCHIP; c++) acc = _mm256_add_ps(acc, _mm256_loadu_ps(Npu::G_chips[c].oy_pin + i));
        _mm256_storeu_ps(G_ored + i, acc);
    }
    if (G_prof_lv) G_prof[6] += now_s() - tb;
}

void ffn(int L) { // 结果写 G_fout (不含残差); NPU 模式专家结果在 G_red (调用方折入下一层 add_norm), G_fout 置零
    if (L == 0) {
        Cu::launch(F_gemv_glu, (FF_DENSE + 1) / 2, 1, 64, G_dense, G_dense + (uint64_t)FF_DENSE * RB_D, RB_D, D, FF_DENSE, G_xh, G_h16);
        Cu::launch(F_gemv_q4k, (D + 1) / 2, 1, 64, G_dense + 2 * (uint64_t)FF_DENSE * RB_D, RB_O, O_K, D, G_h16, G_fout);
        return;
    }
    int m = L - 1;
    Cu::launch(F_gemv_f32w, N_EXP / 4, 1, 128, G_gate + (uint64_t)m * N_EXP * D * 4, D, N_EXP, G_xh, G_scores_d);
    Cu::launch(F_flag, 1, 1, 1, G_scores_d + (uint64_t)N_EXP * 4, G_fbase + m);
    double t1 = G_prof_lv ? now_s() : 0;
    int rr = route_layer(m); // 自旋分数 -> top8 -> NPU 发布 (回退模式只算路由)
    double t2 = G_prof_lv ? now_s() : 0;
    if (G_prof_lv) G_prof[1] += t2 - t1;
    if (Npu::G_npu_on) { // 等 worker 收齐 NCHIP 份 partial, AVX 归约进 G_red (pinned, 下一层 add_norm 零拷贝折入)
        Npu::wait_round(rr);
        double t3 = G_prof_lv ? now_s() : 0;
        if (G_prof_lv) G_prof[3] += t3 - t2;
        for (int i = 0; i < D; i += 8) {
            __m256 acc = _mm256_loadu_ps(Npu::G_chips[0].y_pin + i);
            for (int c = 1; c < Npu::NCHIP; c++) acc = _mm256_add_ps(acc, _mm256_loadu_ps(Npu::G_chips[c].y_pin + i));
            _mm256_storeu_ps(G_red + i, acc);
        }
        Cu::use();
        if (G_prof_lv) G_prof[4] += now_s() - t3;
        return;
    }
    read_experts(m, s_route[m]); // 回退: 盘上流式 + CUDA w2 gemv
    Cu::h2d(G_expd, G_exph, TOPK * SLOT_B);
    for (int i = 0; i < TOPK; i++) {
        CUdeviceptr ep = G_expd + (uint64_t)i * SLOT_B;
        Cu::launch(F_w2glu, (FF_EXP + 1) / 2, 1, 64, ep, ep + EOFF[1], ep + EOFF[2], ep + EOFF[3], ep + EOFF[4], ep + EOFF[5], D, FF_EXP, G_xh, G_h16);
        Cu::launch(F_w2down, (D + 1) / 2, 1, 64, ep + EOFF[6], ep + EOFF[7], ep + EOFF[8], FF_EXP, D, G_h16, G_fout, s_rw[m][i], i > 0 ? 1 : 0);
    }
}

void upload_dyn(int token) {
    G_fbase += 128;
    G_dyn_h[0] = token;
    G_dyn_h[1] = G_pos;
    G_dyn_h[2] = G_fbase;
    G_dyn_h[3] = G_kvy > 0 ? (int)Npu::kv_gcount(G_pos + 1) : -1; // split-KV: 全注意力层 GPU 分片行数 (含当前行若归 GPU)
    G_dyn_h[4] = G_kvy > 0 ? (int)Npu::kv_slot(G_pos) : 0; // 当前行属主内槽号
    G_dyn_h[5] = G_kvy > 0 ? Npu::kv_owner(G_pos) : -1; // 属主 (-1 GPU)
    Cu::h2d(G_dyn, G_dyn_h, 24);
}

struct PfCtx { int bi = 0, T = 0, p0 = 0; }; // 在飞 chunk 槽位: bi = 专属缓冲组 (P_x / P_xh16_h / P_meta_h 按 bi 双份)

// ---- prefill: CPU 批量路由 (sigmoid+bias top8 norm_topk, 与 route_layer 同语义) + NPU meta 构建 ----
void pf_route_meta(const PfCtx& c, int m, int T) {
    const float* bias = G_bias.data() + (uint64_t)m * N_EXP;
    const int NTH = 8;
    vector<std::thread> ths;
    for (int th = 0; th < NTH; th++) ths.emplace_back([&, th] {
        for (int t = th; t < T; t += NTH) {
            float s[N_EXP];
            int idx[N_EXP];
            const float* row = P_gate_h + (uint64_t)t * N_EXP;
            for (int i = 0; i < N_EXP; i++) { s[i] = 1.0f / (1.0f + expf(-row[i])); idx[i] = i; }
            std::partial_sort(idx, idx + TOPK, idx + N_EXP, [&](int a2, int b2) { return s[a2] + bias[a2] > s[b2] + bias[b2]; });
            float wsum = 1e-20f;
            for (int i = 0; i < TOPK; i++) wsum += s[idx[i]];
            for (int i = 0; i < TOPK; i++) {
                s_sel8[t][i] = idx[i];
                s_w8[t][i] = s[idx[i]] / wsum * ROUTE_SCALE;
            }
        }
    });
    for (auto& th : ths) th.join();
    uint8_t* mh = P_meta_h[c.bi];
    int32_t* etab = (int32_t*)mh;
    int32_t* tix = (int32_t*)(mh + Npu::PF_ETAB_B);
    float* wrt = (float*)(mh + Npu::PF_ETAB_B + Npu::PF_TIX_B);
    int32_t* hoff = (int32_t*)(mh + Npu::PF_ETAB_B + 2 * Npu::PF_TIX_B);
    int ecnt[N_EXP] = {};
    for (int t = 0; t < T; t++)
        for (int i = 0; i < TOPK; i++) ecnt[s_sel8[t][i]]++;
    int off = 0, ewr[N_EXP];
    for (int e = 0; e < N_EXP; e++) { etab[e * 2] = ecnt[e]; etab[e * 2 + 1] = off; ewr[e] = off; off += ecnt[e]; }
    uint32_t cur = 0; // hp 池预算 (与 kernel pf_chunk_bytes 公式一致)
    for (int e = 0; e < N_EXP; e++) {
        hoff[e] = (int32_t)cur;
        for (int m0 = 0; m0 < ecnt[e]; m0 += Npu::PF_MC) {
            int mc = ecnt[e] - m0 < Npu::PF_MC ? ecnt[e] - m0 : Npu::PF_MC;
            cur += (uint32_t)((mc + 15) / 16) * 8192;
        }
    }
    if (cur > (32u << 20)) { fprintf(stderr, "❌ hp 池溢出 %u\n", cur); _Exit(1); }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < TOPK; i++) {
            int e = s_sel8[t][i];
            tix[ewr[e]] = t;
            wrt[ewr[e]++] = s_w8[t][i];
        }
}

void pf_begin(const PfCtx& c, const int* toks) { // P_toks 单份: 入队后即被 embed 消费 (流内序)
    Cu::h2d(P_toks, toks, (uint64_t)c.T * 4);
    Cu::launch(F_embed_pf, c.T, 1, 256, G_embed, P_toks, P_x[c.bi], D);
}

// 按维度拆 prefill 混合层: NPU 头行批量上传 + k_kvpf1 回合 + 归一化按列拼进 P_att 尾部头区 (v0 同步)
void pf_kv_mix_h(int L, int T, int p0) {
    int gl = G_glidx[L], ntile = (T + 7) / 8, gh = 8 - G_kvnh, vw = 128 / G_kvm;
    Cu::d2h(H_kvstg, P_kvstg, (uint64_t)T * 2592); // 同步点: rope/qpack/attn 全完成
    Cu::d2h(H_qpk, P_qpk, (uint64_t)8 * (Npu::PF_T / 8) * 24832);
    Npu::kvh_pf_upload(gl, p0, T, H_kvstg);
    Npu::kvh_pf_launch(gl, p0, T, H_qpk);
    const int NTH = 16;
    for (int c = 0; c < G_kvnh * G_kvm; c++) { // 逐芯取 partial, 归一化写 H_atttail [T][NH*16 q][128 v] 的本芯列
        Npu::kvh_pf_fetch(c, T, H_npo, H_npml);
        int hrel = c / G_kvm, j = c % G_kvm;
        vector<std::thread> ths;
        for (int th = 0; th < NTH; th++) ths.emplace_back([&, th, hrel, j] {
            for (int t = th; t < T; t += NTH) {
                int jt = t >> 3, tt = t & 7;
                const float* po = H_npo + (size_t)jt * 8 * vw * 16 + (size_t)tt * vw * 16;
                const float* Lp = H_npml + (size_t)jt * 256 + 128 + tt * 16;
                for (int nn = 0; nn < 16; nn++) {
                    float inv = 1.0f / Lp[nn];
                    uint16_t* dst = (uint16_t*)H_atttail + ((size_t)t * G_kvnh * 16 + (size_t)hrel * 16 + nn) * VHD + (size_t)j * vw;
                    for (int v = 0; v < vw; v++) dst[v] = _cvtss_sh(po[(size_t)v * 16 + nn] * inv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                }
            }
        });
        for (auto& t2 : ths) t2.join();
    }
    Cu::h2d2d(P_att + (uint64_t)gh * 16 * VHD * 2, (uint64_t)O_K * 2, H_atttail, (uint64_t)G_kvnh * 16 * VHD * 2, (uint64_t)G_kvnh * 16 * VHD * 2, (uint64_t)T);
}

// 一层的 GPU 段 (attn 链 + 残差; moe 层再加路由分数 d2h + CPU 路由 + meta), 不含 NPU dispatch/join
void pf_front(const PfCtx& c, int L) {
    int T = c.T, p0 = c.p0;
    CUdeviceptr px = P_x[c.bi];
    unsigned gT = (unsigned)((T + 63) / 64);
    double ta = G_prof_lv ? now_s() : 0;
    bool swa = IS_SWA[L];
    int rsm = swa ? SWA_RS - 1 : 0x7FFFFFFF;
    CUdeviceptr norms_l = G_norms + (uint64_t)L * 2 * D * 4;
    CUdeviceptr kq_l = G_kq + G_kvoff[L] * KV_H * HD;
    CUdeviceptr ks_l = G_ks + G_kvoff[L] * (KV_H * HD / 32) * 2;
    CUdeviceptr vq_l = G_vq + G_kvoff[L] * KV_H * VHD;
    CUdeviceptr vs_l = G_vs + G_kvoff[L] * (KV_H * VHD / 32) * 2;
    Cu::launch(F_addnorm_pf, T, 1, 1024, px, (CUdeviceptr)0, (CUdeviceptr)0, norms_l, P_xh, D, EPS_LN);
    Cu::launch(F_gemm_q4k, gT, (QKV_N + 63) / 64, 128, G_qkvw + QKV_B * L, RB_D, D, QKV_N, P_xh, T, P_qkv);
    bool kvh = G_kvnh > 0 && !swa; // 按维度拆全注意力层
    int ghp = kvh ? 8 - G_kvnh : 8; // GPU 头数 (swa 恒 8)
    Cu::launch(F_rope_pf, 34, T, 128, P_qkv, p0, swa ? THETA_SWA : THETA_FULL, VSCALE, kq_l, ks_l, vq_l, vs_l, rsm, QKV_N, kvh ? ghp : 8, kvh ? P_kvstg : (CUdeviceptr)0);
    if (kvh) Cu::launch(F_qpack_pf, 8, (unsigned)((T + 7) / 8), 128, P_qkv, T, (T + 7) / 8, QKV_N, SCALE, P_qpk);
    unsigned gy = (unsigned)(swa ? KV_H : ghp);
    if (gy) {
        if (G_attn_mma) { if (!(G_pf_abl & 32)) Cu::launch_sm(F_attn_pf_mma, (unsigned)((T + 7) / 8), gy, 256, 72704, kq_l, ks_l, vq_l, vs_l, P_qkv, p0, SCALE, swa ? WIN : 0, rsm, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, P_att, QKV_N, T, G_pf_abl); }
        else Cu::launch(F_attn_pf, gy, T, 128, kq_l, ks_l, vq_l, vs_l, P_qkv, p0, SCALE, swa ? WIN : 0, rsm, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, P_att, QKV_N);
    }
    if (kvh) pf_kv_mix_h(L, T, p0); // NPU 头的 prefill 注意力回合 + 列拼接 (v0 同步)
    Cu::launch(F_gemm_q4k, gT, D / 64, 128, G_ow + O_B * L, RB_O, O_K, D, P_att, T, P_aout);
    Cu::launch(F_add, 512, 1, 256, px, P_aout, T * D);
    Cu::launch(F_addnorm_pf, T, 1, 1024, px, (CUdeviceptr)0, (CUdeviceptr)0, norms_l + (uint64_t)D * 4, P_xh2, D, EPS_LN);
    if (L == 0) {
        Cu::launch(F_gemm_q4k, gT, FF_DENSE / 64, 128, G_dense, RB_D, D, FF_DENSE, P_xh2, T, P_g);
        Cu::launch(F_gemm_q4k, gT, FF_DENSE / 64, 128, G_dense + (uint64_t)FF_DENSE * RB_D, RB_D, D, FF_DENSE, P_xh2, T, P_u);
        Cu::launch(F_silu_mul, 512, 1, 256, P_g, P_u, P_h16, T * FF_DENSE);
        Cu::launch(F_gemm_q4k, gT, D / 64, 128, G_dense + 2 * (uint64_t)FF_DENSE * RB_D, RB_O, O_K, D, P_h16, T, P_fout);
        Cu::launch(F_add, 512, 1, 256, px, P_fout, T * D);
        return;
    }
    int m = L - 1;
    Cu::launch(F_f32w_pf, N_EXP / 4, T, 128, G_gate + (uint64_t)m * N_EXP * D * 4, D, N_EXP, P_xh2, P_gate);
    if (G_prof_lv) { Cu::sync(); G_pfprof[0] += now_s() - ta; ta = now_s(); }
    Cu::d2h(P_gate_h, P_gate, (uint64_t)T * N_EXP * 4); // 同步点: 路由分数 + NPU x 下行
    Cu::d2h(P_xh16_h[c.bi], P_xh2, (uint64_t)T * D * 2);
    pf_route_meta(c, m, T);
    if (G_prof_lv) G_pfprof[1] += now_s() - ta;
}

void pf_dispatch(const PfCtx& c, int L) { // 发布本层 NPU 批 (不等); bi 缓冲 join 前不改写
    Npu::pf_publish(L - 1, c.T, P_xh16_h[c.bi], P_meta_h[c.bi]);
}

// 8 芯 f16 partial 归约 + 加回残差; 流水下与新批 kernel 并行 (worker 的 y 回读在新批 kernel 之后, 远晚于本归约, pfy_pin 单份安全)
void pf_reduce_add(const PfCtx& c) {
    double ta = G_prof_lv ? now_s() : 0;
    int T = c.T;
    const int NTH = 8;
    vector<std::thread> ths;
    uint64_t per = ((uint64_t)T * D / NTH + 7) & ~7ull;
    for (int th = 0; th < NTH; th++) ths.emplace_back([&, th] {
        uint64_t i0 = th * per, i1 = std::min(i0 + per, (uint64_t)T * D);
        for (uint64_t i = i0; i < i1; i += 8) {
            __m256 acc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(Npu::G_chips[0].pfy_pin + i * 2)));
            for (int cc = 1; cc < Npu::NCHIP; cc++) acc = _mm256_add_ps(acc, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(Npu::G_chips[cc].pfy_pin + i * 2))));
            _mm256_storeu_ps(P_ynpu_h + i, acc);
        }
    });
    for (auto& th : ths) th.join();
    Cu::h2d(P_ynpu, P_ynpu_h, (uint64_t)T * D * 4); // P_ynpu 单份: 流内序保证上一次 add 已消费
    Cu::launch(F_add, 512, 1, 256, P_x[c.bi], P_ynpu, T * D);
    if (G_prof_lv) { G_pfprof[4] += now_s() - ta; G_pfprof_n++; }
}

// 一对 chunk 的错层流水 (T2=0 退化为单 chunk 串行): front 前必须收完自己上一层的 NPU 批; front(A,L) 先于 front(B,L) (B 的注意力读 A 的 KV);
// NPU 单批在飞: 新批 dispatch 后再 join 旧批, 旧批归约藏进新批窗口
void prefill_pair(const int* t1, int T1, const int* t2, int T2) {
    PfCtx cs[2] = {{0, T1, G_pos}, {1, T2, G_pos + T1}};
    PfCtx* fly = nullptr; // NPU 在飞批属主
    pf_begin(cs[0], t1);
    if (T2) pf_begin(cs[1], t2);
    for (int L = 0; L < N_LAYER; L++)
        for (int k = 0; k < (T2 ? 2 : 1); k++) {
            PfCtx& c = cs[k];
            double ta = G_prof_lv ? now_s() : 0;
            if (fly == &c) { Npu::pf_join_upto(Npu::pf_published()); pf_reduce_add(c); fly = nullptr; }
            if (G_prof_lv) { G_pfprof[3] += now_s() - ta; }
            pf_front(c, L);
            if (L == 0) continue;
            if (fly) {
                PfCtx& o = *fly;
                pf_dispatch(c, L); // 先发布: worker 立即上传+排队新批 (与在飞 kernel 重叠)
                fly = &c;
                double tb = G_prof_lv ? now_s() : 0;
                Npu::pf_join_upto(Npu::pf_published() - 1); // 等旧批
                if (G_prof_lv) G_pfprof[3] += now_s() - tb;
                pf_reduce_add(o); // 归约与新批 kernel 并行
            } else {
                pf_dispatch(c, L);
                fly = &c;
            }
        }
    if (fly) {
        double ta = G_prof_lv ? now_s() : 0;
        Npu::pf_join_upto(Npu::pf_published());
        if (G_prof_lv) G_pfprof[3] += now_s() - ta;
        pf_reduce_add(*fly);
    }
    Cu::sync();
    G_pos += T1 + T2;
}

} // namespace

extern "C" {

void mimo_init(const char* dir, int gpu) {
    G_dir = dir;
    for (int L = 0, g = 0; L < N_LAYER; L++) G_glidx[L] = IS_SWA[L] ? -1 : g++;
    Cu::init(gpu, mimo_fatbin);
    F_gemv_q4k = Cu::func("k_gemv2_q4k");
    F_gemv_q8 = Cu::func("k_gemv2_q8");
    F_gemv_glu = Cu::func("k_gemv2_glu");
    F_gemv_q4k_sk = Cu::func("k_gemv2_q4k_sk");
    F_repack_q8 = Cu::func("k_repack_q8");
    F_quant_q8 = Cu::func("k_quant_q8_0");
    F_gemv_f32w = Cu::func("k_gemv_f32w");
    F_add_norm = Cu::func("k_add_norm");
    F_copyf = Cu::func("k_copyf");
    F_flag = Cu::func("k_flag");
    F_add = Cu::func("k_add");
    F_embed = Cu::func("k_embed_q4k");
    F_dq_q6k = Cu::func("k_dq_q6k_f16");
    F_rope = Cu::func("k_rope_qkv");
    F_attn = Cu::func("k_attn_dec");
    F_attn_mrg = Cu::func("k_attn_mrg");
    F_w2glu = Cu::func("k_gemv_w2glu");
    F_w2down = Cu::func("k_gemv_w2down");
    F_gemm_q4k = Cu::func("k_gemm_q4k");
    F_embed_pf = Cu::func("k_embed_pf");
    F_addnorm_pf = Cu::func("k_addnorm_pf");
    F_norm_only_pf = Cu::func("k_norm_only_pf");
    F_rope_pf = Cu::func("k_rope_qkv_pf");
    F_qpack_pf = Cu::func("k_qpack_pf");
    F_attn_pf = Cu::func("k_attn_pf");
    F_attn_pf_mma = Cu::func("k_attn_pf_mma");
    Cu::set_smem(F_attn_pf_mma, 72704); // 动态 smem (kernels.cu PFA_SMEM)
    F_attn_dec_mma = Cu::func("k_attn_dec_mma");
    G_dec_attn = getenv("MIMO_DEC_ATTN") ? atoi(getenv("MIMO_DEC_ATTN")) : 1;
    F_f32w_pf = Cu::func("k_gemv_f32w_pf");
    F_silu_mul = Cu::func("k_silu_mul");
    if (getenv("MIMO_CTX")) G_ctx = atoi(getenv("MIMO_CTX"));
    if (G_ctx < 256) G_ctx = 256;
    G_prof_lv = getenv("MIMO_PROF") ? atoi(getenv("MIMO_PROF")) : 0;
    G_attn_shadow = getenv("MIMO_ATTN_SHADOW") ? atoi(getenv("MIMO_ATTN_SHADOW")) : 0;
    { // 注意力分摊份额: 严格校验, 不满足直接报错退出
        bool npu_env = !getenv("MIMO_NPU") || atoi(getenv("MIMO_NPU")) != 0;
        G_aqn = getenv("MIMO_NPU_QKV") ? atoi(getenv("MIMO_NPU_QKV")) : 0;
        G_ocn = getenv("MIMO_NPU_O") ? atoi(getenv("MIMO_NPU_O")) : 0;
        if ((G_aqn || G_ocn) && !npu_env) { fprintf(stderr, "❌ MIMO_NPU_QKV/MIMO_NPU_O 需要 NPU 模式 (MIMO_NPU=0 不可用)\n"); _Exit(1); }
        if (G_aqn < 0 || G_aqn > QKV_N || (G_aqn % 1024 != 0 && G_aqn != QKV_N)) { fprintf(stderr, "❌ MIMO_NPU_QKV=%d 非法: 必须是 1024 的倍数 (0..26624) 或 %d (全 NPU)\n", G_aqn, QKV_N); _Exit(1); }
        if (G_ocn < 0 || G_ocn > O_K || G_ocn % 1024 != 0) { fprintf(stderr, "❌ MIMO_NPU_O=%d 非法: 必须是 1024 的倍数 (0..%d)\n", G_ocn, O_K); _Exit(1); }
        if (G_aqn || G_ocn) fprintf(stderr, "ℹ️ 注意力分摊: qkv NPU %d 行 (GPU %d) + o NPU %d 列 (GPU %d), 每芯 W8 %.2fGB\n", G_aqn, QKV_N - G_aqn, G_ocn, O_K - G_ocn,
                                     70.0 * ((uint64_t)(G_aqn / 8) * (D + 2) + (G_ocn ? (uint64_t)D * (G_ocn / 8 + 2) : 0)) / 1e9);
        // split-KV 配置 (T0 纯 CUDA 分界 + 周期 x+8y 轮转), 校验只看合法性和显存, 不限制组合
        G_kvt0 = getenv("MIMO_KV_T0") ? atoll(getenv("MIMO_KV_T0")) : 0;
        G_kvx = getenv("MIMO_KV_X") ? atoi(getenv("MIMO_KV_X")) : 0;
        G_kvy = getenv("MIMO_KV_Y") ? atoi(getenv("MIMO_KV_Y")) : 0;
        if (G_kvt0 < 0 || G_kvx < 0 || G_kvy < 0) { fprintf(stderr, "❌ MIMO_KV_T0/X/Y 必须 >= 0\n"); _Exit(1); }
        if (G_kvy > 0 && !npu_env) { fprintf(stderr, "❌ MIMO_KV_Y>0 需要 NPU 模式\n"); _Exit(1); }
        if (G_kvy > 0 && G_attn_shadow) { fprintf(stderr, "❌ MIMO_ATTN_SHADOW 与 split-KV 不能同开\n"); _Exit(1); }
        Npu::G_kv_t0 = G_kvt0; // 提前设 (kvoff/容量公式用), Npu::init 会再设一遍
        Npu::G_kv_x = G_kvx;
        Npu::G_kv_y = G_kvy;
        // 按维度拆配置: 每个 token 的 KV 按 kv 头 (x 组内 V 列) 分到 GPU + NPU, 无任何位置轴拆分
        G_kvnh = getenv("MIMO_KV_NH") ? atoi(getenv("MIMO_KV_NH")) : 0;
        G_kvm = getenv("MIMO_KV_M") ? atoi(getenv("MIMO_KV_M")) : 1;
        if (G_kvnh < 0 || G_kvnh > 8 || (G_kvm != 1 && G_kvm != 2 && G_kvm != 4 && G_kvm != 8) || G_kvnh * G_kvm > 8) { fprintf(stderr, "❌ MIMO_KV_NH=%d/MIMO_KV_M=%d 非法: NH 0..8, M 1/2/4/8, NH*M <= 8\n", G_kvnh, G_kvm); _Exit(1); }
        if (G_kvnh > 0 && !npu_env) { fprintf(stderr, "❌ MIMO_KV_NH>0 需要 NPU 模式\n"); _Exit(1); }
        if (G_kvnh > 0 && G_kvy > 0) { fprintf(stderr, "❌ MIMO_KV_NH (按维度拆) 与 MIMO_KV_T0/X/Y (按位置拆) 不能同开\n"); _Exit(1); }
        if (G_kvnh > 0 && (G_aqn || G_ocn || G_attn_shadow)) { fprintf(stderr, "❌ MIMO_KV_NH 暂不支持与 MIMO_NPU_QKV/O 或 SHADOW 组合\n"); _Exit(1); }
        Npu::G_kv_nh = G_kvnh;
        Npu::G_kv_m = G_kvm;
        if (G_kvnh > 0) fprintf(stderr, "ℹ️ split-KV 按维度: NPU 尾部 %d 头 x %d 芯/头 (V 每芯 %d 列), GPU %d 头; 每芯分片 ~%.2fGB\n",
                                 G_kvnh, G_kvm, 128 / G_kvm, 8 - G_kvnh, 10.0 * (((int64_t)G_ctx + 1023) / 1024 * 1024) * (196.0 + 128.0 / G_kvm) / 1e9);
    }
    double t0 = now_s();
    { // shared: embed q4k 原样常驻 + lm_head q6k -> f16 -> Q8_0 重排 + model.norm
        St st = st_open(G_dir + "/shared.safetensors");
        auto e = st_ent(st, "embed_tokens.q4k", (uint64_t)VOCAB * RB_D);
        G_embed = Cu::alloc(e.second);
        load_dev(st.fd, e.first, e.second, G_embed);
        auto lh = st_ent(st, "lm_head.q6k", (uint64_t)VOCAB * (D / 256) * 210);
        CUdeviceptr tmp6 = Cu::alloc(lh.second);
        load_dev(st.fd, lh.first, lh.second, tmp6);
        CUdeviceptr tmp16 = Cu::alloc((uint64_t)VOCAB * D * 2);
        Cu::launch(F_dq_q6k, VOCAB, 1, 128, tmp6, D, tmp16);
        uint64_t rbq8 = (uint64_t)(D / 32) * 34;
        G_lmq8 = Cu::alloc((uint64_t)VOCAB * rbq8);
        Cu::launch(F_quant_q8, (unsigned)((uint64_t)VOCAB * D / 128), 1, 128, tmp16, G_lmq8);
        void* arep[] = {&G_lmq8, &rbq8, nullptr};
        Cu::ck(cuLaunchKernel(F_repack_q8, VOCAB, 1, 1, 256, 1, 1, (unsigned)rbq8, Cu::G_stream, arep, nullptr), "repack q8");
        Cu::sync();
        Cu::ck(cuMemFree(tmp6), "free q6k");
        Cu::ck(cuMemFree(tmp16), "free lm16");
        auto nm = st_ent(st, "model.norm.weight", D * 2);
        auto nf = read_bf16_f32(st.fd, nm.first, D);
        G_mnw = nf;
        G_mnorm = Cu::alloc(D * 4);
        Cu::h2d(G_mnorm, nf.data(), D * 4);
        Cu::sync();
        close(st.fd);
        fprintf(stderr, "ℹ️ shared 加载完成 (embed q4k %.2fGB + lm_head Q8_0 %.2fGB, %.1fs)\n", e.second / 1e9, VOCAB * rbq8 / 1e9, now_s() - t0);
    }
    G_qkvw = Cu::alloc(QKV_B * N_LAYER);
    G_ow = Cu::alloc(O_B * N_LAYER);
    G_nw.resize((uint64_t)N_LAYER * 2 * D);
    G_norms = Cu::alloc((uint64_t)N_LAYER * 2 * D * 4);
    G_sink = Cu::alloc((uint64_t)N_LAYER * N_HEAD * 4);
    G_gate = Cu::alloc((uint64_t)N_MOE * N_EXP * D * 4);
    G_bias.resize((uint64_t)N_MOE * N_EXP);
    G_eoff.resize((uint64_t)N_MOE * N_EXP * 9);
    G_lfd.resize(N_LAYER);
    double t1 = now_s();
    for (int L = 0; L < N_LAYER; L++) {
        char p[512];
        snprintf(p, sizeof(p), "%s/layer_%02d.safetensors", G_dir.c_str(), L);
        St st = st_open(p);
        G_lfd[L] = st.fd;
        auto qkv = st_ent(st, "self_attn.qkv_proj.q4k", QKV_B);
        load_dev(st.fd, qkv.first, QKV_B, G_qkvw + QKV_B * L);
        auto ow = st_ent(st, "self_attn.o_proj.q4k", O_B);
        load_dev(st.fd, ow.first, O_B, G_ow + O_B * L);
        G_qkvoff[L] = qkv.first;
        G_ooff[L] = ow.first;
        auto n1 = st_ent(st, "input_layernorm.weight", D * 2);
        auto n2 = st_ent(st, "post_attention_layernorm.weight", D * 2);
        auto f1 = read_bf16_f32(st.fd, n1.first, D), f2 = read_bf16_f32(st.fd, n2.first, D);
        memcpy(G_nw.data() + (uint64_t)L * 2 * D, f1.data(), D * 4);
        memcpy(G_nw.data() + ((uint64_t)L * 2 + 1) * D, f2.data(), D * 4);
        Cu::h2d(G_norms + (uint64_t)L * 2 * D * 4, f1.data(), D * 4);
        Cu::h2d(G_norms + ((uint64_t)L * 2 + 1) * D * 4, f2.data(), D * 4);
        Cu::sync(); // f1/f2 栈上临时
        if (IS_SWA[L]) {
            auto sk = st_ent(st, "self_attn.attention_sink_bias", N_HEAD * 2);
            auto sf = read_bf16_f32(st.fd, sk.first, N_HEAD);
            Cu::h2d(G_sink + (uint64_t)L * N_HEAD * 4, sf.data(), N_HEAD * 4);
            Cu::sync();
        }
        if (L == 0) {
            auto dg = st_ent(st, "mlp.gate_proj.q4k", (uint64_t)FF_DENSE * RB_D);
            auto du = st_ent(st, "mlp.up_proj.q4k", (uint64_t)FF_DENSE * RB_D);
            auto dd = st_ent(st, "mlp.down_proj.q4k", (uint64_t)D * RB_O);
            G_dense = Cu::alloc(2 * (uint64_t)FF_DENSE * RB_D + (uint64_t)D * RB_O);
            load_dev(st.fd, dg.first, dg.second, G_dense);
            load_dev(st.fd, du.first, du.second, G_dense + (uint64_t)FF_DENSE * RB_D);
            load_dev(st.fd, dd.first, dd.second, G_dense + 2 * (uint64_t)FF_DENSE * RB_D);
        } else {
            int m = L - 1;
            auto gw = st_ent(st, "mlp.gate.weight", (uint64_t)N_EXP * D * 2);
            auto gf = read_bf16_f32(st.fd, gw.first, (uint64_t)N_EXP * D);
            Cu::h2d(G_gate + (uint64_t)m * N_EXP * D * 4, gf.data(), (uint64_t)N_EXP * D * 4);
            Cu::sync();
            auto gb = st_ent(st, "mlp.gate.e_score_correction_bias", N_EXP * 4);
            read_all(st.fd, gb.first, G_bias.data() + (uint64_t)m * N_EXP, N_EXP * 4);
            char nm[96];
            const char* mats[3] = {"gate_proj", "up_proj", "down_proj"};
            const uint64_t lens[3] = {SEG_U2, SEG_S, SEG_B};
            const char* sufs[3] = {"u2", "s", "b"};
            for (int e = 0; e < N_EXP; e++)
                for (int mi = 0; mi < 3; mi++)
                    for (int si = 0; si < 3; si++) {
                        snprintf(nm, sizeof(nm), "experts.%d.%s.%s", e, mats[mi], sufs[si]);
                        G_eoff[(((uint64_t)m * N_EXP + e) * 3 + mi) * 3 + si] = st_ent(st, nm, lens[si]).first;
                    }
        }
        if (L % 10 == 0) fprintf(stderr, "\rℹ️ 层 %d/%d 加载", L, N_LAYER);
    }
    fprintf(stderr, "\rℹ️ 70 层注意力/norm/路由加载完成 (%.1fs)\n", now_s() - t1);
    uint64_t rows = 0; // KV: 全注意力层按 GPU 份额行数 (split-KV 精确公式), SWA 层 SWA_RS 槽环形 (窗口 128)
    uint64_t ngpu_rows = G_kvy > 0 ? (uint64_t)Npu::kv_gcount(G_ctx) : (uint64_t)G_ctx;
    for (int L = 0; L < N_LAYER; L++) {
        G_kvoff[L] = rows;
        rows += IS_SWA[L] ? SWA_RS : ngpu_rows;
    }
    uint64_t kvb = rows * (KV_H * (HD + VHD) + KV_H * (HD + VHD) / 32 * 2);
    fprintf(stderr, "ℹ️ KV 容量 %d tokens (Q8_0, 全注意力层全长 + SWA 层 %d 槽环形, %.1fGB)\n", G_ctx, SWA_RS, kvb / 1e9);
    if (G_kvy > 0) fprintf(stderr, "ℹ️ split-KV: T0=%lld x=%d y=%d (周期 %d), GPU 行 %llu/层, 芯0 行 %lld/层 (每芯分片 ~%.2fGB)\n", (long long)G_kvt0, G_kvx, G_kvy, G_kvx + 8 * G_kvy,
                              (unsigned long long)ngpu_rows, (long long)Npu::kv_ccount(G_ctx, 0), 10.0 * 8 * ((Npu::kv_ccount(G_ctx, 0) + 1023) / 1024 * 1024) * 324 / 1e9);
    G_kq = Cu::alloc(rows * KV_H * HD);
    G_ks = Cu::alloc(rows * (KV_H * HD / 32) * 2);
    G_vq = Cu::alloc(rows * KV_H * VHD);
    G_vs = Cu::alloc(rows * (KV_H * VHD / 32) * 2);
    G_x = Cu::alloc(D * 4);
    G_xh = Cu::alloc(D * 2);
    G_qkv = Cu::alloc(QKV_N * 4);
    G_att16 = Cu::alloc(O_K * 2);
    G_aout = Cu::alloc(D * 4);
    G_fout = Cu::alloc(D * 4);
    G_h16 = Cu::alloc(FF_DENSE * 2);
    G_logits = Cu::alloc((uint64_t)VOCAB * 4);
    G_po = Cu::alloc((uint64_t)128 * N_HEAD * VHD * 4);
    G_pml = Cu::alloc((uint64_t)128 * N_HEAD * 8);
    G_expd = Cu::alloc(TOPK * SLOT_B);
    G_dyn = Cu::alloc(32);
    G_dyn_h = (int32_t*)Cu::alloc_pinned(32);
    G_scores_h = (float*)Cu::alloc_pinned(N_EXP * 4 + 64);
    memset(G_scores_h, 0, N_EXP * 4 + 64);
    G_scores_d = Cu::devptr(G_scores_h);
    G_red = (float*)Cu::alloc_pinned(D * 4);
    memset(G_red, 0, D * 4);
    G_red_d = Cu::devptr(G_red);
    G_xmir = (float*)Cu::alloc_pinned(D * 4);
    G_xmir_d = Cu::devptr(G_xmir);
    const char* nv = getenv("MIMO_NPU");
    if (!nv || atoi(nv) != 0) {
        memset(G_repaux + D, 0, 1024); // xu 紧凑区之后: 全 1 区 768B (m=2 行1 的散射源) + 补齐
        memset(G_repaux + D, 1, 768);
        Npu::init(G_lfd.data(), G_eoff.data(), G_aqn, G_ocn, G_qkvoff, G_ooff, G_kvt0, G_kvx, G_kvy, G_ctx);
        Npu::start_workers();
        if (G_aqn || G_ocn) { // 注意力回合 host 侧缓冲
            G_axmir = (float*)Cu::alloc_pinned(D * 4);
            G_axmir_d = Cu::devptr(G_axmir);
            G_af_h = (int32_t*)Cu::alloc_pinned(64);
            memset(G_af_h, 0, 64);
            G_af_d = Cu::devptr(G_af_h);
            G_of_h = (int32_t*)Cu::alloc_pinned(64);
            memset(G_of_h, 0, 64);
            G_of_d = Cu::devptr(G_of_h);
            if (G_aqn) G_aqstage = (float*)Cu::alloc_pinned((uint64_t)G_aqn * 4);
            if (G_ocn) {
                G_ox_h = (uint8_t*)Cu::alloc_pinned((uint64_t)G_ocn * 2);
                G_ored = (float*)Cu::alloc_pinned(D * 4);
                memset(G_ored, 0, D * 4);
                G_ored_d = Cu::devptr(G_ored);
            }
        }
        if (G_kvy > 0 || G_kvnh > 0) { // split-KV host 侧缓冲
            G_qmir = (float*)Cu::alloc_pinned((uint64_t)N_HEAD * HD * 4);
            G_qmir_d = Cu::devptr(G_qmir);
            G_kvstage = (uint8_t*)Cu::alloc_pinned(10 * 2592);
            G_kvstage_d = Cu::devptr(G_kvstage);
            G_kf_h = (int32_t*)Cu::alloc_pinned(64);
            memset(G_kf_h, 0, 64);
            G_kf_d = Cu::devptr(G_kf_h);
            G_mf_h = (int32_t*)Cu::alloc_pinned(64);
            memset(G_mf_h, 0, 64);
            G_mf_d = Cu::devptr(G_mf_h);
            G_gpart = (float*)Cu::alloc_pinned((uint64_t)(N_HEAD * VHD + N_HEAD * 2) * 4);
            memset(G_gpart, 0, (uint64_t)(N_HEAD * VHD + N_HEAD * 2) * 4);
            G_gpart_d = Cu::devptr(G_gpart);
            G_att_h = (uint8_t*)Cu::alloc_pinned((uint64_t)O_K * 2);
        }
        if (G_aqn || G_ocn || G_kvy > 0 || G_kvnh > 0) { // CPU 残差流所需
            G_xh_pin = (uint8_t*)Cu::alloc_pinned((uint64_t)D * 2);
            G_aoutmir = (float*)Cu::alloc_pinned(D * 4);
            G_aoutmir_d = Cu::devptr(G_aoutmir);
            G_fmir = (float*)Cu::alloc_pinned(D * 4);
            G_fmir_d = Cu::devptr(G_fmir);
            G_og_h = (int32_t*)Cu::alloc_pinned(64);
            memset(G_og_h, 0, 64);
            G_og_d = Cu::devptr(G_og_h);
            G_cpu_res = !G_attn_shadow; // CPU 残差流 (shadow 调试走旧路径)
            if (G_cpu_res) fprintf(stderr, "ℹ️ CPU 残差流启用 (norm 单源, CUDA/NPU 对称收 xh)\n");
        }
        const int PT = Npu::PF_T; // prefill 缓冲 (仅 NPU 模式)
        G_pf_pipe = !getenv("MIMO_PF_PIPE") || atoi(getenv("MIMO_PF_PIPE")) != 0;
        G_attn_mma = !getenv("MIMO_ATTN_MMA") || atoi(getenv("MIMO_ATTN_MMA")) != 0;
        P_toks = Cu::alloc((uint64_t)PT * 4);
        P_x[0] = Cu::alloc((uint64_t)PT * D * 4);
        P_x[1] = Cu::alloc((uint64_t)PT * D * 4);
        P_xh = Cu::alloc((uint64_t)PT * D * 2);
        P_qkv = Cu::alloc((uint64_t)PT * QKV_N * 4);
        P_att = Cu::alloc((uint64_t)PT * O_K * 2);
        P_aout = Cu::alloc((uint64_t)PT * D * 4);
        P_xh2 = Cu::alloc((uint64_t)PT * D * 2);
        P_g = Cu::alloc((uint64_t)PT * FF_DENSE * 4);
        P_u = Cu::alloc((uint64_t)PT * FF_DENSE * 4);
        P_h16 = Cu::alloc((uint64_t)PT * FF_DENSE * 2);
        P_fout = Cu::alloc((uint64_t)PT * D * 4);
        P_gate = Cu::alloc((uint64_t)PT * N_EXP * 4);
        P_ynpu = Cu::alloc((uint64_t)PT * D * 4);
        P_gate_h = (float*)Cu::alloc_pinned((uint64_t)PT * N_EXP * 4);
        P_xh16_h[0] = (uint8_t*)Cu::alloc_pinned((uint64_t)PT * D * 2);
        P_xh16_h[1] = (uint8_t*)Cu::alloc_pinned((uint64_t)PT * D * 2);
        P_meta_h[0] = (uint8_t*)Cu::alloc_pinned(Npu::PF_META_B);
        P_meta_h[1] = (uint8_t*)Cu::alloc_pinned(Npu::PF_META_B);
        P_ynpu_h = (float*)Cu::alloc_pinned((uint64_t)PT * D * 4);
        if (G_kvnh > 0) { // 按维度拆 prefill 缓冲
            int vw = 128 / G_kvm;
            P_kvstg = Cu::alloc((uint64_t)PT * 2592);
            P_qpk = Cu::alloc((uint64_t)8 * (PT / 8) * 24832);
            H_kvstg = (uint8_t*)malloc((uint64_t)PT * 2592);
            H_qpk = (uint8_t*)malloc((uint64_t)8 * (PT / 8) * 24832);
            H_npo = (float*)malloc((uint64_t)(PT / 8) * 8 * vw * 16 * 4);
            H_npml = (float*)malloc((uint64_t)(PT / 8) * 256 * 4);
            H_atttail = (uint8_t*)malloc((uint64_t)PT * G_kvnh * 16 * VHD * 2);
            if (!H_kvstg || !H_qpk || !H_npo || !H_npml || !H_atttail) { fprintf(stderr, "❌ 按维度拆 prefill host 缓冲分配失败\n"); _Exit(1); }
        }
    } else {
        fprintf(stderr, "⚠️ MIMO_NPU=0, 回退盘上流式专家\n");
        G_exph = (uint8_t*)Cu::alloc_pinned(TOPK * SLOT_B);
    }
    Cu::use();
    Cu::sync();
    fprintf(stderr, "ℹ️ mimo_init 完成 (%.1fs)\n", now_s() - t0);
}

void mimo_reset() { G_pos = 0; }
int mimo_pos() { return G_pos; }

// 批量 prefill: 吃进 n 个 token (KV/位置推进), out_logits 非空时返回最后一个 token 的 logits (与 mimo_step 同义)
void mimo_prefill(const int* toks, int n, float* out_logits) {
    Cu::use();
    if (!Npu::G_npu_on) { fprintf(stderr, "❌ mimo_prefill 需要 NPU 模式\n"); _Exit(1); }
    G_pf_abl = getenv("MIMO_PF_ABL") ? atoi(getenv("MIMO_PF_ABL")) : 0;
    if (G_pos + n > G_ctx) { fprintf(stderr, "❌ 超出 KV 容量 %d (MIMO_CTX 可调)\n", G_ctx); _Exit(1); }
    if (G_kvy > 0 && G_pos + n > G_kvt0) { fprintf(stderr, "❌ split-KV 的 prefill 分摊路径未完成 (本里程碑 decode 全链), prefill 不能越过 T0=%lld; 深 ctx 性能测试用 mimo_dbg_setpos\n", (long long)G_kvt0); _Exit(1); }
    int done = 0, lastT = 0, lastbi = 0;
    while (done < n) {
        int T1 = n - done < Npu::PF_T ? n - done : Npu::PF_T;
        int T2 = G_pf_pipe ? (n - done - T1 < Npu::PF_T ? n - done - T1 : Npu::PF_T) : 0;
        prefill_pair(toks + done, T1, T2 ? toks + done + T1 : nullptr, T2);
        done += T1 + T2;
        lastT = T2 ? T2 : T1;
        lastbi = T2 ? 1 : 0;
    }
    if (G_prof_lv && G_pfprof_n) {
        fprintf(stderr, "ℹ️ pf prof(每 moe 层 ms): gpu前段 %.1f 路由 %.1f 等npu %.1f 归约 %.1f (%d 层批)\n", G_pfprof[0] / G_pfprof_n * 1e3, G_pfprof[1] / G_pfprof_n * 1e3, G_pfprof[3] / G_pfprof_n * 1e3, G_pfprof[4] / G_pfprof_n * 1e3, G_pfprof_n);
        if (Npu::G_pf_tn) fprintf(stderr, "ℹ️ pf worker(每批 ms, 芯0/芯7): 上传 %.1f/%.1f 入队 %.1f/%.1f 空poll %.1f/%.1f y回读 %.1f/%.1f\n",
            Npu::G_pf_t[0][0] / Npu::G_pf_tn * 1e3, Npu::G_pf_t[7][0] / Npu::G_pf_tn * 1e3, Npu::G_pf_t[0][1] / Npu::G_pf_tn * 1e3, Npu::G_pf_t[7][1] / Npu::G_pf_tn * 1e3,
            Npu::G_pf_t[0][2] / Npu::G_pf_tn * 1e3, Npu::G_pf_t[7][2] / Npu::G_pf_tn * 1e3, Npu::G_pf_t[0][3] / Npu::G_pf_tn * 1e3, Npu::G_pf_t[7][3] / Npu::G_pf_tn * 1e3);
    }
    if (!out_logits) { Cu::sync(); return; }
    Cu::launch(F_norm_only_pf, 1, 1, 1024, P_x[lastbi] + (uint64_t)(lastT - 1) * D * 4, G_mnorm, G_xh, D, EPS_LN);
    Cu::launch(F_gemv_q8, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::d2h(out_logits, G_logits, (uint64_t)VOCAB * 4);
}

void mimo_dbg_setpos(int pos) { G_pos = pos; } // dbg: 深 ctx 速度测量用 (KV 清零分配, 零值行的计算/访存路径与真实相同)

// 前进一个 token; out_logits 非空时计算并返回 logits (VOCAB 个 f32)
void mimo_step(int token, float* out_logits) {
    Cu::use();
    if (G_pos >= G_ctx) { fprintf(stderr, "❌ 超出 KV 容量 %d (MIMO_CTX 可调)\n", G_ctx); _Exit(1); }
    if (G_cpu_res) { step_cpu_res(token, out_logits, nullptr, nullptr, nullptr); return; }
    upload_dyn(token);
    if (Npu::G_npu_on) Npu::start_token(N_MOE, G_pos);
    Cu::launch(F_embed, 1, 1, 256, G_embed, G_dyn, G_x, D);
    CUdeviceptr pending = 0, pending_red = 0; // red = 上一 MoE 层的 NPU 归约 (pinned 零拷贝), 折进本层 add_norm
    for (int L = 0; L < N_LAYER; L++) {
        double ta = G_prof_lv ? now_s() : 0;
        CUdeviceptr norms_l = G_norms + (uint64_t)L * 2 * D * 4;
        bool anpu = Npu::G_npu_on && G_aqn > 0, onpu = Npu::G_npu_on && G_ocn > 0;
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, pending_red, norms_l, G_xh, anpu ? G_axmir_d : (CUdeviceptr)0, D, EPS_LN);
        attention(L);
        CUdeviceptr mir = Npu::G_npu_on && L >= 1 ? G_xmir_d : (CUdeviceptr)0; // xh 镜像给 CPU qx8
        CUdeviceptr aoutp = onpu && G_ocn == O_K ? (CUdeviceptr)0 : G_aout; // o 全 NPU 时 GPU partial 不存在
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, aoutp, onpu ? G_ored_d : (CUdeviceptr)0, norms_l + (uint64_t)D * 4, G_xh, mir, D, EPS_LN);
        if (G_prof_lv) { Cu::sync(); G_prof[0] += now_s() - ta; }
        ffn(L);
        pending = Npu::G_npu_on && L >= 1 ? (CUdeviceptr)0 : G_fout;
        pending_red = Npu::G_npu_on && L >= 1 ? G_red_d : (CUdeviceptr)0;
    }
    if (G_prof_lv && ++G_prof_n % 16 == 0)
        fprintf(stderr, "ℹ️ prof(每token ms): attn+norm %.1f route %.1f 等npu %.1f 归约 %.1f qkv回合 %.1f o回合 %.1f\n", G_prof[0] / G_prof_n * 1e3, G_prof[1] / G_prof_n * 1e3, G_prof[3] / G_prof_n * 1e3, G_prof[4] / G_prof_n * 1e3, G_prof[5] / G_prof_n * 1e3, G_prof[6] / G_prof_n * 1e3);
    G_pos++;
    if (!out_logits) { Cu::sync(); return; }
    Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, pending_red, G_mnorm, G_xh, (CUdeviceptr)0, D, EPS_LN);
    Cu::launch(F_gemv_q8, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::d2h(out_logits, G_logits, (uint64_t)VOCAB * 4);
}

// dbg: 每层残差回读 (resid [71][6144]: 0 = embed, 1+L = 层 L 之后), 其余与 mimo_step 等价 (KV/路由/位置都推进)
// aout/fout 非空时同时回读每层注意力输出与 FFN 输出 ([70][6144])
void mimo_step_dbg2(int token, float* resid, float* aout, float* fout) {
    Cu::use();
    if (G_cpu_res) { step_cpu_res(token, nullptr, resid, aout, fout); return; }
    upload_dyn(token);
    if (Npu::G_npu_on) Npu::start_token(N_MOE, G_pos);
    Cu::launch(F_embed, 1, 1, 256, G_embed, G_dyn, G_x, D);
    Cu::d2h(resid, G_x, D * 4);
    for (int L = 0; L < N_LAYER; L++) {
        bool npu_moe = Npu::G_npu_on && L >= 1;
        CUdeviceptr norms_l = G_norms + (uint64_t)L * 2 * D * 4;
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, (CUdeviceptr)0, (CUdeviceptr)0, norms_l, G_xh, Npu::G_npu_on && G_aqn ? G_axmir_d : (CUdeviceptr)0, D, EPS_LN);
        attention(L);
        if (Npu::G_npu_on && G_ocn) Cu::launch(G_ocn == O_K ? F_copyf : F_add, 24, 1, 256, G_aout, G_ored_d, D); // dbg 路径: NPU o partial 折进 G_aout
        if (aout) Cu::d2h(aout + (uint64_t)L * D, G_aout, D * 4);
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, G_aout, (CUdeviceptr)0, norms_l + (uint64_t)D * 4, G_xh, npu_moe ? G_xmir_d : (CUdeviceptr)0, D, EPS_LN);
        ffn(L);
        CUdeviceptr fsrc = npu_moe ? G_red_d : G_fout;
        if (fout) Cu::d2h(fout + (uint64_t)L * D, fsrc, D * 4);
        Cu::launch(F_add, 24, 1, 256, G_x, fsrc, D);
        Cu::d2h(resid + (uint64_t)(1 + L) * D, G_x, D * 4);
    }
    G_pos++;
}

void mimo_step_dbg(int token, float* resid) { mimo_step_dbg2(token, resid, nullptr, nullptr); }

void mimo_dbg_kvrow(int L, int pos, float* out) { // out [1536+1024] f32: K 行 + V 行 (反量化; SWA 层仅最近 SWA_RS 个位置有效)
    Cu::use();
    if (!IS_SWA[L] && G_kvy > 0 && Npu::kv_owner(pos) >= 0) { // split-KV 的 NPU 归属行: 从芯分片读 (每头一个 scale)
        int ow = Npu::kv_owner(pos);
        int64_t s = Npu::kv_slot(pos), gl = G_glidx[L];
        Npu::chip_bind(ow);
        Npu::Chip& ch = Npu::G_chips[ow];
        int64_t cap = ch.kv_cap;
        uint8_t kq8[KV_H * HD], vq8[KV_H * VHD];
        uint16_t ksch[KV_H], vsch[KV_H];
        for (int h = 0; h < KV_H; h++) {
            for (int f = 0; f < 6; f++)
                Npu::ck(aclrtMemcpy(kq8 + h * HD + f * 32, 32, (char*)ch.d_kvk + ((int64_t)gl * 8 + h) * cap * 192 + (s / 16) * 3072 + (s % 16) * 32 + f * 512, 32, ACL_MEMCPY_DEVICE_TO_HOST), "kvk d2h");
            Npu::ck(aclrtMemcpy(vq8 + h * VHD, VHD, (char*)ch.d_kvv + (((int64_t)gl * 8 + h) * cap + s) * 128, VHD, ACL_MEMCPY_DEVICE_TO_HOST), "kvv d2h");
            Npu::ck(aclrtMemcpy(&ksch[h], 2, (char*)ch.d_kvks + (((int64_t)gl * 8 + h) * cap + s) * 2, 2, ACL_MEMCPY_DEVICE_TO_HOST), "kvks d2h");
            Npu::ck(aclrtMemcpy(&vsch[h], 2, (char*)ch.d_kvvs + (((int64_t)gl * 8 + h) * cap + s) * 2, 2, ACL_MEMCPY_DEVICE_TO_HOST), "kvvs d2h");
        }
        for (int h = 0; h < KV_H; h++) {
            for (int j = 0; j < HD; j++) out[h * HD + j] = Npu::h2f_full(ksch[h]) * (float)(int8_t)kq8[h * HD + j];
            for (int j = 0; j < VHD; j++) out[KV_H * HD + h * VHD + j] = Npu::h2f_full(vsch[h]) * (float)(int8_t)vq8[h * VHD + j];
        }
        return;
    }
    uint64_t slot = IS_SWA[L] ? (uint64_t)(pos & (SWA_RS - 1)) : (G_kvy > 0 ? (uint64_t)Npu::kv_slot(pos) : (uint64_t)pos);
    vector<uint8_t> q(KV_H * HD + KV_H * VHD);
    vector<uint16_t> sc(KV_H * (HD + VHD) / 32);
    Cu::d2h(q.data(), G_kq + (G_kvoff[L] + slot) * KV_H * HD, KV_H * HD);
    Cu::d2h(q.data() + KV_H * HD, G_vq + (G_kvoff[L] + slot) * KV_H * VHD, KV_H * VHD);
    Cu::d2h(sc.data(), G_ks + (G_kvoff[L] + slot) * (KV_H * HD / 32) * 2, (KV_H * HD / 32) * 2);
    Cu::d2h(sc.data() + KV_H * HD / 32, G_vs + (G_kvoff[L] + slot) * (KV_H * VHD / 32) * 2, (KV_H * VHD / 32) * 2);
    for (int i = 0; i < KV_H * (HD + VHD); i++) {
        uint16_t h = sc[i >> 5];
        uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, mt = h & 0x3FF;
        uint32_t u; // fp16 d -> f32 精确 (V 的块 scale 经常落入 fp16 次正规区, 必须展开)
        if (e == 0) {
            if (!mt) u = s;
            else { // 次正规 = mt*2^-24: 规格化后指数 113-sh (⚠️ 112-sh 是 w2o_test/glm Repack::h2f 的潜伏 off-by-one, 读成一半)
                int sh = 0;
                while (!(mt & 0x400)) { mt <<= 1; sh++; }
                u = s | ((uint32_t)(113 - sh) << 23) | ((mt & 0x3FF) << 13);
            }
        } else u = s | ((e + 112) << 23) | (mt << 13);
        float d;
        memcpy(&d, &u, 4);
        out[i] = d * (float)(int8_t)q[i];
    }
}

void mimo_dbg_qlayer(int L) { G_dbgq_layer = L; } // dbg: 选择捕获 q 的层 (-1 关)
void mimo_dbg_q(float* out) { memcpy(out, G_dbgq.data(), G_dbgq.size() * 4); } // out [128*192] f32, 最近一次 decode 该层 rope 后的 q

void mimo_dbg_route(int m, int* eids, float* w) { // 最近一个 token 层 m+1 的路由
    memcpy(eids, s_route[m], TOPK * 4);
    memcpy(w, s_rw[m], TOPK * 4);
}

void mimo_dbg_kvraw(int L, int pos, uint8_t* q, uint16_t* sc) { // 原始 Q8_0 字节: q [1536+1024], sc [48+32] fp16 位型
    Cu::use();
    if (!IS_SWA[L] && G_kvy > 0 && Npu::kv_owner(pos) >= 0) { fprintf(stderr, "❌ kvraw 不支持 NPU 归属行 (格式不同, 用 kvrow)\n"); _Exit(1); }
    uint64_t slot = IS_SWA[L] ? (uint64_t)(pos & (SWA_RS - 1)) : (G_kvy > 0 ? (uint64_t)Npu::kv_slot(pos) : (uint64_t)pos);
    Cu::d2h(q, G_kq + (G_kvoff[L] + slot) * KV_H * HD, KV_H * HD);
    Cu::d2h(q + KV_H * HD, G_vq + (G_kvoff[L] + slot) * KV_H * VHD, KV_H * VHD);
    Cu::d2h(sc, G_ks + (G_kvoff[L] + slot) * (KV_H * HD / 32) * 2, (KV_H * HD / 32) * 2);
    Cu::d2h(sc + KV_H * HD / 32, G_vs + (G_kvoff[L] + slot) * (KV_H * VHD / 32) * 2, (KV_H * VHD / 32) * 2);
}

} // extern "C"
