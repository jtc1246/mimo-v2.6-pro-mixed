// MiMo V2.6 Pro 混合推理引擎 (GPU + 8x NPU: decode/prefill/采样/生成队列; MIMO_NPU=0 回退 GPU 单设备 + 专家盘上流式), extern "C" 给 python ctypes 调用
// 权重 = 自包含量化 checkpoint mimo_int2_aff_v2 (safetensors, 格式见 HF 仓库 jtc1246/mimo_v2.6_pro_mixed_huawei_2bit_cuda_q4 的 quant_format.md), 全部格式转换在加载期, 磁盘只读
// v2 布局: 顶层仅 format.json, cuda/{shared,layer_NN}.safetensors = 非专家张量, npu_experts/layer_NN.safetensors = experts.* (层00无); 张量名与编码同 v1
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "cu.h"
#include "npu.h"
#include "cache.h"
#include "wasm_sampler.h"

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
const int SWA_RS = 16384; // SWA 层 KV 环形槽数 (2 的幂; >= prefill chunk + 窗口, 否则 chunk 内晚 token 覆写早 token 窗口;
// 16384 的余量还保证前缀缓存的窗口块在 chunk 对结束后拷出时仍在槽里: 余量 16384-128 >= 最大拷出滞后 8191, 无需在缓存点处截断 chunk)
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
std::atomic<int> G_gen_cancel{0}; // 生成引擎取消标志 (mimo_prefill 的 chunk 间与 decode 每 token 检查; 直接调用时恒为 0)
const int* G_mm_pos = nullptr; // 媒体 embedding 注入 (mimo_generate 设置): prompt 内各占位 token 的绝对位置 (升序)
const float* G_mm_embd = nullptr; // 对应的 f32 行 (G_mm_n, D); 缓冲由 python 持有, prefill 结束即清 (gen_run)
int G_mm_n = 0;
float G_itemp = 1.0f; // 当前生成的 1/temperature (mimo_generate 设置, 给 k_lstat2; 直接调用时恒 1.0)
const float* G_stat_src = nullptr; // 最近一次 mimo_step/mimo_prefill 写出 logits 的缓冲 (GPU 统计量 mx/S 对应它)
float G_stat_itemp = 1.0f; // 该统计量用的 1/temperature
CUdeviceptr G_sstat = 0; // GPU 统计暂存: [0,8) S double, [8,12) mx float, [16,528) 分块 max
float* G_sstat_h = nullptr; // 统计回写的映射 pinned 16B: [0] mx, [2..3] S (double)
CUdeviceptr G_sstat_hd = 0;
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
int G_dec_fuse = 1; // MIMO_DEC_FUSE: 1=浅 ctx 融合单遍注意力 (rope+attn+mrg 三合一, S/P 全 f32) 0=老三连
int G_l2pf = 1; // MIMO_L2PF: 1=NPU 等待窗把下一层 qkv/gate 权重预取进 L2 (117MB, qkv 93.8 放得下; gemv 从 L2 跑 2.4TB/s vs DRAM 1.34) 0=关
CUevent G_pf_ev = nullptr; // 预取门: stream2 等主流 gate gemv 完成再动 (CPU 发射超前, 否则预取与本层 gemv 抢带宽且被挤出 L2)
const int DEC_FUSE_MAX = 384; // 融合路径的 key 数上限 (SWA 恒 <=128 永远走; 全注意力层超过后分段并行更快, kernel 侧 FMAX=1024 是硬上限)
int G_prof_lv = 0; // MIMO_PROF=1 相位分解 (逐相位同步, 本身拖慢)
double G_prof[8] = {}; // 相位累计秒: 0 attn+norm 1 route(含qx8/发布) 2 dense/回退专家 3 等npu 4 归约 5 lm_head
int G_prof_n = 0;
double G_pfprof[8] = {}; // prefill 相位累计秒 (与 decode 分开): 0 gpu前段 1 路由+meta 3 等npu 4 归约
int G_pfprof_n = 0; // 已累计的 (chunk, moe层) 数
CUfunction F_gemv_q4k, F_gemv_q8, F_gemv_glu, F_gemv_q4k_sk, F_repack_q8, F_quant_q8, F_gemv_f32w, F_add_norm, F_copyf, F_flag, F_add;
CUfunction F_embed, F_dq_q6k, F_rope, F_attn, F_attn_mrg, F_attn_one, F_l2pf, F_w2glu, F_w2down;
CUfunction F_gemm_q4k, F_embed_pf, F_addnorm_pf, F_norm_only_pf, F_rope_pf, F_attn_pf, F_attn_pf_mma, F_attn_dec_mma, F_f32w_pf, F_silu_mul;
CUfunction F_lstat1, F_lstat2, F_lstat_wb;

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

void attention(int L) {
    bool swa = IS_SWA[L];
    int rsm = swa ? SWA_RS - 1 : 0x7FFFFFFF; // 槽 = pos & rsm
    CUdeviceptr kq_l = G_kq + G_kvoff[L] * KV_H * HD;
    CUdeviceptr ks_l = G_ks + G_kvoff[L] * (KV_H * HD / 32) * 2;
    CUdeviceptr vq_l = G_vq + G_kvoff[L] * KV_H * VHD;
    CUdeviceptr vs_l = G_vs + G_kvoff[L] * (KV_H * VHD / 32) * 2;
    Cu::launch(F_gemv_q4k, (QKV_N + 1) / 2, 1, 64, G_qkvw + QKV_B * L, RB_D, D, QKV_N, G_xh, G_qkv);
    int alen = swa && G_pos + 1 > WIN ? WIN : G_pos + 1; // 本层 key 数
    if (G_dec_fuse && alen <= DEC_FUSE_MAX && G_dbgq_layer < 0) { // 融合单遍 (rope+attn+mrg 三合一); dbgq 走老路径
        Cu::launch(F_attn_one, N_HEAD, 1, 256, kq_l, ks_l, vq_l, vs_l, G_qkv, G_dyn, SCALE, swa ? THETA_SWA : THETA_FULL, VSCALE, swa ? WIN : 0, rsm, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, G_att16, 0);
        goto oproj;
    }
    Cu::launch(F_rope, 34, 1, 128, G_qkv, G_dyn, swa ? THETA_SWA : THETA_FULL, VSCALE, kq_l, ks_l, vq_l, vs_l, rsm, (CUdeviceptr)0, (CUdeviceptr)0);
    if (L == G_dbgq_layer) { Cu::sync(); G_dbgq.resize((uint64_t)N_HEAD * HD); Cu::d2h(G_dbgq.data(), G_qkv, (uint64_t)N_HEAD * HD * 4); }
    Cu::launch(G_dec_attn ? F_attn_dec_mma : F_attn, KV_H, 128, 128, kq_l, ks_l, vq_l, vs_l, G_qkv, G_dyn, SCALE, swa ? WIN : 0, rsm, G_po, G_pml); // 段数与 kernels.cu NSEG 一致
    Cu::launch(F_attn_mrg, N_HEAD, 1, 128, G_po, G_pml, G_dyn, swa ? WIN : 0, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, G_att16, (CUdeviceptr)0);
oproj:;
    Cu::launch(F_gemv_q4k_sk, D, 1, 128, G_ow + O_B * L, RB_O, O_K, D, G_att16, G_aout);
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
    if (G_l2pf && Npu::G_npu_on && L + 1 < N_LAYER) { // NPU 等待窗里 DRAM 空闲: 把下一层 qkv(93.8MB)+gate(9.4MB) 预取进 L2 (旁路流, 只读, 数值零影响)
        Cu::ck(cuEventRecord(G_pf_ev, Cu::G_stream), "pf_ev_rec");
        Cu::ck(cuStreamWaitEvent(Cu::G_stream2, G_pf_ev, 0), "pf_ev_wait"); // 等本层 gate gemv 完成 = 空闲窗开始
        Cu::launch2(F_l2pf, 1664, 1, 256, G_qkvw + QKV_B * (L + 1), QKV_B / 16, G_po);
        Cu::launch2(F_l2pf, 1664, 1, 256, G_gate + (uint64_t)L * N_EXP * D * 4, (uint64_t)N_EXP * D * 4 / 16, G_po);
    }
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
    G_dyn_h[3] = -1; // (原 split-KV 字段, 已删; kernels.cu 仍按 -1 = 无拆分读)
    G_dyn_h[4] = 0;
    G_dyn_h[5] = -1;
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
    if (!G_mm_n) return;
    const int* end = G_mm_pos + G_mm_n; // 媒体 embedding 覆盖本 chunk 内的占位行 (与 embed kernel 同流, 顺序安全); 连续 run 合并成一次 h2d
    for (const int* p = std::lower_bound(G_mm_pos, end, c.p0); p < end && *p < c.p0 + c.T;) {
        const int* q = p;
        while (q + 1 < end && q[1] == q[0] + 1 && q[1] < c.p0 + c.T) q++;
        Cu::ck(cuMemcpyHtoDAsync(P_x[c.bi] + (uint64_t)(*p - c.p0) * D * 4, G_mm_embd + (uint64_t)(p - G_mm_pos) * D, (uint64_t)(q - p + 1) * D * 4, Cu::G_stream), "mm h2d");
        p = q + 1;
    }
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
    Cu::launch(F_rope_pf, 34, T, 128, P_qkv, p0, swa ? THETA_SWA : THETA_FULL, VSCALE, kq_l, ks_l, vq_l, vs_l, rsm, QKV_N);
    if (G_attn_mma) { if (!(G_pf_abl & 32)) Cu::launch_sm(F_attn_pf_mma, (unsigned)((T + 7) / 8), KV_H, 256, 72704, kq_l, ks_l, vq_l, vs_l, P_qkv, p0, SCALE, swa ? WIN : 0, rsm, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, P_att, QKV_N, T, G_pf_abl); }
    else Cu::launch(F_attn_pf, KV_H, T, 128, kq_l, ks_l, vq_l, vs_l, P_qkv, p0, SCALE, swa ? WIN : 0, rsm, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, P_att, QKV_N);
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
    F_attn_pf = Cu::func("k_attn_pf");
    F_attn_pf_mma = Cu::func("k_attn_pf_mma");
    Cu::set_smem(F_attn_pf_mma, 72704); // 动态 smem (kernels.cu PFA_SMEM)
    F_attn_dec_mma = Cu::func("k_attn_dec_mma");
    F_attn_one = Cu::func("k_attn_dec_one");
    F_l2pf = Cu::func("k_l2_prefetch");
    G_dec_attn = getenv("MIMO_DEC_ATTN") ? atoi(getenv("MIMO_DEC_ATTN")) : 1;
    if (getenv("MIMO_DEC_FUSE")) G_dec_fuse = atoi(getenv("MIMO_DEC_FUSE"));
    if (getenv("MIMO_L2PF")) G_l2pf = atoi(getenv("MIMO_L2PF"));
    Cu::ck(cuEventCreate(&G_pf_ev, CU_EVENT_DISABLE_TIMING), "pf_ev_create");
    F_f32w_pf = Cu::func("k_gemv_f32w_pf");
    F_silu_mul = Cu::func("k_silu_mul");
    F_lstat1 = Cu::func("k_lstat1");
    F_lstat2 = Cu::func("k_lstat2");
    F_lstat_wb = Cu::func("k_lstat_wb");
    if (getenv("MIMO_CTX")) G_ctx = atoi(getenv("MIMO_CTX"));
    if (G_ctx < 256) G_ctx = 256;
    G_prof_lv = getenv("MIMO_PROF") ? atoi(getenv("MIMO_PROF")) : 0;
    double t0 = now_s();
    { // shared: embed q4k 原样常驻 + lm_head q6k -> f16 -> Q8_0 重排 + model.norm
        St st = st_open(G_dir + "/cuda/shared.safetensors");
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
        G_mnorm = Cu::alloc(D * 4);
        Cu::h2d(G_mnorm, nf.data(), D * 4);
        Cu::sync();
        close(st.fd);
        fprintf(stderr, "ℹ️ shared 加载完成 (embed q4k %.2fGB + lm_head Q8_0 %.2fGB, %.1fs)\n", e.second / 1e9, VOCAB * rbq8 / 1e9, now_s() - t0);
    }
    G_qkvw = Cu::alloc(QKV_B * N_LAYER);
    G_ow = Cu::alloc(O_B * N_LAYER);
    G_norms = Cu::alloc((uint64_t)N_LAYER * 2 * D * 4);
    G_sink = Cu::alloc((uint64_t)N_LAYER * N_HEAD * 4);
    G_gate = Cu::alloc((uint64_t)N_MOE * N_EXP * D * 4);
    G_bias.resize((uint64_t)N_MOE * N_EXP);
    G_eoff.resize((uint64_t)N_MOE * N_EXP * 9);
    G_lfd.resize(N_LAYER);
    double t1 = now_s();
    for (int L = 0; L < N_LAYER; L++) {
        char p[512];
        snprintf(p, sizeof(p), "%s/cuda/layer_%02d.safetensors", G_dir.c_str(), L);
        St st = st_open(p);
        G_lfd[L] = -1; // v2: 专家流式读的常驻 fd 指向 npu_experts 文件 (层0无), cuda 文件加载完即关
        auto qkv = st_ent(st, "self_attn.qkv_proj.q4k", QKV_B);
        load_dev(st.fd, qkv.first, QKV_B, G_qkvw + QKV_B * L);
        auto ow = st_ent(st, "self_attn.o_proj.q4k", O_B);
        load_dev(st.fd, ow.first, O_B, G_ow + O_B * L);
        auto n1 = st_ent(st, "input_layernorm.weight", D * 2);
        auto n2 = st_ent(st, "post_attention_layernorm.weight", D * 2);
        auto f1 = read_bf16_f32(st.fd, n1.first, D), f2 = read_bf16_f32(st.fd, n2.first, D);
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
            snprintf(p, sizeof(p), "%s/npu_experts/layer_%02d.safetensors", G_dir.c_str(), L);
            St ste = st_open(p);
            G_lfd[L] = ste.fd;
            char nm[96];
            const char* mats[3] = {"gate_proj", "up_proj", "down_proj"};
            const uint64_t lens[3] = {SEG_U2, SEG_S, SEG_B};
            const char* sufs[3] = {"u2", "s", "b"};
            for (int e = 0; e < N_EXP; e++)
                for (int mi = 0; mi < 3; mi++)
                    for (int si = 0; si < 3; si++) {
                        snprintf(nm, sizeof(nm), "experts.%d.%s.%s", e, mats[mi], sufs[si]);
                        G_eoff[(((uint64_t)m * N_EXP + e) * 3 + mi) * 3 + si] = st_ent(ste, nm, lens[si]).first;
                    }
        }
        close(st.fd); // v2: cuda 层文件加载完即关
        if (L % 10 == 0) fprintf(stderr, "\rℹ️ 层 %d/%d 加载", L, N_LAYER);
    }
    fprintf(stderr, "\rℹ️ 70 层注意力/norm/路由加载完成 (%.1fs)\n", now_s() - t1);
    uint64_t rows = 0; // KV: 全注意力层按 GPU 份额行数 (split-KV 精确公式), SWA 层 SWA_RS 槽环形 (窗口 128)
    uint64_t ngpu_rows = (uint64_t)G_ctx;
    for (int L = 0; L < N_LAYER; L++) {
        G_kvoff[L] = rows;
        rows += IS_SWA[L] ? SWA_RS : ngpu_rows;
    }
    uint64_t kvb = rows * (KV_H * (HD + VHD) + KV_H * (HD + VHD) / 32 * 2);
    fprintf(stderr, "ℹ️ KV 容量 %d tokens (Q8_0, 全注意力层全长 + SWA 层 %d 槽环形, %.1fGB)\n", G_ctx, SWA_RS, kvb / 1e9);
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
    G_sstat = Cu::alloc(528);
    G_sstat_h = (float*)Cu::alloc_pinned(16);
    G_sstat_hd = Cu::devptr(G_sstat_h);
    const char* nv = getenv("MIMO_NPU");
    if (!nv || atoi(nv) != 0) {
        memset(G_repaux + D, 0, 1024); // xu 紧凑区之后: 全 1 区 768B (m=2 行1 的散射源) + 补齐
        memset(G_repaux + D, 1, 768);
        Npu::init(G_lfd.data(), G_eoff.data());
        Npu::start_workers();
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
    int done = 0, lastT = 0, lastbi = 0;
    while (done < n) {
        if (G_gen_cancel.load()) { Cu::sync(); return; } // 引擎取消 (out_logits 不写, gen_run 不会再用)
        int T1 = n - done < Npu::PF_T ? n - done : Npu::PF_T;
        int T2 = G_pf_pipe ? (n - done - T1 < Npu::PF_T ? n - done - T1 : Npu::PF_T) : 0;
        prefill_pair(toks + done, T1, T2 ? toks + done + T1 : nullptr, T2);
        done += T1 + T2;
        lastT = T2 ? T2 : T1;
        lastbi = T2 ? 1 : 0;
        Cache::cache_crossed(G_pos); // 已算完的缓存点后台拷出写盘 (不启用时是空操作)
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
    Cu::launch(F_lstat1, 128, 1, 256, G_logits, G_sstat + 16, G_sstat); // 文本段 max + sum exp 统计 (采样快路径), 随同步 d2h 一起完成
    Cu::launch(F_lstat2, 128, 1, 256, G_logits, G_sstat + 16, G_itemp, G_sstat + 8, G_sstat);
    Cu::launch(F_lstat_wb, 1, 1, 1, G_sstat + 8, G_sstat, G_sstat_hd);
    Cu::d2h(out_logits, G_logits, (uint64_t)VOCAB * 4);
    G_stat_src = out_logits;
    G_stat_itemp = G_itemp;
}

void mimo_dbg_setpos(int pos) { G_pos = pos; } // dbg: 深 ctx 速度测量用 (KV 清零分配, 零值行的计算/访存路径与真实相同)

// 前进一个 token; out_logits 非空时计算并返回 logits (VOCAB 个 f32)
void mimo_step(int token, float* out_logits) {
    Cu::use();
    if (G_pos >= G_ctx) { fprintf(stderr, "❌ 超出 KV 容量 %d (MIMO_CTX 可调)\n", G_ctx); _Exit(1); }
    upload_dyn(token);
    if (Npu::G_npu_on) Npu::start_token(N_MOE);
    Cu::launch(F_embed, 1, 1, 256, G_embed, G_dyn, G_x, D);
    CUdeviceptr pending = 0, pending_red = 0; // red = 上一 MoE 层的 NPU 归约 (pinned 零拷贝), 折进本层 add_norm
    for (int L = 0; L < N_LAYER; L++) {
        double ta = G_prof_lv ? now_s() : 0;
        CUdeviceptr norms_l = G_norms + (uint64_t)L * 2 * D * 4;
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, pending_red, norms_l, G_xh, (CUdeviceptr)0, D, EPS_LN);
        attention(L);
        CUdeviceptr mir = Npu::G_npu_on && L >= 1 ? G_xmir_d : (CUdeviceptr)0; // xh 镜像给 CPU qx8
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, G_aout, (CUdeviceptr)0, norms_l + (uint64_t)D * 4, G_xh, mir, D, EPS_LN);
        if (G_prof_lv) { Cu::sync(); G_prof[0] += now_s() - ta; }
        ffn(L);
        pending = Npu::G_npu_on && L >= 1 ? (CUdeviceptr)0 : G_fout;
        pending_red = Npu::G_npu_on && L >= 1 ? G_red_d : (CUdeviceptr)0;
    }
    if (G_prof_lv && ++G_prof_n % 16 == 0)
        fprintf(stderr, "ℹ️ prof(每token ms): attn+norm %.1f route %.1f 等npu %.1f 归约 %.1f\n", G_prof[0] / G_prof_n * 1e3, G_prof[1] / G_prof_n * 1e3, G_prof[3] / G_prof_n * 1e3, G_prof[4] / G_prof_n * 1e3);
    G_pos++;
    bool pf0 = G_l2pf && Npu::G_npu_on; // token 尾预取下一 token 的层0 qkv (lm_head/采样期间 DRAM 空闲)
    if (!out_logits) {
        Cu::sync();
        if (pf0) Cu::launch2(F_l2pf, 1664, 1, 256, G_qkvw, QKV_B / 16, G_po);
        return;
    }
    Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, pending_red, G_mnorm, G_xh, (CUdeviceptr)0, D, EPS_LN);
    Cu::launch(F_gemv_q8, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::launch(F_lstat1, 128, 1, 256, G_logits, G_sstat + 16, G_sstat); // 统计, 同 mimo_prefill
    Cu::launch(F_lstat2, 128, 1, 256, G_logits, G_sstat + 16, G_itemp, G_sstat + 8, G_sstat);
    Cu::launch(F_lstat_wb, 1, 1, 1, G_sstat + 8, G_sstat, G_sstat_hd);
    Cu::d2h(out_logits, G_logits, (uint64_t)VOCAB * 4);
    G_stat_src = out_logits;
    G_stat_itemp = G_itemp;
    if (pf0) Cu::launch2(F_l2pf, 1664, 1, 256, G_qkvw, QKV_B / 16, G_po);
}

// dbg: 每层残差回读 (resid [71][6144]: 0 = embed, 1+L = 层 L 之后), 其余与 mimo_step 等价 (KV/路由/位置都推进)
// aout/fout 非空时同时回读每层注意力输出与 FFN 输出 ([70][6144])
void mimo_step_dbg2(int token, float* resid, float* aout, float* fout) {
    Cu::use();
    upload_dyn(token);
    if (Npu::G_npu_on) Npu::start_token(N_MOE);
    Cu::launch(F_embed, 1, 1, 256, G_embed, G_dyn, G_x, D);
    Cu::d2h(resid, G_x, D * 4);
    for (int L = 0; L < N_LAYER; L++) {
        bool npu_moe = Npu::G_npu_on && L >= 1;
        CUdeviceptr norms_l = G_norms + (uint64_t)L * 2 * D * 4;
        Cu::launch(F_add_norm, 1, 1, 1024, G_x, (CUdeviceptr)0, (CUdeviceptr)0, norms_l, G_xh, (CUdeviceptr)0, D, EPS_LN);
        attention(L);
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
    uint64_t slot = IS_SWA[L] ? (uint64_t)(pos & (SWA_RS - 1)) : (uint64_t)pos;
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
    uint64_t slot = IS_SWA[L] ? (uint64_t)(pos & (SWA_RS - 1)) : (uint64_t)pos;
    Cu::d2h(q, G_kq + (G_kvoff[L] + slot) * KV_H * HD, KV_H * HD);
    Cu::d2h(q + KV_H * HD, G_vq + (G_kvoff[L] + slot) * KV_H * VHD, KV_H * VHD);
    Cu::d2h(sc, G_ks + (G_kvoff[L] + slot) * (KV_H * HD / 32) * 2, (KV_H * HD / 32) * 2);
    Cu::d2h(sc + KV_H * HD / 32, G_vs + (G_kvoff[L] + slot) * (KV_H * VHD / 32) * 2, (KV_H * VHD / 32) * 2);
}

} // extern "C"

// ==== 采样 (结构与 glm5.3-mixed 相同, 全 host 实现) ====
namespace {

const int N_TEXT = 151643; // 普通文本 token [0, N_TEXT); 之后是控制 token (added tokens 到 151674, 再往后是 lm_head 补齐, 不可采样)
const int TOK_THINK = 151667, TOK_THINK_END = 151668; // <think> </think>
const int TOK_TC = 151657, TOK_TCE = 151658; // <tool_call> </tool_call> (函数调用的边界; 块内的 <function=/<parameter= 是普通文本)
const int EOS0 = 151643, EOS1 = 151645, EOS2 = 151672; // 官方 generation_config eos: <|endoftext|> <|im_end|> <|mimo_audio_eod|>
uint64_t G_rng = 0x853c49e6748fea9bULL; // 采样 RNG (splitmix64, 与 glm/qwen 相同)
vector<float> G_swork; // 采样工作区 (logits 副本), 以下都是一次性分配
vector<int> G_sidx;
vector<uint8_t> G_sseen;
vector<double> G_sprob; // 按 token id 存的未归一化概率
vector<int> G_scand; // 快路径候选 / 扫描缓冲
vector<double> G_spfx; // 抽样前缀和

uint64_t rng_next() { // splitmix64
    uint64_t z = (G_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// 降序候选上完成 top_p / min_p / 抽样: 保留首次累计达到 top_p 的最小前缀 (越过边界的那个也保留),
// min_p 截掉 < min_p * 最大概率的后缀 (至少留 1 个), 然后前缀和 + 总量内随机数 + 二分查找
int pick_sorted(const int* cand, int n, const double* e, double norm, float top_p, float min_p) {
    int keep = n;
    if (top_p < 1.0f) {
        double cum = 0;
        for (int i = 0; i < n; i++) {
            cum += e[cand[i]] / norm;
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (min_p > 0)
        while (keep > 1 && e[cand[keep - 1]] < min_p * e[cand[0]]) keep--;
    double* ps = G_spfx.data();
    double acc = 0;
    for (int i = 0; i < keep; i++) {
        acc += e[cand[i]];
        ps[i] = acc;
    }
    double r = (rng_next() >> 11) * 0x1p-53 * acc; // [0, acc) 均匀
    int k = (int)(std::upper_bound(ps, ps + keep, r) - ps);
    return cand[k < keep ? k : keep - 1];
}

} // namespace

extern "C" {

void mimo_seed(uint64_t seed) { G_rng = seed; }
int mimo_ctx() { return G_ctx; }

// 采样: 可采样集合 = (allow_text 时) 普通文本 [0, 151643) + spec 里的 ns 个特殊 token (调用方按思考状态给出)
// 过滤语义与顺序按 HF transformers: presence_penalty (OpenAI 语义) -> temperature -> top_k -> top_p -> min_p, 归一化后抽样
// 快路径 (默认参数形态): 一遍扫描拿 top-64 候选 (阈值过滤 + 延迟压缩); 统计量 (文本段 max + exp 总和) 两个来源 —
// 引擎刚算完的 logits 且 itemp 一致时用 GPU 统计 (k_lstat*, 随 decode 顺带算好, ~0.1ms, glm 同款, 与全量路径有 ulp 级差异),
// 否则 host 第二遍 exp 求和 (~0.6ms, 与全量路径同一 double 求和顺序, 逐位一致)。候选质量 >= top_p * 总量时 top_p 边界必在候选内; 不成立或非默认参数形态走全量路径 (全排序, 语义基准)
int mimo_sample_spec(const float* logits, float temperature, int top_k, float top_p, float min_p, float presence_penalty, const int* hist, int n_hist, const int* spec, int ns, int allow_text) {
    const int TOPC = 64, CBUF = 4096;
    if (G_swork.empty()) {
        G_swork.resize(VOCAB);
        G_sidx.resize(VOCAB);
        G_sseen.assign(VOCAB, 0);
        G_sprob.resize(VOCAB);
        G_scand.resize(VOCAB);
        G_spfx.resize(VOCAB);
    }
    if (temperature <= 0 && presence_penalty == 0) { // 贪心 (并列取 id 小的)
        int best = allow_text ? 0 : spec[0];
        if (allow_text)
            for (int i = 1; i < N_TEXT; i++)
                if (logits[i] > logits[best]) best = i;
        for (int j = 0; j < ns; j++)
            if (logits[spec[j]] > logits[best]) best = spec[j];
        return best;
    }
    double* e = G_sprob.data();
    int* cand = G_scand.data();
    if (allow_text && temperature > 0 && presence_penalty == 0 && top_p < 1.0f && top_k <= TOPC) {
        bool gpu = logits == G_stat_src && 1.0f / temperature == G_stat_itemp; // itemp 算式与 mimo_generate 完全一致, 否则比不中
        double itemp = 1.0 / temperature;
        float mx = logits[0];
        int nb = 0;
        float thr = -1e30f;
        for (int i = 0; i < N_TEXT; i++) { // top-64 扫描: 比当前第 64 名大才收集, 攒满 CBUF 压缩一次; 顺带拿 max (gpu 分支其实用不上, 但扫描本来就要读一遍)
            if (logits[i] > mx) mx = logits[i];
            if (logits[i] <= thr) continue;
            cand[nb++] = i;
            if (nb < CBUF) continue;
            std::nth_element(cand, cand + TOPC - 1, cand + nb, [&](int a, int b) { return logits[a] > logits[b]; });
            thr = logits[cand[TOPC - 1]];
            nb = TOPC;
        }
        if (nb > TOPC) {
            std::nth_element(cand, cand + TOPC - 1, cand + nb, [&](int a, int b) { return logits[a] > logits[b]; });
            nb = TOPC;
        }
        float mxt = gpu ? G_sstat_h[0] : mx; // 文本段 max (两个来源数值相同)
        mx = mxt;
        for (int j = 0; j < ns; j++)
            if (logits[spec[j]] > mx) mx = logits[spec[j]];
        double S;
        if (gpu) { // GPU 统计量 (k_lstat_wb 写的映射 pinned): 文本段总和换到全局 max 基准
            double St;
            memcpy(&St, G_sstat_h + 2, 8);
            S = St * std::exp((double)(mxt - mx) * itemp);
        } else { // host 总量: 与全量路径同一顺序的 double 逐项求和 (文本升序 + spec), 逐位一致
            S = 0;
            for (int i = 0; i < N_TEXT; i++) S += std::exp((double)(logits[i] - mx) / temperature);
        }
        for (int j = 0; j < ns; j++) {
            cand[nb++] = spec[j];
            S += gpu ? std::exp((double)(logits[spec[j]] - mx) * itemp) : std::exp((double)(logits[spec[j]] - mx) / temperature);
        }
        double sc = 0;
        for (int i = 0; i < nb; i++) {
            e[cand[i]] = gpu ? std::exp((double)(logits[cand[i]] - mx) * itemp) : std::exp((double)(logits[cand[i]] - mx) / temperature);
            sc += e[cand[i]];
        }
        std::sort(cand, cand + nb, [&](int a, int b) { return e[a] > e[b]; });
        if (top_k > 0) { // top_k <= 64 必然被候选覆盖, 截断后在截断集合内归一化 (HF 语义), 天然精确
            if (top_k < nb) nb = top_k;
            double norm = 0;
            for (int i = 0; i < nb; i++) norm += e[cand[i]];
            return pick_sorted(cand, nb, e, norm, top_p, min_p);
        }
        if (sc >= top_p * S) return pick_sorted(cand, nb, e, S, top_p, min_p);
        // 候选质量不够, 掉到全量路径
    }
    // 全量路径: 拷贝 + 惩罚 + 全排序 (非默认参数形态 / 候选不够时)
    float* l = G_swork.data();
    memcpy(l, logits, (uint64_t)VOCAB * sizeof(float));
    if (presence_penalty != 0 && hist) { // 出现过的 token 一次性减 presence_penalty
        for (int i = 0; i < n_hist; i++) {
            int t = hist[i];
            if (t < 0 || t >= VOCAB || G_sseen[t]) continue;
            G_sseen[t] = 1;
            l[t] -= presence_penalty;
        }
        for (int i = 0; i < n_hist; i++)
            if (hist[i] >= 0 && hist[i] < VOCAB) G_sseen[hist[i]] = 0;
    }
    int* idx = G_sidx.data();
    int m = 0;
    if (allow_text)
        for (int i = 0; i < N_TEXT; i++) idx[m++] = i;
    for (int j = 0; j < ns; j++) idx[m++] = spec[j];
    if (temperature <= 0) return *std::max_element(idx, idx + m, [&](int a, int b) { return l[a] < l[b]; }); // 带惩罚的贪心, 相同取 id 小的
    if (top_k > 0 && top_k < m) { // top_k 截断 (HF 顺序: 在 top_p 之前)
        std::nth_element(idx, idx + top_k, idx + m, [&](int a, int b) { return l[a] > l[b]; });
        m = top_k;
    }
    float mx = l[idx[0]];
    for (int i = 1; i < m; i++)
        if (l[idx[i]] > mx) mx = l[idx[i]];
    double sum = 0;
    for (int i = 0; i < m; i++) {
        e[idx[i]] = std::exp((double)(l[idx[i]] - mx) / temperature);
        sum += e[idx[i]];
    }
    std::sort(idx, idx + m, [&](int a, int b) { return e[a] > e[b]; });
    return pick_sorted(idx, m, e, sum, top_p, min_p);
}

int mimo_sample(const float* logits, float temperature, int top_k, float top_p, float min_p, float presence_penalty, const int* hist, int n_hist, int phase) {
    // 兼容入口: phase 0 正文 (文本 + 三个结束 token), 1 思考前 (只允许 <think>), 2 思考中 (文本 + </think>, 不能直接结束)
    int spec[3], ns = 0, allow_text = 1;
    if (phase == 1) { spec[ns++] = TOK_THINK; allow_text = 0; }
    else if (phase == 2) spec[ns++] = TOK_THINK_END;
    else {
        spec[ns++] = EOS0;
        spec[ns++] = EOS1;
        spec[ns++] = EOS2;
    }
    return mimo_sample_spec(logits, temperature, top_k, top_p, min_p, presence_penalty, hist, n_hist, spec, ns, allow_text);
}

} // extern "C"

// ==== 生成引擎 (与 glm5.3-mixed 的队列结构相同, 单序列; 磁盘前缀缓存见 cache.h, 自定义采样见 wasm_sampler.h): mimo_generate 把任务交给常驻生成线程 (prefill + decode + 采样),
// token 写进队列, 每 token 无 python 调用; mimo_next 阻塞取一批 (返回 0 = 生成结束且队列已取完); mimo_cancel 取消 ====
namespace {

std::thread G_gen_th; // 常驻生成线程 (首次 mimo_generate 启动, 之后一直循环等任务)
std::mutex G_gq_mu;
std::condition_variable G_gq_cv;
vector<int> G_gq; // 生成 token 队列 (单调追加, G_gq_rd 是读指针, 每次生成开始时清空)
size_t G_gq_rd = 0;
bool G_gen_done = true;
bool G_gen_job = false; // 有待运行的生成任务 (参数在 G_ga / G_gen_toks)
struct { float temperature, top_p, min_p, presence_penalty; int top_k, think, tools, max_new; } G_ga; // think: 0 正文 1 思考前 2 思考中; tools: 允许函数调用
vector<int> G_gen_toks; // 本次生成的 prompt
vector<int> G_gen_out; // 本次生成的输出 (presence_penalty 的 hist)
vector<float> G_gen_lg; // 生成线程的 logits 缓冲
int G_gen_ncp = 0; // 本次生成的缓存点数 (0 = 不用缓存)
vector<int> G_gen_cpos; // 缓存点位置
vector<uint8_t> G_gen_chash, G_gen_ckey; // 各 n*32
char G_gen_err[768] = {}; // 自定义采样出错时的原因 (生成结束后 mimo_gen_error 给 python)
vector<uint8_t> G_gen_wasm, G_gen_cdata; // 自定义采样模块与 custom_data (mimo_generate 里拷贝; wasm 空 = 内置采样)
bool G_wasm_loaded = false; // 上一个实例还在 (下个请求不用自定义采样时卸载)
vector<float> G_bw_lg; // 回退模式: 最近 backward_max_steps + 1 个位置的 logits, 第 p 个位置 (已算 p 个 token 之后的 logits) 在 [p % 项数], 按需扩大

int wasm_check(bool ok, int tok, const int* spec, int ns, int allow_text) { // 自定义采样的结果: 出错或返回值不在当前可采样集合 (与内置采样相同, 含思考与工具调用状态机) 时返回 -1, 原因写在 G_gen_err
    if (!ok) {
        snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::error());
        return -1;
    }
    if (tok >= 0 && tok < N_TEXT && allow_text) return tok;
    for (int j = 0; j < ns; j++)
        if (tok == spec[j]) return tok;
    char lst[64];
    int o = 0;
    for (int j = 0; j < ns; j++) o += snprintf(lst + o, sizeof(lst) - o, "%s%d", j ? " / " : "", spec[j]);
    snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回了不允许的 token %d (当前位置只允许%s特殊 token %s)", tok, allow_text ? "普通文本 [0, 151643) 和" : "", lst);
    return -1;
}

void gen_run() { // 一次完整生成 (gen_loop 每个任务调一次); 每次都是全新对话
    G_pos = 0;
    if (G_gen_lg.empty()) G_gen_lg.resize(VOCAB);
    bool wasm = !G_gen_wasm.empty();
    if (wasm) { // 自定义采样: 新实例 + sampler_init; 失败则不 prefill, 本请求没有任何 token
        G_wasm_loaded = true;
        if (!WasmSampler::load(G_gen_wasm.data(), (uint32_t)G_gen_wasm.size(), G_gen_cdata.data(), G_gen_cdata.size(), G_ga.think, G_ga.tools != 0, G_ga.max_new)) {
            snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::error());
            return;
        }
    } else if (G_wasm_loaded) { // 本请求不用自定义采样: 卸载上一个请求的实例
        WasmSampler::unload();
        G_wasm_loaded = false;
    }
    G_pos = Cache::cache_begin(G_gen_toks.data(), (int)G_gen_toks.size(), G_gen_ncp, G_gen_cpos.data(), G_gen_chash.data(), G_gen_ckey.data()); // 命中的前缀直接从盘加载
    mimo_prefill(G_gen_toks.data() + G_pos, (int)G_gen_toks.size() - G_pos, G_gen_lg.data());
    Cache::cache_pf_done(G_pos); // 输入点全部写完才开始生成 (取消时只收尾已算完的)
    G_mm_n = 0; // 媒体注入只发生在 prefill; python 的缓冲之后可能失效, 立即清
    G_gen_out.clear();
    // 回退模式: sample 返回 -n 表示撤回最近 n 个 token; G_gen_out 是当前全部 token (含还可能被回退的), 只有前 committed 个 (已确认) 进队列给 python;
    // 确认条件: 之后已有超过 bw_max 个 token, 或其后 (含自身) 有使状态 (phase) 变化的 token, 或生成结束; 输出 KV 也只写已确认的部分. 非回退模式每个 token 立即确认
    bool back = wasm && (UserAction::G_chan[0].flags.load() & UserAction::F_BACK);
    int bw_max = back ? UserAction::G_chan[0].bw_max : 0, ring = bw_max + 1; // backward_max_steps (python 已检查 1 ~ 100) / logits 环的项数
    int base = G_pos, committed = 0; // base: 第一个输出 token 的位置
    auto publish = [&](int upto) { // 确认到 upto 个 token, 新确认的入队
        if (upto <= committed) return;
        {
            std::lock_guard<std::mutex> lk(G_gq_mu);
            for (int j = committed; j < upto; j++) G_gq.push_back(G_gen_out[j]);
        }
        committed = upto;
        G_gq_cv.notify_all();
    };
    if (back) {
        if (G_bw_lg.size() < (size_t)ring * VOCAB) G_bw_lg.resize((size_t)ring * VOCAB);
        memcpy(G_bw_lg.data() + (size_t)(G_pos % ring) * VOCAB, G_gen_lg.data(), (size_t)VOCAB * 4);
    }
    int phase = G_ga.think; // 思考/工具状态机: 0 正文, 1 思考前, 2 思考中, 3 调用块内, 4 刚出 </tool_call>; 使 phase 变化的 token 不可回退
    while ((int)G_gen_out.size() < G_ga.max_new && !G_gen_cancel.load()) {
        int spec[4], ns = 0, allow_text = 1; // 当前位置的可采样集合 (状态机): 边界结构是硬保证 (块内 XML 是普通文本, 解析端 best-effort)
        if (phase == 1) { spec[ns++] = TOK_THINK; allow_text = 0; } // 思考模式第一个 token 固定 <think> (与模板历史轮次的还原逐 token 对应)
        else if (phase == 2) spec[ns++] = TOK_THINK_END; // 思考中不能直接结束
        else if (phase == 3) spec[ns++] = TOK_TCE; // 调用块内: 文本直到 </tool_call>, 不能结束
        else if (phase == 4) { spec[ns++] = TOK_TC; spec[ns++] = EOS1; allow_text = 0; } // 刚出 </tool_call>: 下一个调用或 <|im_end|> 二选一 (紧凑格式, 调用间无分隔)
        else {
            spec[ns++] = EOS0;
            spec[ns++] = EOS1;
            spec[ns++] = EOS2;
            if (G_ga.tools) spec[ns++] = TOK_TC; // 正文里随时可发起调用 (模板里正文与第一个调用之间没有分隔)
        }
        int t;
        if (!wasm) t = mimo_sample_spec(G_gen_lg.data(), G_ga.temperature, G_ga.top_k, G_ga.top_p, G_ga.min_p, G_ga.presence_penalty, G_gen_out.data(), (int)G_gen_out.size(), spec, ns, allow_text);
        else { // 自定义采样 (f32 logits 交给 wasm 的 sample)
            int tok = -1;
            bool ok = WasmSampler::sample(G_gen_lg.data(), tok); // 先算完再传参 (实参求值顺序不定, 不能嵌在调用里)
            if (ok && tok < 0) { // 回退: 撤回最近 -tok 个 token (KV 按位置覆盖, 只需退回位置, SWA 环形槽同理), 换回该位置的 logits 立即再采样一次
                long long bw = -(long long)tok;
                int avail = (int)G_gen_out.size() - committed;
                if (!back || bw > bw_max || bw > avail) {
                    if (!back) snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回了负数 %d (回退), 但本请求没有开启 sample_options.enable_backward", tok);
                    else if (bw > bw_max) snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回 %d: 回退 %lld 个超过 backward_max_steps (%d)", tok, bw, bw_max);
                    else snprintf(G_gen_err, sizeof(G_gen_err), "sample 返回 %d: 回退 %lld 个超过当前可回退的 %d 个 (已生成 %d, 已确认 %d)", tok, bw, avail, (int)G_gen_out.size(), committed);
                    break;
                }
                G_gen_out.resize(G_gen_out.size() - bw);
                G_pos -= (int)bw;
                memcpy(G_gen_lg.data(), G_bw_lg.data() + (size_t)(G_pos % ring) * VOCAB, (size_t)VOCAB * 4);
                if (WasmSampler::pending_error()) { // 本次调用的输出超额被截断, 到此以出错结束
                    snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::pending_error());
                    break;
                }
                continue;
            }
            t = wasm_check(ok, tok, spec, ns, allow_text);
            if (t < 0) break; // 出错: 原因已在 G_gen_err, 本请求到此结束 (已输出的 token 保留, 缓存照常收尾)
        }
        int phase0 = phase;
        if (phase == 1) phase = 2;
        else if (phase == 2 && t == TOK_THINK_END) phase = 0;
        else if (phase == 3 && t == TOK_TCE) phase = 4;
        else if (t == TOK_TC) phase = 3; // 正文 (tools 时) / 刚出 </tool_call> 两种状态可进调用块
        G_gen_out.push_back(t);
        int k = (int)G_gen_out.size();
        publish(!back || phase != phase0 ? k : k - bw_max); // 使状态变化的 token 不能回退: 它及之前的全部确认
        if (wasm && WasmSampler::pending_error()) { // 本 token 的输出超额被截断: token 已照常入队, 到此以出错结束
            snprintf(G_gen_err, sizeof(G_gen_err), "%s", WasmSampler::pending_error());
            break;
        }
        if (t == EOS0 || t == EOS1 || t == EOS2) break; // 结束 token (只在 phase 0 可采样)
        mimo_step(t, G_gen_lg.data());
        if (back) memcpy(G_bw_lg.data() + (size_t)(G_pos % ring) * VOCAB, G_gen_lg.data(), (size_t)VOCAB * 4);
        Cache::cache_out_flush(std::min(G_pos, base + committed), false); // 输出 KV 定期后台追加 (回退模式只写已确认的位置, 见 cache.h 文件头)
    }
    publish((int)G_gen_out.size()); // 生成结束 (含出错 / 取消): 剩下的全部确认
    Cache::cache_finish(G_gen_out.data(), (int)G_gen_out.size(), G_pos); // 写输出缓存点并等全部写完, 之后才报结束
    if (Npu::G_npu_on) Npu::workers_run(false); // 请求结束: NPU worker 停靠, 空闲不烧 CPU
}

void gen_loop() { // 常驻生成线程: 每个任务 = 一次完整生成
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(G_gq_mu);
            G_gq_cv.wait(lk, [] { return G_gen_job; });
            G_gen_job = false;
        }
        gen_run();
        std::lock_guard<std::mutex> lk(G_gq_mu);
        G_gen_done = true;
        G_gq_cv.notify_all();
    }
}

} // namespace

extern "C" {

void mimo_generate(const int* toks, int n, float temperature, int top_k, float top_p, float min_p, float presence_penalty, uint64_t seed, int think, int tools, int max_new,
                   const int* mm_pos, const float* mm_embd, int mm_n, int n_cp, const int* cp_pos, const uint8_t* cp_hash, const uint8_t* cp_key,
                   const uint8_t* wasm, int n_wasm, const uint8_t* cdata, uint64_t n_cdata) {
    // think: 0 正文模式 (不思考 / 正文续写), 1 思考模式从头 (先出 <think>), 2 思考中续写; 结束 token / 思考规则和采样都在 C++ 里
    // tools: 允许函数调用 (思考结束后可采样 <tool_call>, 之后按状态机约束边界 token)
    // mm_pos/mm_embd: 媒体占位 token 的绝对位置 (升序) 与 f32 embedding 行 (mm_n, D), prefill 时覆盖 embed 查表结果;
    // 两个缓冲不拷贝 (可能很大), 调用方 (mimo.py generate) 必须持有到生成结束; 不用传 0/空
    // n_cp 等是前缀缓存点 plan (mimo.py cache_plan), 不用缓存传 0/空
    // wasm: 自定义采样模块 (n_wasm 字节, 0 表示用内置采样, 此时采样参数和 seed 不起作用), cdata: 交给 sampler_init 的 custom_data; 加载或采样失败时结束生成, 原因见 mimo_gen_error
    {
        std::unique_lock<std::mutex> lk(G_gq_mu);
        G_gq_cv.wait(lk, [] { return G_gen_done; }); // 等上一次完全退出 (正常结束, 或取消后收尾), 不会久等
        G_rng = seed;
        G_gen_cancel.store(0);
        if (UserAction::closed(0)) G_gen_cancel.store(1); // 用户交互的请求在绑定之后、这里之前已取消
        G_itemp = temperature > 0 ? 1.0f / temperature : 0.0f;
        G_gen_toks.assign(toks, toks + n);
        G_mm_pos = mm_pos;
        G_mm_embd = mm_embd;
        G_mm_n = mm_n;
        G_ga = {temperature, top_p, min_p, presence_penalty, top_k, think, tools, max_new};
        G_gen_ncp = n_cp;
        if (n_cp > 0) {
            G_gen_cpos.assign(cp_pos, cp_pos + n_cp);
            G_gen_chash.assign(cp_hash, cp_hash + (size_t)n_cp * 32);
            G_gen_ckey.assign(cp_key, cp_key + (size_t)n_cp * 32);
        }
        G_gen_err[0] = 0;
        G_gen_wasm.assign(wasm, wasm + (n_wasm > 0 ? n_wasm : 0)); // python 的缓冲只在本调用内有效, 这里拷贝
        G_gen_cdata.assign(cdata, cdata + (n_wasm > 0 ? n_cdata : 0));
        G_gq.clear();
        G_gq_rd = 0;
        G_gen_done = false;
        G_gen_job = true;
    }
    G_gq_cv.notify_all();
    if (!G_gen_th.joinable()) G_gen_th = std::thread(gen_loop); // 首次启动常驻线程
}

int mimo_next(int* buf, int cap) {
    std::unique_lock<std::mutex> lk(G_gq_mu);
    G_gq_cv.wait(lk, [] { return G_gq_rd < G_gq.size() || G_gen_done; });
    int m = 0;
    while (m < cap && G_gq_rd < G_gq.size()) buf[m++] = G_gq[G_gq_rd++];
    return m; // 0 = 生成结束
}

void mimo_ua_close(int s) { // 用户交互的请求取消 (websocket / openai 连接关闭; 只对已绑定的通道): 阻塞中的 get_user_action / 睡眠抛异常, 正在执行的 wasm 被打断, 生成停止
    if (!UserAction::close(s)) return;
    G_gen_cancel.store(1);
    WasmSampler::interrupt();
}

void mimo_cancel() {
    G_gen_cancel.store(1);
    mimo_ua_close(0); // 用户交互模式下生成可能阻塞在 get_user_action, 一起唤醒, 否则 python 排空队列时会一直等
}

// 用户交互通道 (实现见 wasm_sampler.h 的 UserAction), 给 python 的 user_action.py 用; s 是槽 (本引擎只有 0)
void mimo_ua_bind(int s, uint32_t f, int bw_max) { UserAction::bind(s, f, bw_max); } // mimo_generate 之前
void mimo_ua_unbind(int s) { UserAction::unbind(s); } // 生成完全结束之后
void mimo_ua_conn(int s) { UserAction::G_chan[s].flags.fetch_or(UserAction::F_CONN); }
uint32_t mimo_ua_wait(int s, uint32_t last) { return UserAction::wait(s, last); }
uint32_t mimo_ua_req(int s, uint64_t* o) { return UserAction::req(s, o); }
int mimo_ua_cas(int s, uint32_t a, uint32_t b) { return UserAction::cas(s, a, b); }
void mimo_ua_done(int s, int64_t ret, uint64_t size) { UserAction::done(s, ret, size); }
uint32_t mimo_ua_owait(int s, uint32_t last) { return UserAction::owait(s, last); } // 回退模式: 等新的自定义输出发布
int64_t mimo_ua_out(int s, int idx, uint8_t* dst) { return UserAction::G_chan[s].ld.load() ? WasmSampler::out_get((uint32_t)idx, dst) : -1; } // 第 idx 次调用的自定义输出, 同 mimo_wasm_out (统一带槽参数); 本次的 wasm 还没加载时 -1

const char* mimo_gen_error() { return G_gen_err; } // 生成结束 (mimo_next 返回 0) 之后: 非空表示出错 (自定义采样), 内容是原因

int64_t mimo_wasm_out(int idx, uint8_t* dst) { // 自定义采样的输出: 第 idx 次调用 (0 是 sampler_init, i+1 是第 i 个 token), 返回字节数并拷到 dst (容量至少 4MB); 还没产生返回 -1
    return WasmSampler::out_get((uint32_t)idx, dst);
}

void mimo_cache_init(const char* dir) { // mimo_init 之后调用; 模型标识 = 权重目录名 + shared 权重字节数 (换权重/量化需要换缓存目录)
    char tag[320];
    struct stat st = {};
    stat((G_dir + "/cuda/shared.safetensors").c_str(), &st);
    string base = G_dir.substr(G_dir.find_last_of('/') + 1);
    snprintf(tag, sizeof(tag), "mimo-v26-mixed %s shared=%lld kv=q8_0 v1", base.c_str(), (long long)st.st_size);
    Cache::cache_init(dir, tag, G_kq, G_ks, G_vq, G_vs, G_kvoff, IS_SWA, N_LAYER, WIN, SWA_RS, KV_H * HD, (KV_H * HD / 32) * 2, KV_H * VHD, (KV_H * VHD / 32) * 2);
}

void mimo_cache_stats(int* out) { Cache::cache_stats(out); } // [命中 token, 输入写入 token, 输出写入 token]

} // extern "C"
