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
const int SWA_RS = 2048; // SWA 层 KV 环形槽数 (2 的幂; > 窗口, 预留 prefill chunk 余量)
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
int G_prof_lv = 0; // MIMO_PROF=1 相位分解 (逐相位同步, 本身拖慢)
double G_prof[8] = {}; // 相位累计秒: 0 attn+norm 1 route(含qx8/发布) 2 dense/回退专家 3 等npu 4 归约 5 lm_head
int G_prof_n = 0;
CUfunction F_gemv_q4k, F_gemv_q8, F_gemv_glu, F_gemv_q4k_sk, F_repack_q8, F_quant_q8, F_gemv_f32w, F_add_norm, F_copyf, F_flag, F_add;
CUfunction F_embed, F_dq_q6k, F_rope, F_attn, F_attn_mrg, F_w2glu, F_w2down;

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

// 自旋等层 m 的 gate 分数 -> CPU sigmoid + bias top8 + norm_topk (官方 MiMoV2MoEGate 语义, n_group=1) -> NPU 发布
void route_layer(int m) {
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
        Npu::publish(m, s_route[m], s_rw[m], G_repaux);
    }
}

void attention(int L) {
    bool swa = IS_SWA[L];
    int rsm = swa ? SWA_RS - 1 : 0x7FFFFFFF; // 槽 = pos & rsm
    CUdeviceptr kq_l = G_kq + G_kvoff[L] * KV_H * HD;
    CUdeviceptr ks_l = G_ks + G_kvoff[L] * (KV_H * HD / 32) * 2;
    CUdeviceptr vq_l = G_vq + G_kvoff[L] * KV_H * VHD;
    CUdeviceptr vs_l = G_vs + G_kvoff[L] * (KV_H * VHD / 32) * 2;
    Cu::launch(F_gemv_q4k, (QKV_N + 1) / 2, 1, 64, G_qkvw + QKV_B * L, RB_D, D, QKV_N, G_xh, G_qkv);
    Cu::launch(F_rope, 34, 1, 128, G_qkv, G_dyn, swa ? THETA_SWA : THETA_FULL, VSCALE, kq_l, ks_l, vq_l, vs_l, rsm);
    Cu::launch(F_attn, KV_H, 16, 128, kq_l, ks_l, vq_l, vs_l, G_qkv, G_dyn, SCALE, swa ? WIN : 0, rsm, G_po, G_pml);
    Cu::launch(F_attn_mrg, N_HEAD, 1, 128, G_po, G_pml, G_dyn, swa ? WIN : 0, swa ? G_sink + (uint64_t)L * N_HEAD * 4 : (CUdeviceptr)0, G_att16);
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
    double t1 = G_prof_lv ? now_s() : 0;
    route_layer(m); // 自旋分数 -> top8 -> NPU 发布 (回退模式只算路由)
    double t2 = G_prof_lv ? now_s() : 0;
    if (G_prof_lv) G_prof[1] += t2 - t1;
    if (Npu::G_npu_on) { // 等 worker 收齐 NCHIP 份 partial, AVX 归约进 G_red (pinned, 下一层 add_norm 零拷贝折入)
        Npu::wait_layer(m);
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
    Cu::h2d(G_dyn, G_dyn_h, 16);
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
    if (getenv("MIMO_CTX")) G_ctx = atoi(getenv("MIMO_CTX"));
    if (G_ctx < 256) G_ctx = 256;
    G_prof_lv = getenv("MIMO_PROF") ? atoi(getenv("MIMO_PROF")) : 0;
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
        snprintf(p, sizeof(p), "%s/layer_%02d.safetensors", G_dir.c_str(), L);
        St st = st_open(p);
        G_lfd[L] = st.fd;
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
    uint64_t rows = 0; // KV: 全注意力层全长 ctx 行, SWA 层 SWA_RS 槽环形 (窗口 128)
    for (int L = 0; L < N_LAYER; L++) {
        G_kvoff[L] = rows;
        rows += IS_SWA[L] ? SWA_RS : (uint64_t)G_ctx;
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
    G_po = Cu::alloc((uint64_t)16 * N_HEAD * VHD * 4);
    G_pml = Cu::alloc((uint64_t)16 * N_HEAD * 8);
    G_expd = Cu::alloc(TOPK * SLOT_B);
    G_dyn = Cu::alloc(16);
    G_dyn_h = (int32_t*)Cu::alloc_pinned(16);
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
        Npu::init(G_lfd.data(), G_eoff.data());
        Npu::start_workers();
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
    if (!out_logits) { Cu::sync(); return; }
    Cu::launch(F_add_norm, 1, 1, 1024, G_x, pending, pending_red, G_mnorm, G_xh, (CUdeviceptr)0, D, EPS_LN);
    Cu::launch(F_gemv_q8, (VOCAB + 1) / 2, 1, 64, G_lmq8, (uint64_t)(D / 32) * 34, D, VOCAB, G_xh, G_logits);
    Cu::d2h(out_logits, G_logits, (uint64_t)VOCAB * 4);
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

void mimo_dbg_kvrow(int L, int pos, float* out) { // out [1536+1024] f32: K 行 + V 行 (Q8_0 反量化; SWA 层仅最近 SWA_RS 个位置有效)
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
