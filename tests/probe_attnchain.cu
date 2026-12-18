// decode 注意力相位整链探针: 直接加载引擎 fatbin, 原样复刻每层 GPU 链
// (add_norm#1 -> qkv gemv -> rope -> attn_dec_mma -> attn_mrg -> o gemv -> add_norm#2 [-> gate gemv])
// 量化: 整链 vs 只有两个 gemv vs 只有小 kernel vs CUDA Graph; 定位引擎 158us/层 与 gemv 116us 之间的 42us 去向
// 编译: nvcc -O3 -std=c++17 -arch=sm_120 -lcuda -o probe_attnchain probe_attnchain.cu
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

constexpr int D = 6144, QKV_N = 27136, O_K = 16384, N_EXP = 384;
constexpr int N_HEAD = 128, KV_H = 8, HD = 192, VHD = 128, NSEG = 128, WIN = 128;
constexpr uint64_t RB_D = (uint64_t)D / 256 * 144, RB_O = (uint64_t)O_K / 256 * 144;
constexpr int NL = 12; // 权重副本轮换
constexpr int N_LAYER = 70;
constexpr float EPS_LN = 1e-5f, VSCALE = 0.612f, SCALE = 0.07216878364870322f, THETA_FULL = 1e7f, THETA_SWA = 1e4f;
const bool IS_SWA[N_LAYER] = {0,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,1,1,0};
constexpr int SWA_RS = 8192;

void ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    printf("❌ %s: %d %s\n", what, (int)r, s ? s : "?");
    fflush(stdout);
    _Exit(1);
}
void ckr(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    printf("❌ %s: %s\n", what, cudaGetErrorString(e));
    fflush(stdout);
    _Exit(1);
}

CUfunction F_add_norm, F_qkv, F_rope, F_attn, F_mrg, F_osk, F_f32w, F_attn_sc, F_one;
CUstream G_st;
const char* G_lk_name = "?"; // 最近一次 lk 的 kernel 名 (出错定位)
template <class... A> void lk(CUfunction f, unsigned gx, unsigned gy, unsigned blk, A... args) {
    void* params[] = {(void*)&args..., nullptr};
    ck(cuLaunchKernel(f, gx, gy, 1, blk, 1, 1, 0, G_st, params, nullptr), G_lk_name);
}

CUdeviceptr d_x, d_xh, d_qkv, d_att16, d_aout, d_fout, d_norms, d_dyn, d_sink, d_po, d_pml, d_scores;
CUdeviceptr d_kq, d_ks, d_vq, d_vs;
CUdeviceptr d_qkvw[NL], d_ow[NL], d_gatew[NL];
int G_pos = 300;
int G_fabl = 0; // fused kernel 相位跳过掩码

void layer_chain(int L, int mask) { // mask 位: 1 add_norm x2, 2 qkv gemv, 4 rope, 8 attn+mrg, 16 o gemv, 32 gate gemv
    bool swa = IS_SWA[L];
    int rsm = swa ? SWA_RS - 1 : 0x7FFFFFFF, win = swa ? WIN : 0;
    float theta = swa ? THETA_SWA : THETA_FULL;
    int c = L % NL;
    if (mask & 1) { G_lk_name = "add_norm#1"; lk(F_add_norm, 1, 1, 1024, d_x, d_fout, (CUdeviceptr)0, d_norms, d_xh, (CUdeviceptr)0, D, EPS_LN); }
    if (mask & 2) { G_lk_name = "qkv"; lk(F_qkv, (QKV_N + 1) / 2, 1, 64, d_qkvw[c], RB_D, D, QKV_N, d_xh, d_qkv); }
    if (mask & 4) { G_lk_name = "rope"; lk(F_rope, 34, 1, 128, d_qkv, d_dyn, theta, VSCALE, d_kq, d_ks, d_vq, d_vs, rsm, (CUdeviceptr)0, (CUdeviceptr)0); }
    if (mask & 8) {
        G_lk_name = "attn";
        lk(F_attn, KV_H, NSEG, 128, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, win, rsm, d_po, d_pml);
        G_lk_name = "mrg";
        lk(F_mrg, N_HEAD, 1, 128, d_po, d_pml, d_dyn, win, swa ? d_sink : (CUdeviceptr)0, d_att16, (CUdeviceptr)0);
    }
    if (mask & 64) { // 融合单遍注意力 (替代 rope+attn+mrg)
        G_lk_name = "one";
        lk(F_one, N_HEAD, 1, 256, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, theta, VSCALE, win, rsm, swa ? d_sink : (CUdeviceptr)0, d_att16, G_fabl);
    }
    if (mask & 16) { G_lk_name = "osk"; lk(F_osk, D, 1, 128, d_ow[c], RB_O, O_K, D, d_att16, d_aout); }
    if (mask & 1) { G_lk_name = "add_norm#2"; lk(F_add_norm, 1, 1, 1024, d_x, d_aout, (CUdeviceptr)0, d_norms + (uint64_t)D * 4, d_xh, (CUdeviceptr)0, D, EPS_LN); }
    if (mask & 32) { G_lk_name = "gate"; lk(F_f32w, N_EXP / 4, 1, 128, d_gatew[c], D, N_EXP, d_xh, d_scores); }
}

double bench_chain(int mask, int reps, const char* name) {
    for (int L = 0; L < N_LAYER; L++) layer_chain(L, mask);
    ck(cuStreamSynchronize(G_st), "warm");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    double best = 1e30;
    for (int it = 0; it < reps; it++) {
        cudaEventRecord(e0, (cudaStream_t)G_st);
        for (int L = 0; L < N_LAYER; L++) layer_chain(L, mask);
        cudaEventRecord(e1, (cudaStream_t)G_st);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    printf("  %-28s %8.2f ms/token  %7.1f us/层\n", name, best, best / N_LAYER * 1e3);
    return best;
}

double bench_graph(int mask, int reps, const char* name) { // 同链但整 token 一个 CUDA Graph
    ck(cuStreamBeginCapture(G_st, CU_STREAM_CAPTURE_MODE_GLOBAL), "begin_cap");
    for (int L = 0; L < N_LAYER; L++) layer_chain(L, mask);
    CUgraph g;
    ck(cuStreamEndCapture(G_st, &g), "end_cap");
    CUgraphExec ge;
    ck(cuGraphInstantiate(&ge, g, 0), "instantiate");
    ck(cuGraphLaunch(ge, G_st), "glaunch");
    ck(cuStreamSynchronize(G_st), "gwarm");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    double best = 1e30;
    for (int it = 0; it < reps; it++) {
        cudaEventRecord(e0, (cudaStream_t)G_st);
        ck(cuGraphLaunch(ge, G_st), "glaunch2");
        cudaEventRecord(e1, (cudaStream_t)G_st);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    printf("  %-28s %8.2f ms/token  %7.1f us/层\n", name, best, best / N_LAYER * 1e3);
    cuGraphExecDestroy(ge);
    cuGraphDestroy(g);
    return best;
}

void bench_single(CUfunction f, const char* name, int reps, void (*one)(int)) { // 单 kernel 连发平均 (流序含间隙)
    (void)f;
    one(0);
    ck(cuStreamSynchronize(G_st), "swarm");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    cudaEventRecord(e0, (cudaStream_t)G_st);
    for (int i = 0; i < reps; i++) one(i);
    cudaEventRecord(e1, (cudaStream_t)G_st);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("  %-14s %7.2f us/发\n", name, ms / reps * 1e3);
}

void one_norm(int) { lk(F_add_norm, 1, 1, 1024, d_x, d_aout, (CUdeviceptr)0, d_norms, d_xh, (CUdeviceptr)0, D, EPS_LN); }
void one_rope_full(int) { lk(F_rope, 34, 1, 128, d_qkv, d_dyn, THETA_FULL, VSCALE, d_kq, d_ks, d_vq, d_vs, 0x7FFFFFFF, (CUdeviceptr)0, (CUdeviceptr)0); }
void one_attn_full(int) { lk(F_attn, KV_H, NSEG, 128, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, 0, 0x7FFFFFFF, d_po, d_pml); }
void one_attn_swa(int) { lk(F_attn, KV_H, NSEG, 128, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, WIN, SWA_RS - 1, d_po, d_pml); }
void one_mrg_full(int) { lk(F_mrg, N_HEAD, 1, 128, d_po, d_pml, d_dyn, 0, (CUdeviceptr)0, d_att16, (CUdeviceptr)0); }
void one_mrg_swa(int) { lk(F_mrg, N_HEAD, 1, 128, d_po, d_pml, d_dyn, WIN, d_sink, d_att16, (CUdeviceptr)0); }
void one_gate(int) { lk(F_f32w, N_EXP / 4, 1, 128, d_gatew[0], D, N_EXP, d_xh, d_scores); }
void one_fuse_full(int) { lk(F_one, N_HEAD, 1, 256, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, THETA_FULL, VSCALE, 0, 0x7FFFFFFF, (CUdeviceptr)0, d_att16, G_fabl); }
void one_fuse_swa(int) { lk(F_one, N_HEAD, 1, 256, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, THETA_SWA, VSCALE, WIN, SWA_RS - 1, d_sink, d_att16, G_fabl); }

uint64_t G_rng = 0x9e3779b97f4a7c15ull;
uint32_t rnd() { G_rng ^= G_rng << 13, G_rng ^= G_rng >> 7, G_rng ^= G_rng << 17; return (uint32_t)G_rng; }

// 融合 kernel 正确性: 同一随机 qkv/KV 下, fused vs 老路径 (rope + attn标量/mma + mrg), att16 相对误差 + 当前行缓存字节 memcmp
void test_fuse(int pos, bool swa, const char* name) {
    int rsm = swa ? SWA_RS - 1 : 0x7FFFFFFF, win = swa ? WIN : 0;
    float theta = swa ? THETA_SWA : THETA_FULL;
    int slot = pos & rsm;
    int32_t dyn[6] = {9707, pos, 0, -1, 0, -1};
    ck(cuMemcpyHtoD(d_dyn, dyn, 24), "dyn");
    static float* hqkv = (float*)malloc((uint64_t)QKV_N * 4);
    for (int i = 0; i < QKV_N; i++) hqkv[i] = ((int)(rnd() & 4095) - 2048) / 1024.0f;
    ck(cuMemcpyHtoD(d_qkv, hqkv, (uint64_t)QKV_N * 4), "qkv_h2d");
    ck(cuCtxSynchronize(), "h2d_sync"); // 同步 H2D: G_st 是非阻塞流, 不与 null 流序同步, 否则 launch 可能读到旧数据 (踩过的坑)
    uint16_t row_f[2048], row_o[2048]; // 当前行快照: kq 1536B + ks 96B + vq 1024B + vs 64B = 2720B < 4096
    auto snap = [&](uint16_t* dst) {
        ck(cuMemcpyDtoH(dst, d_kq + ((uint64_t)slot * KV_H) * HD, KV_H * HD), "snap_kq");
        ck(cuMemcpyDtoH((uint8_t*)dst + 1536, d_ks + (uint64_t)slot * (KV_H * HD / 32) * 2, KV_H * HD / 32 * 2), "snap_ks");
        ck(cuMemcpyDtoH((uint8_t*)dst + 1632, d_vq + ((uint64_t)slot * KV_H) * VHD, KV_H * VHD), "snap_vq");
        ck(cuMemcpyDtoH((uint8_t*)dst + 2656, d_vs + (uint64_t)slot * (KV_H * VHD / 32) * 2, KV_H * VHD / 32 * 2), "snap_vs");
    };
    uint16_t att_f[N_HEAD * VHD], att_f2[N_HEAD * VHD], att_s[N_HEAD * VHD], att_m[N_HEAD * VHD];
    G_lk_name = "one(test)";
    lk(F_one, N_HEAD, 1, 256, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, theta, VSCALE, win, rsm, swa ? d_sink : (CUdeviceptr)0, d_att16, G_fabl);
    ck(cuStreamSynchronize(G_st), "one_sync");
    ck(cuMemcpyDtoH(att_f, d_att16, N_HEAD * VHD * 2), "att_f");
    snap(row_f);
    lk(F_one, N_HEAD, 1, 256, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, theta, VSCALE, win, rsm, swa ? d_sink : (CUdeviceptr)0, d_att16, G_fabl);
    ck(cuStreamSynchronize(G_st), "one_sync2");
    ck(cuMemcpyDtoH(att_f2, d_att16, N_HEAD * VHD * 2), "att_f2");
    if (memcmp(att_f, att_f2, N_HEAD * VHD * 2)) {
        int nd = 0, hset[8], nh = 0, lasth = -1;
        for (int i = 0; i < N_HEAD * VHD; i++) if (att_f[i] != att_f2[i]) {
            nd++;
            int hh = i / VHD;
            if (hh != lasth) { if (nh < 8) hset[nh] = hh; nh++; lasth = hh; }
        }
        printf("  ⚠️ %s fused 两次自比不一致: %d 元素, 头:", name, nd);
        for (int i = 0; i < (nh < 8 ? nh : 8); i++) printf(" %d", hset[i]);
        printf(" (共 %d 头)\n", nh);
    }
    G_lk_name = "rope(test)";
    lk(F_rope, 34, 1, 128, d_qkv, d_dyn, theta, VSCALE, d_kq, d_ks, d_vq, d_vs, rsm, (CUdeviceptr)0, (CUdeviceptr)0);
    G_lk_name = "attn_sc(test)";
    lk(F_attn_sc, KV_H, NSEG, 128, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, win, rsm, d_po, d_pml);
    G_lk_name = "mrg(test)";
    lk(F_mrg, N_HEAD, 1, 128, d_po, d_pml, d_dyn, win, swa ? d_sink : (CUdeviceptr)0, d_att16, (CUdeviceptr)0);
    ck(cuStreamSynchronize(G_st), "old_sync");
    ck(cuMemcpyDtoH(att_s, d_att16, N_HEAD * VHD * 2), "att_s");
    snap(row_o);
    G_lk_name = "attn_mma(test)";
    lk(F_attn, KV_H, NSEG, 128, d_kq, d_ks, d_vq, d_vs, d_qkv, d_dyn, SCALE, win, rsm, d_po, d_pml);
    lk(F_mrg, N_HEAD, 1, 128, d_po, d_pml, d_dyn, win, swa ? d_sink : (CUdeviceptr)0, d_att16, (CUdeviceptr)0);
    ck(cuStreamSynchronize(G_st), "mma_sync");
    ck(cuMemcpyDtoH(att_m, d_att16, N_HEAD * VHD * 2), "att_m");
    int rowdiff = -1; // 首个不一致字节偏移 (-1 = 全一致; 0-1535 kq / 1536-1631 ks / 1632-2655 vq / 2656+ vs)
    for (int i = 0; i < 2720; i++) if (((uint8_t*)row_f)[i] != ((uint8_t*)row_o)[i]) { rowdiff = i; break; }
    double mag = 1e-20, ds = 0, dm = 0;
    int bad = -1, nan_n = 0;
    for (int i = 0; i < N_HEAD * VHD; i++) {
        float f = __half2float(*(__half*)&att_f[i]), s2 = __half2float(*(__half*)&att_s[i]), m2 = __half2float(*(__half*)&att_m[i]);
        if (f != f) nan_n++;
        if (fabsf(s2) > mag) mag = fabsf(s2);
        if (fabs(f - s2) > ds) { ds = fabs(f - s2); bad = i; }
        if (fabs(f - m2) > dm) dm = fabs(f - m2);
    }
    printf("  %-18s 缓存行 %s(@%d)  vs标量 rel %.2e  vs mma rel %.2e", name, rowdiff < 0 ? "逐位一致" : "❌不一致", rowdiff, ds / mag, dm / mag);
    if (ds / mag > 1e-3) printf("  [最差 @%d(头%d,维%d) fused %.5g 标量 %.5g, NaN %d]", bad, bad / VHD, bad % VHD, __half2float(*(__half*)&att_f[bad]), __half2float(*(__half*)&att_s[bad]), nan_n);
    printf("\n");
}

CUdeviceptr am(uint64_t bytes) {
    CUdeviceptr p;
    ck(cuMemAlloc(&p, bytes), "cuMemAlloc");
    ck(cuMemsetD8(p, 0, bytes), "memset");
    return p;
}

int main(int argc, char** argv) {
    ckr(cudaFree(0), "init");
    char exe[4096] = {}, fb[4096];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    for (ssize_t i = el - 1; i >= 0; i--) if (exe[i] == '/') { exe[i] = 0; break; }
    snprintf(fb, sizeof(fb), "%s/../src/cmake_build/kernels.fatbin", exe);
    CUmodule mod;
    ck(cuModuleLoad(&mod, argc > 1 ? argv[1] : fb), "cuModuleLoad");
    ck(cuModuleGetFunction(&F_add_norm, mod, "k_add_norm"), "k_add_norm");
    ck(cuModuleGetFunction(&F_qkv, mod, "k_gemv2_q4k"), "k_gemv2_q4k");
    ck(cuModuleGetFunction(&F_rope, mod, "k_rope_qkv"), "k_rope_qkv");
    ck(cuModuleGetFunction(&F_attn, mod, "k_attn_dec_mma"), "k_attn_dec_mma");
    ck(cuModuleGetFunction(&F_mrg, mod, "k_attn_mrg"), "k_attn_mrg");
    ck(cuModuleGetFunction(&F_osk, mod, "k_gemv2_q4k_sk"), "k_gemv2_q4k_sk");
    ck(cuModuleGetFunction(&F_f32w, mod, "k_gemv_f32w"), "k_gemv_f32w");
    ck(cuModuleGetFunction(&F_attn_sc, mod, "k_attn_dec"), "k_attn_dec");
    ck(cuModuleGetFunction(&F_one, mod, "k_attn_dec_one"), "k_attn_dec_one");
    ck(cuStreamCreate(&G_st, CU_STREAM_NON_BLOCKING), "stream");
    d_x = am(D * 4), d_xh = am(D * 2), d_qkv = am(QKV_N * 4), d_att16 = am(O_K * 2);
    d_aout = am(D * 4), d_fout = am(D * 4), d_norms = am(2 * D * 4), d_sink = am(N_HEAD * 4);
    d_po = am((uint64_t)NSEG * N_HEAD * VHD * 4), d_pml = am((uint64_t)NSEG * N_HEAD * 8);
    d_scores = am((N_EXP + 2) * 4);
    d_kq = am((uint64_t)SWA_RS * KV_H * HD), d_ks = am((uint64_t)SWA_RS * KV_H * HD / 32 * 2);
    d_vq = am((uint64_t)SWA_RS * KV_H * VHD), d_vs = am((uint64_t)SWA_RS * KV_H * VHD / 32 * 2);
    int32_t dyn[6] = {9707, G_pos, 0, -1, 0, -1};
    d_dyn = am(24);
    ck(cuMemcpyHtoD(d_dyn, dyn, 24), "dyn");
    for (int i = 0; i < NL; i++) {
        d_qkvw[i] = am((uint64_t)QKV_N * RB_D);
        d_ow[i] = am((uint64_t)D * RB_O);
        d_gatew[i] = am((uint64_t)N_EXP * D * 4);
    }
    { // KV 缓存 / sink 随机填充 (量化值随机字节, scale 用有效小 half)
        uint64_t kqb = (uint64_t)SWA_RS * KV_H * HD, vqb = (uint64_t)SWA_RS * KV_H * VHD;
        uint64_t ksn = (uint64_t)SWA_RS * KV_H * HD / 32, vsn = (uint64_t)SWA_RS * KV_H * VHD / 32;
        uint8_t* hb = (uint8_t*)malloc(kqb);
        for (uint64_t i = 0; i < kqb; i += 4) *(uint32_t*)(hb + i) = rnd();
        ck(cuMemcpyHtoD(d_kq, hb, kqb), "fill_kq");
        ck(cuMemcpyHtoD(d_vq, hb, vqb), "fill_vq");
        uint16_t* hs = (uint16_t*)hb;
        for (uint64_t i = 0; i < ksn; i++) { __half hv = __float2half(0.001f + (rnd() & 1023) * 1e-5f); hs[i] = *(uint16_t*)&hv; }
        ck(cuMemcpyHtoD(d_ks, hs, ksn * 2), "fill_ks");
        ck(cuMemcpyHtoD(d_vs, hs, vsn * 2), "fill_vs");
        float snk[N_HEAD];
        for (int i = 0; i < N_HEAD; i++) snk[i] = ((int)(rnd() & 255) - 128) / 128.0f;
        ck(cuMemcpyHtoD(d_sink, snk, N_HEAD * 4), "fill_sink");
        free(hb);
        ck(cuCtxSynchronize(), "fill_sync");
    }
    printf("融合 kernel 正确性 (vs rope+attn标量+mrg):\n");
    test_fuse(0, false, "全 pos=0");
    test_fuse(300, false, "全 pos=300");
    test_fuse(1023, false, "全 pos=1023");
    test_fuse(50, true, "SWA pos=50");
    test_fuse(300, true, "SWA pos=300");
    test_fuse(8200, true, "SWA pos=8200 回绕");
    ck(cuMemcpyHtoD(d_dyn, dyn, 24), "dyn_reset"); // 测速回到 pos=300
    if (argc > 2) return 0; // 任意第二参数 = 只跑正确性 (给 compute-sanitizer 用)
    printf("pos=%d (浅 ctx), %d 层链, 权重 %d 份轮换\n", G_pos, N_LAYER, NL);
    printf("整链分解 (流式连发):\n");
    bench_chain(1 + 2 + 64 + 16, 10, "整链 fused 注意力");
    bench_chain(1 + 2 + 4 + 8 + 16, 10, "整链 (attn相位)");
    bench_chain(1 + 2 + 4 + 8 + 16 + 32, 10, "整链+gate");
    bench_chain(2 + 16, 10, "只有两个 gemv");
    bench_chain(1 + 4 + 8, 10, "只有小 kernel (norm/rope/attn)");
    bench_chain(2, 10, "只有 qkv gemv");
    bench_chain(16, 10, "只有 o gemv");
    printf("CUDA Graph (同链整 token 一个 graph):\n");
    bench_graph(1 + 2 + 4 + 8 + 16, 10, "整链 graph");
    bench_graph(1 + 2 + 4 + 8 + 16 + 32, 10, "整链+gate graph");
    printf("单 kernel 连发 (500 发平均, 含流序间隙):\n");
    bench_single(F_add_norm, "add_norm", 500, one_norm);
    bench_single(F_rope, "rope(全)", 500, one_rope_full);
    bench_single(F_attn, "attn 全@300", 500, one_attn_full);
    bench_single(F_attn, "attn SWA", 500, one_attn_swa);
    bench_single(F_mrg, "mrg 全", 500, one_mrg_full);
    bench_single(F_mrg, "mrg SWA+sink", 500, one_mrg_swa);
    bench_single(F_f32w, "gate f32w", 500, one_gate);
    bench_single(F_one, "fused 全@300", 500, one_fuse_full);
    bench_single(F_one, "fused SWA", 500, one_fuse_swa);
    for (int a : {1, 2, 4, 8, 3, 15}) {
        G_fabl = a;
        char nm[64];
        snprintf(nm, sizeof(nm), "fused全 abl=%d", a);
        bench_single(F_one, nm, 500, one_fuse_full);
        snprintf(nm, sizeof(nm), "fusedSWA abl=%d", a);
        bench_single(F_one, nm, 500, one_fuse_swa);
    }
    G_fabl = 0;
    ckr(cudaGetLastError(), "尾检");
    return 0;
}
