// MiMo V2.6 Pro 路由专家 FFN 的 Ascend C kernel (310P), 自 glm5.3-mixed/kernels_glm_npu.cpp (W4A8) 与 tests/npu_w2off (W2 affine 原型) 变换生成
// 格式 W2A8 affine (mimo_int2_aff_v1): w = u*s + b (u 2bit 无符号, s fp16@g128, b fp16@g32), 零点由 b 吸收 (无 -Z*Sx*sx 项)
// y_g = (s*sx/4^j)*(C0 - 128*C1) + Σ_j B_j*(sx*Sxj): 一条 m=2 mmad 同时出 C0 (行0, A=xu) 和 C1 (行1, A=全1) = Σu*4^j
// (不存 W2 平面 -> 片上严格 2.625 bpw; C0-128*C1 整数 |<4M| 在 f32 精确, 无相消问题; A fractal 布局 [16m][32k] 行主序, tests/npu_m2probe 实测)
// xaux 5 平面 [5][KS][8] f32: [0]=sx [1..4]=sx*Sxj (per-32 子段和)
// k_gemm_w2gu2: 每核独吞一专家 (gate 块0 / up 块1, 各 256 行); x 紧凑上传 [KS][128B]+[全1 768B], 片上 strided DataCopy 散射成
//   m=2 fractal 布局 (每组 4 fractal x512B: 行0=xu 块 / 行1=全1, 行2-15 不读), k 分两半各 24 组装 L0A; 尾部融合 silu*w + qx8(h) + hrep/haux
// k_gemm_w2sp: down 组合 gemv, 每核 768 行条带 x 8 专家 k 切片 (各 256k = 2 组), 每组两个 64k 半组 m=2 mmad
//   (hrep 槽 = 1024B 双 fractal, 行0 = 64 个 xu 值由 gu 尾部写, 行1 = 全 1 由 host 初始化一次)
#include "kernel_operator.h"

using AscendC::LocalTensor;
using AscendC::GlobalTensor;
using AscendC::RoundMode;
using AscendC::HardEvent;

namespace {

constexpr uint64_t FULL = 0xffffffffffffffffULL;

__aicore__ inline void db_gate(GM_ADDR flags, int32_t seq) { // 段首自旋等 host 的 doorbell
    if (!seq) return;
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer((__gm__ int32_t*)flags);
    while (true) {
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(g);
        if (*(__gm__ volatile int32_t*)flags >= seq) return;
    }
}

__aicore__ inline void db_done(GM_ADDR flags, int32_t seq) { // 段尾本 block 写完成 seq (调用前需 PIPE_ALL)
    if (!seq) return;
    __gm__ volatile int32_t* p = (__gm__ volatile int32_t*)flags + 16 + AscendC::GetBlockIdx() * 16;
    *p = seq;
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer((__gm__ int32_t*)p);
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(g);
}

} // namespace

extern "C" __global__ __aicore__ void k_db_gate(GM_ADDR flags, int32_t seq) { db_gate(flags, seq); }

// BAR 标志页探测用: 把 base 起 npages 个 4KB 页填成 tag (页首 u64 = tag + 页号 + 1), 8 核分摊; tag 公式与 bar.h probe_tag 逐位一致
extern "C" __global__ __aicore__ void k_tagfill(GM_ADDR base, int32_t npages, int32_t seed)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb;
    pipe.InitBuffer(tb, 48 * 1024);
    LocalTensor<int32_t> st = tb.Get<uint8_t>().ReinterpretCast<int32_t>(); // [12 页][1024 i32]
    uint64_t z = (uint64_t)(uint32_t)seed * 0x9E3779B97F4A7C15ULL + 0xA5A5A5A5ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    uint64_t tag = z ^ (z >> 31);
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int per = (npages + cores - 1) / cores;
    int p0 = core * per, p1 = p0 + per < npages ? p0 + per : npages;
    AscendC::SetVectorMask<float>(0x5555555555555555ULL, 0x5555555555555555ULL);
    AscendC::Duplicate<int32_t, false>(st, (int32_t)(uint32_t)tag, FULL, 192, 1, 8);
    AscendC::SetVectorMask<float>(0xAAAAAAAAAAAAAAAAULL, 0xAAAAAAAAAAAAAAAAULL);
    AscendC::Duplicate<int32_t, false>(st, (int32_t)(uint32_t)(tag >> 32), FULL, 192, 1, 8);
    AscendC::SetVectorMask<float>(FULL, FULL);
    AscendC::PipeBarrier<PIPE_ALL>();
    GlobalTensor<int32_t> gb;
    gb.SetGlobalBuffer((__gm__ int32_t*)base, (uint64_t)npages * 1024);
    for (int p = p0; p < p1; p += 12) {
        int np = p1 - p < 12 ? p1 - p : 12;
        for (int j = 0; j < np; j++) {
            uint64_t hv = tag + (uint64_t)(p + j) + 1;
            st.SetValue(j * 1024, (int32_t)(uint32_t)hv);
            st.SetValue(j * 1024 + 1, (int32_t)(uint32_t)(hv >> 32));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gb[(uint64_t)p * 1024], st, np * 1024);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// gate+up (每核独吞一专家) + 尾部融合 silu*路由权 + qx8(h) -> hrep (4 个 512B 槽) / haux (6 平面)
// w: 本芯权重 blob; tbl[core] = 该核专家 gu 基址; y[8][512] (gate|up, 调试), hall[2048] (调试)
// hrep [32 槽][512B]: 槽 core*4+q = 本专家 h 第 q 个 64-半组的 u8 值; haux [6][16][8] f32
extern "C" __global__ __aicore__ void k_gemm_w2gu2(GM_ADDR w, GM_ADDR tbl, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, GM_ADDR wv, GM_ADDR hall, GM_ADDR hrep, GM_ADDR haux, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 234 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int core = (int)AscendC::GetBlockIdx();
    int nr = n, KS = k / 128, SP = KS / 4; // n=512 (gate 256 + up 256), k=6144: SP=12
    const int KH = 2; // m=2 fractal 布局 2048B/组, L0A 64KB 装不下 48 组, k 分两半各 24 组
    int khalf = k / KH, KSH = KS / KH;
    // UB 布局 (NI=16): qbuf 2x47104 | wb 2x32768 | co 2x16384 | acc/cp/sf/wf 各 1KB | bf 4KB | xa 9216 | mk 128 | ytl 2048 | wvl 32 | 尾部 scratch
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[47104]; // spb 43008, 槽留 47104 (偏移沿用)
    LocalTensor<uint8_t> wb0 = ub[94208], wb1 = ub[126976];
    LocalTensor<int32_t> co0 = ub[159744].ReinterpretCast<int32_t>(), co1 = ub[176128].ReinterpretCast<int32_t>(); // drain 内固定: co0=x, co1=全1 (V 串行可复用)
    LocalTensor<float> acc = ub[192512].ReinterpretCast<float>(); // 块 0 (gate) 累加
    LocalTensor<float> cp = ub[193536].ReinterpretCast<float>();
    LocalTensor<float> cq = ub[194560].ReinterpretCast<float>();
    LocalTensor<float> sf = ub[195584].ReinterpretCast<float>();
    LocalTensor<float> bf = ub[196608].ReinterpretCast<float>(); // [4j][NI*16] f32
    LocalTensor<float> xa = ub[200704].ReinterpretCast<float>(); // 5 平面 [KS][8] = 7680B
    LocalTensor<float> acc1 = ub[208384].ReinterpretCast<float>(); // 块 1 (up) 累加 (半在外层, 两块跨半存活)
    LocalTensor<uint16_t> mk = ub[209920].ReinterpretCast<uint16_t>(); // 4 掩码 x16
    LocalTensor<float> ytl = ub[210048].ReinterpretCast<float>(); // [g 256|u 256]
    LocalTensor<float> wvl = ub[212096].ReinterpretCast<float>(); // [8] 路由权
    GlobalTensor<uint8_t> gw, gx, gr2;
    GlobalTensor<float> ga, gy, gwv, gh2, ga2;
    uint64_t wtotal = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        int nb = nr - b * 256 < 256 ? nr - b * 256 : 256;
        wtotal += (uint64_t)SP * (nb / 16) * 2688; // spb/NI = 4*512 + 640
    }
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)k + 1024); // 紧凑 [KS][128B] + 全 1 区 768B
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 5);
    gy.SetGlobalBuffer((__gm__ float*)y, 8 * n);
    gwv.SetGlobalBuffer((__gm__ float*)wv, 8);
    gh2.SetGlobalBuffer((__gm__ float*)hall, 2048);
    gr2.SetGlobalBuffer((__gm__ uint8_t*)hrep, 32 * 1024);
    ga2.SetGlobalBuffer((__gm__ float*)haux, 5 * 16 * 8);
    db_gate(flags, gate_seq);
    uint64_t boff; // 本核专家的 gu 基址 (host 敲铃前写好)
    {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl + core);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        boff = (uint64_t)*((__gm__ volatile int64_t*)tbl + core);
    }
    gw.SetGlobalBuffer((__gm__ uint8_t*)w + boff, wtotal);
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0303, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0x0C0C, 16);
    AscendC::Duplicate(mk[32], (uint16_t)0x3030, 16);
    AscendC::Duplicate(mk[48], (uint16_t)0xC0C0, 16);
    AscendC::DataCopy(xa, ga, KS * 8 * 5);
    AscendC::DataCopy(wvl, gwv, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0); // src1 单块复用不前进 (And 掩码 / 组标量广播)
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32); // C fractal 行0 紧凑化: src 跨 1KB, dst 跨 64B
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2], ec[2], ecf[2];
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>(); // drain 读完 -> L0C 槽可重用
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>(); // mmad 完成 -> 可 drain
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    const int NI = 16, nfr = 64; // 几何固定: 2 块 x256 行
    const int spb = nfr * 512 + NI * 640;
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(acc, 0.0f, 256);
    AscendC::Duplicate(acc1, 0.0f, 256);
    AscendC::PipeBarrier<PIPE_V>();
    {
        int pg[2][4], npend = 0; // 待 drain 组队列 {g, gi, qbuf 奇偶, 块}, 滞后 2 组发射
// drain + epilogue (V); 宏展开 (aicore 不支持 lambda): acc[块] += (C0-128*C1)*(s*sx/4^gi) + Σ_j B_j*(sx*Sxj)
#define DRAIN(g_, gi_, qp_, b_) { \
            int p2_ = (g_) & 1; \
            float mult_ = (gi_) == 0 ? 1.0f : ((gi_) == 1 ? 0.25f : ((gi_) == 2 ? 0.0625f : 0.015625f)); \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            LocalTensor<int32_t> co_ = p2_ ? co1 : co0; \
            LocalTensor<float> ac_ = (b_) ? acc1 : acc; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[p2_]); \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::DataCopy(co_, l0c[p2_ * 16 * 256], AscendC::DataCopyParams(1, (uint16_t)NI, 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[p2_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co_, RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); /* C fractal 行0 */ \
            AscendC::Cast<float, int32_t, false>(cq, co_[16], RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); /* 行1 (+64B) */ \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            LocalTensor<half> mh_ = qb_[nfr * 512].ReinterpretCast<half>(); \
            LocalTensor<half> mb_ = qb_[nfr * 512 + NI * 128].ReinterpretCast<half>(); \
            AscendC::Cast<float, half, false>(sf, mh_[(gi_) * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); \
            AscendC::Cast<float, half, false>(bf, mb_[(gi_) * 4 * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)NI, cp8); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Muls<float, false>(sf, sf, mult_, FULL, (uint8_t)(NI / 4), cpa); \
            AscendC::Muls<float, false>(cq, cq, -128.0f, FULL, (uint8_t)(NI / 4), cpa); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sf, sf, xa[(g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
            AscendC::Add<float, false>(cp, cp, cq, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::MulAddDst<float, float, false>(ac_, cp, sf, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            for (int j_ = 0; j_ < 4; j_++) { \
                AscendC::Mul<float, false>(bf[j_ * NI * 16], bf[j_ * NI * 16], xa[(1 + j_) * KS * 8 + (g_) * 8], FULL, (uint8_t)(NI / 4), bmk); \
                AscendC::Add<float, false>(ac_, ac_, bf[j_ * NI * 16], FULL, (uint8_t)(NI / 4), bpp); \
            } \
            AscendC::SetVectorMask<half>(FULL, FULL); \
            if ((gi_) == 3) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); \
        }
        int seq = 0;
        for (int h = 0; h < KH; h++) { // 半在外层: L0A 只装 2 次 (m=2 布局 2048B/组, 每半 24 组 = 48KB)
            { // 紧凑 xu/全1 经 strided DataCopy 散射进 L1 fractal 行0/行1 (行2-15 不读, 不清), LoadData 入 L0A
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int c = 0; c < 4; c++) {
                    AscendC::DataCopy(l1[131072 + c * 512], gx[(uint64_t)h * khalf + c * 32], AscendC::DataCopyParams((uint16_t)KSH, 1, 3, 63)); // 行0 = xu 块 c
                    AscendC::DataCopy(l1[131072 + c * 512 + 32], gx[(uint64_t)k], AscendC::DataCopyParams((uint16_t)KSH, 1, 0, 63)); // 行1 = 全 1 (源区连续重读)
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(KSH * 4), 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (int b = 0; b < 2; b++)
                for (int sl = 0; sl < SP / KH; sl++) {
                    int sp = h * (SP / KH) + sl, p = (seq++) & 1;
                    int g0 = 4 * sp;
                    LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
                    AscendC::DataCopy(qb, gw[(uint64_t)b * SP * spb + (uint64_t)sp * spb], spb);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                    for (int gi = 0; gi < 4; gi++) { // 组 4sp+gi: And -> L1 -> L0B -> mmad
                        int g = g0 + gi, gh = g - h * KSH, p2 = g & 1;
                        if (npend == 2) {
                            DRAIN(pg[0][0], pg[0][1], pg[0][2], pg[0][3]);
                            for (int q2 = 0; q2 < 4; q2++) pg[0][q2] = pg[1][q2];
                            npend = 1;
                        }
                        if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                        LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                        AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[gi * 16], FULL, (uint8_t)(nfr * 2), bmk);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                        AscendC::DataCopy(l1[p2 * 32768], wbx, nfr * 512);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                        AscendC::LoadData(l0b[p2 * 32768], l1[p2 * 32768], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[p2]);
                        AscendC::MmadParams mm(2, 256, 128, 0, false, true);
                        AscendC::Mmad(l0c[p2 * 16 * 256], l0a[(uint64_t)gh * 2048], l0b[p2 * 32768], mm); // 行0 = C0 (xu), 行1 = C1 (全 1)
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                        AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[p2]);
                        pg[npend][0] = g;
                        pg[npend][1] = gi;
                        pg[npend][2] = p;
                        pg[npend][3] = b;
                        npend++;
                    }
                }
        }
        for (int i = 0; i < npend; i++) DRAIN(pg[i][0], pg[i][1], pg[i][2], pg[i][3]); // 清尾
#undef DRAIN
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)core * n], acc, 256);
        AscendC::DataCopy(gy[(uint64_t)core * n + 256], acc1, 256);
        AscendC::Adds(ytl, acc, 0.0f, 256); // 块 0=gate / 块 1=up 快照给尾部 silu
        AscendC::Adds(ytl[256], acc1, 0.0f, 256);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    { // ---- 融合尾部: silu(g)*u 过 f16 x 路由权 -> qx8(h, 2 组) -> hrep 4 槽 + haux 6 平面 (指令序照搬 glm k_gemm_w8gu2 尾部) ----
        const int ng2 = 2, kl = 256;
        LocalTensor<float> hf = ub[212992].ReinterpretCast<float>(); // [256] f32 (量化段借放 i32)
        LocalTensor<float> abt = ub[214016].ReinterpretCast<float>(); // [256] f32
        LocalTensor<float> m64t = ub[215040].ReinterpretCast<float>(); // [ng2][64] (兼作 sinvd)
        LocalTensor<half> xht = ub[216064].ReinterpretCast<half>(); // [256] half
        LocalTensor<uint8_t> xut = ub[217088]; // [256] u8
        LocalTensor<float> sct = ub[218112].ReinterpretCast<float>();
        LocalTensor<float> amax = sct, sx = sct[64], c127 = sct[128], ttv = sct[192];
        LocalTensor<float> s8t = ub[220160].ReinterpretCast<float>(); // [32] per-8 和
        LocalTensor<float> auxb = ub[221184].ReinterpretCast<float>(); // [6 平面][2 组][8]
        AscendC::Muls(abt, ytl, -1.0f, 256); // silu(g) = g/(1+exp(-g))
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(abt, abt, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(abt, abt, 1.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(hf, ytl, abt, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(hf, hf, ytl[256], 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt.ReinterpretCast<half>(), hf, RoundMode::CAST_NONE, 256); // 过 f16 与 GPU 的 h16 一致, 再乘 w
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hf, abt.ReinterpretCast<half>(), RoundMode::CAST_NONE, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(hf, hf, wvl.GetValue(core), 256);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gh2[core * 256], hf, 256); // h_all 写出 (调试对照)
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetVectorMask<float>(FULL, FULL);
        AscendC::Abs(abt, hf, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max<float, false>(m64t, abt, abt[64], FULL, (uint8_t)ng2, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float>(abt, m64t, ng2, 64, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float>(amax, abt, 1, 64, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(amax, amax, 1e-30f, ng2);
        AscendC::Duplicate(c127, 127.0f, ng2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(sx, amax, 1.0f / 127.0f, ng2);
        AscendC::Div(ttv, c127, amax, ng2); // sinv
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(m64t, ttv, 1, AscendC::BrcbRepeatParams(1, 8)); // sinvd [ng2][8]
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams bgs(1, 1, 0, 16, 16, 1);
        AscendC::Mul<float, false>(abt, hf, m64t, FULL, (uint8_t)ng2, bgs);
        AscendC::Mul<float, false>(abt[64], hf[64], m64t, FULL, (uint8_t)ng2, bgs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hf.ReinterpretCast<int32_t>(), abt, RoundMode::CAST_RINT, kl); // hf 已消费, 借放 i32
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt, hf.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(abt, abt, 128.0f, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xht, abt, RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xut, xht, RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xht, xut, RoundMode::CAST_NONE, kl); // u8 -> half, 求子段和
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt, xht, RoundMode::CAST_NONE, kl);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float>(s8t, abt, 4, 64, 1, 1, 8); // [32] per-8 和 (xu 域)
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int g2 = 0; g2 < ng2; g2++) { // 标量汇总: Sxj = Σ(xu)子段 - 32*128; 5 平面各 8 份广播
            float sxv = sx.GetValue(g2);
            for (int j = 0; j < 4; j++) {
                float s32 = 0;
                for (int i = 0; i < 4; i++) s32 += s8t.GetValue(g2 * 16 + j * 4 + i);
                s32 -= 4096.0f;
                for (int d = 0; d < 8; d++) auxb.SetValue(((1 + j) * 2 + g2) * 8 + d, sxv * s32);
            }
            for (int d = 0; d < 8; d++) auxb.SetValue((0 * 2 + g2) * 8 + d, sxv);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int pl = 0; pl < 5; pl++) AscendC::DataCopy(ga2[pl * 16 * 8 + core * 2 * 8], auxb[pl * 16], 16); // 本专家 2 组的平面条目
        for (int q = 0; q < 4; q++) AscendC::DataCopy(gr2[(uint64_t)(core * 4 + q) * 1024], xut[q * 64], AscendC::DataCopyParams(2, 1, 0, 15)); // hrep 槽 1024B: 两个 fractal 的行0 各 32B; 行1 全 1 host 初始化
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// down 组合 gemv: 每核 768 行条带 x 8 专家 (每专家本芯 k 切片 256 = 2 组 = 4 个 64k 半组 mmad)
// tbl[i] = 专家 i 的 down 基址; A = hrep (32 槽 x512B, L0A 常驻); y[n] f32 partial
extern "C" __global__ __aicore__ void k_gemm_w2sp(GM_ADDR w, GM_ADDR tbl, GM_ADDR hrep, GM_ADDR haux, GM_ADDR y, int32_t n, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 234 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int nr = n / cores; // 768
    const int NSP = 8; // 专家数
    // UB: qbuf 2x23552 (spb 21504) | wb 2x16384 | co 4x16384 (drain 固定staging: x0/全1_0/x1/全1_1) | 标量区 | bf 4KB | xa 2560 | mk 128
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[23552];
    LocalTensor<uint8_t> wb0 = ub[47104], wb1 = ub[63488];
    LocalTensor<int32_t> co0 = ub[79872].ReinterpretCast<int32_t>(); // 4 槽连续 [i][16*256]
    LocalTensor<float> acc = ub[145408].ReinterpretCast<float>();
    LocalTensor<float> cp = ub[146432].ReinterpretCast<float>();
    LocalTensor<float> cq = ub[147456].ReinterpretCast<float>();
    LocalTensor<float> cr = ub[148480].ReinterpretCast<float>();
    LocalTensor<float> cs2 = ub[149504].ReinterpretCast<float>();
    LocalTensor<float> sf = ub[150528].ReinterpretCast<float>();
    LocalTensor<float> bf = ub[151552].ReinterpretCast<float>(); // [4j][NI*16]
    LocalTensor<float> xa = ub[155648].ReinterpretCast<float>(); // 5 平面 [16][8] = 2560B
    LocalTensor<uint16_t> mk = ub[158208].ReinterpretCast<uint16_t>();
    GlobalTensor<uint8_t> gw, gr;
    GlobalTensor<float> ga, gy;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull); // 绝对寻址, 每专家基址查表
    gr.SetGlobalBuffer((__gm__ uint8_t*)hrep, 32 * 1024);
    ga.SetGlobalBuffer((__gm__ float*)haux, 5 * 16 * 8);
    gy.SetGlobalBuffer((__gm__ float*)y, n);
    db_gate(flags, gate_seq);
    uint64_t s_tbl[NSP];
    for (int i = 0; i < NSP; i++) {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl + i);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        s_tbl[i] = (uint64_t)*((__gm__ volatile int64_t*)tbl + i);
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0303, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0x0C0C, 16);
    AscendC::Duplicate(mk[32], (uint16_t)0x3030, 16);
    AscendC::Duplicate(mk[48], (uint16_t)0xC0C0, 16);
    AscendC::DataCopy(xa, ga, 5 * 16 * 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    { // hrep -> L1 -> L0A 常驻 (32 槽 x 2 fractal: 行0 = xu, 行1 = 全 1)
        AscendC::DataCopy(l1[131072], gr, 32 * 1024);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, 64, 1, 0, 0, false, 0));
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0);
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32);
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2];
    AscendC::TEventID ec[8], ecf[8]; // L0C 8 槽: (sp 奇偶)*4 + 平面 j (滞后 drain 不与下一 sp 的 mmad 抢槽)
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
    }
    for (int i = 0; i < 8; i++) {
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>();
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    const int NI = 16, nfr2 = 32; // 每块 256 行
    const int spb = NI * 1344; // 包 NI*1024 + meta NI*320 (s 64 + B 256)
    for (int b = 0; b < 3; b++) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(acc, 0.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        int pgq[2][2], npend = 0; // 待 drain {sp, qbuf 奇偶} (一个 sp = 2 组 4 槽一起 drain)
// 一个 sp (专家) 的 2 组 drain: 每组 2 个 C 槽 (半 h, m=2: 行0=x / 行1=全1), 槽/事件 = sp奇偶*4 + 平面
// cpc = (C0_h0 - 128*C1_h0) + 0.25*(C0_h1 - 128*C1_h1) (整数域精确), acc += cpc*(s*sx/4^(2gi)) + Σ_j B_j*(sx*Sxj)
#define DRAIN2G(sp_, qp_) { \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            int sb_ = ((sp_) & 1) * 4; \
            for (int gi_ = 0; gi_ < 2; gi_++) { \
                int g_ = (sp_) * 2 + gi_; \
                AscendC::DataCopyEnhancedParams ep_; \
                ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
                for (int h_ = 0; h_ < 2; h_++) { \
                    AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[sb_ + 2 * gi_ + h_]); \
                    AscendC::DataCopy(co0[h_ * 16 * 256], l0c[(sb_ + 2 * gi_ + h_) * 16 * 256], AscendC::DataCopyParams(1, (uint16_t)NI, 0, 0), ep_); \
                    AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[sb_ + 2 * gi_ + h_]); \
                } \
                AscendC::SetVectorMask<float>(0, 0xFFFF); \
                AscendC::Cast<float, int32_t, false>(cp, co0, RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); /* h0 行0 */ \
                AscendC::Cast<float, int32_t, false>(cq, co0[16], RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); /* h0 行1 (全1) */ \
                AscendC::Cast<float, int32_t, false>(cr, co0[16 * 256], RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); /* h1 行0 */ \
                AscendC::Cast<float, int32_t, false>(cs2, co0[16 * 256 + 16], RoundMode::CAST_NONE, FULL, (uint8_t)NI, cps); /* h1 行1 */ \
                AscendC::SetVectorMask<float>(FULL, FULL); \
                LocalTensor<half> mh_ = qb_[nfr2 * 512].ReinterpretCast<half>(); \
                LocalTensor<half> mb_ = qb_[nfr2 * 512 + NI * 64].ReinterpretCast<half>(); \
                AscendC::Cast<float, half, false>(sf, mh_[gi_ * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); \
                AscendC::Cast<float, half, false>(bf, mb_[gi_ * 4 * NI * 16], RoundMode::CAST_NONE, FULL, (uint8_t)NI, cp8); \
                AscendC::PipeBarrier<PIPE_V>(); \
                float m0_ = gi_ ? 0.0625f : 1.0f; /* 1/4^(2gi) */ \
                AscendC::Muls<float, false>(cq, cq, -128.0f, FULL, (uint8_t)(NI / 4), cpa); \
                AscendC::Muls<float, false>(cs2, cs2, -128.0f, FULL, (uint8_t)(NI / 4), cpa); \
                AscendC::Mul<float, false>(sf, sf, xa[g_ * 8], FULL, (uint8_t)(NI / 4), bmk); \
                AscendC::PipeBarrier<PIPE_V>(); \
                AscendC::Add<float, false>(cp, cp, cq, FULL, (uint8_t)(NI / 4), bpp); \
                AscendC::Add<float, false>(cr, cr, cs2, FULL, (uint8_t)(NI / 4), bpp); \
                AscendC::Muls<float, false>(sf, sf, m0_, FULL, (uint8_t)(NI / 4), cpa); \
                AscendC::PipeBarrier<PIPE_V>(); \
                AscendC::Muls<float, false>(cr, cr, 0.25f, FULL, (uint8_t)(NI / 4), cpa); \
                AscendC::PipeBarrier<PIPE_V>(); \
                AscendC::Add<float, false>(cp, cp, cr, FULL, (uint8_t)(NI / 4), bpp); \
                AscendC::PipeBarrier<PIPE_V>(); \
                AscendC::MulAddDst<float, float, false>(acc, cp, sf, FULL, (uint8_t)(NI / 4), bpp); \
                AscendC::PipeBarrier<PIPE_V>(); \
                for (int j_ = 0; j_ < 4; j_++) { \
                    AscendC::Mul<float, false>(bf[j_ * NI * 16], bf[j_ * NI * 16], xa[(1 + j_) * 16 * 8 + g_ * 8], FULL, (uint8_t)(NI / 4), bmk); \
                    AscendC::Add<float, false>(acc, acc, bf[j_ * NI * 16], FULL, (uint8_t)(NI / 4), bpp); \
                } \
            } \
            AscendC::SetVectorMask<half>(FULL, FULL); \
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); \
        }
        for (int sp = 0; sp < NSP; sp++) {
            int p = sp & 1;
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
            AscendC::DataCopy(qb, gw[s_tbl[sp] + (uint64_t)core * 3 * spb + (uint64_t)b * spb], spb);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            if (npend == 2) { // 先 drain 最老的 (槽即将复用)
                DRAIN2G(pgq[0][0], pgq[0][1]);
                pgq[0][0] = pgq[1][0];
                pgq[0][1] = pgq[1][1];
                npend = 1;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            for (int j = 0; j < 4; j++) { // 平面 j = (组 j/2, 半 j%2): And -> L1 -> L0B -> m=2 mmad (k=64, 行0=x 行1=全1)
                int p2 = j & 1, slot = p * 4 + j;
                LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[j * 16], FULL, (uint8_t)(nfr2 * 2), bmk);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::DataCopy(l1[p2 * 32768], wbx, nfr2 * 512);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::LoadData(l0b[p2 * 32768], l1[p2 * 32768], AscendC::LoadData2DParams(0, (uint16_t)nfr2, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[slot]);
                AscendC::MmadParams mm(2, 256, 64, 0, false, true);
                AscendC::Mmad(l0c[slot * 16 * 256], l0a[(uint64_t)(sp * 4 + j) * 1024], l0b[p2 * 32768], mm); // 行0 = C0 (xu), 行1 = C1 (全 1)
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[slot]);
            }
            pgq[npend][0] = sp;
            pgq[npend][1] = p;
            npend++;
        }
        for (int i = 0; i < npend; i++) DRAIN2G(pgq[i][0], pgq[i][1]);
#undef DRAIN2G
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)core * nr + b * 256], acc, 256);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
    }
    for (int i = 0; i < 8; i++) AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// ==================== W4A8 对称 decode kernels (bits=4, 12 芯, 64 粒度切分) ====================
// 格式 mimo_int4_g128_v3: w = s*(nib-8) (nib 4bit 无符号; gate/up s fp16@g128, down s fp16@g64); 布局/推导见 notes/w4_12chip.md
// y_g = (s*mult)*( sx_g*(C0 - 128*C1) + XS_g ): C0 = mmad(xu 行), C1 = mmad(全1 行) = Σnib(*16 hi 平面), mult = lo 1 / hi 1/16
//   gu: XS_g = -8*Σ_j(sx*Sxj) (xaux 4 个 per-32 平面求和, 片上一次预计算); down 每 64 段 2 个 k=32 半: XS = haux 平面 1+half
// 每核列宽 w = widths[core] ∈ {128,192} (NI = w/16); 专家槽基 = widths/64 前缀和 (hrep/haux/hall 槽号)

// gate+up (每核独吞一专家, 行数 w) + 尾部 silu*路由权 + qx8(h, per-64) -> hrep (槽=64 值)/haux (3 平面 [24 槽][8]: sx64 | -8*P32h0 | -8*P32h1)
// y 调试布局 [8][512] (gate @0..w, up @256..256+w); hall 调试 [Σ槽*64]
extern "C" __global__ __aicore__ void k_gemm_w4gu2(GM_ADDR w, GM_ADDR tbl, GM_ADDR widths, GM_ADDR xrep, GM_ADDR xaux, GM_ADDR y, GM_ADDR wv, GM_ADDR hall, GM_ADDR hrep, GM_ADDR haux, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 234 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int core = (int)AscendC::GetBlockIdx();
    int KS = k / 128, SP = k / 256; // k=6144: KS=48, SP=24
    const int KH = 2; // x m=2 布局 2048B/组, k 分两半装 L0A (同 w2gu2)
    int khalf = k / KH, KSH = KS / KH;
    // UB: qbuf 2x50688 (gate+up 双包聚合) | wb 50688 (单缓冲整片 And) | co [2NI fractal] | cp/cq/sf [2NI*16] | 其余沿用 w2gu2 偏移
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[50688];
    LocalTensor<uint8_t> wb0 = ub[101376];
    LocalTensor<int32_t> co0 = ub[152064].ReinterpretCast<int32_t>();
    LocalTensor<float> cp = ub[176640].ReinterpretCast<float>(); // [gate NI*16 | up NI*16]
    LocalTensor<float> cq = ub[178176].ReinterpretCast<float>();
    LocalTensor<float> sf = ub[179712].ReinterpretCast<float>(); // 组 gi=0 的 s
    LocalTensor<float> sf2 = ub[181248].ReinterpretCast<float>(); // 组 gi=1 的 s
    LocalTensor<float> acc = ub[192512].ReinterpretCast<float>(); // 块 0 (gate)
    LocalTensor<float> xs = ub[196608].ReinterpretCast<float>(); // [KS][8] = -8*Σ 4 平面
    LocalTensor<float> bft = ub[198656].ReinterpretCast<float>(); // drain 临时 [2NI*16]
    LocalTensor<float> xa = ub[200704].ReinterpretCast<float>(); // 5 平面 [KS][8]
    LocalTensor<float> acc1 = ub[208384].ReinterpretCast<float>(); // 块 1 (up)
    LocalTensor<uint16_t> mk = ub[209920].ReinterpretCast<uint16_t>(); // 2 掩码 x16
    LocalTensor<float> ytl = ub[210048].ReinterpretCast<float>(); // [g 256|u 256] (仅前 w 有效)
    LocalTensor<float> wvl = ub[212096].ReinterpretCast<float>(); // [8] 路由权
    GlobalTensor<uint8_t> gw, gx, gr2;
    GlobalTensor<float> ga, gy, gwv, gh2, ga2;
    gx.SetGlobalBuffer((__gm__ uint8_t*)xrep, (uint64_t)k + 1024);
    ga.SetGlobalBuffer((__gm__ float*)xaux, (uint64_t)KS * 8 * 5);
    gy.SetGlobalBuffer((__gm__ float*)y, 8 * 512);
    gwv.SetGlobalBuffer((__gm__ float*)wv, 8);
    gh2.SetGlobalBuffer((__gm__ float*)hall, 2048);
    gr2.SetGlobalBuffer((__gm__ uint8_t*)hrep, 32 * 1024);
    ga2.SetGlobalBuffer((__gm__ float*)haux, 3 * 24 * 8);
    db_gate(flags, gate_seq);
    int wds[8];
    {
        GlobalTensor<int32_t> gwd;
        gwd.SetGlobalBuffer((__gm__ int32_t*)widths, 8);
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gwd);
        for (int i = 0; i < 8; i++) wds[i] = (int)*((__gm__ volatile int32_t*)widths + i);
    }
    int wc = wds[core], NI = wc / 16, nfr = 4 * NI, ng = wc / 64;
    int sbase = 0; // 本专家槽基 (64 槽)
    for (int i = 0; i < core; i++) sbase += wds[i] / 64;
    uint64_t spb = (uint64_t)nfr * 512 + (uint64_t)NI * 64;
    uint64_t boff;
    {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl + core);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        boff = (uint64_t)*((__gm__ volatile int64_t*)tbl + core);
    }
    gw.SetGlobalBuffer((__gm__ uint8_t*)w + boff, 2 * (uint64_t)SP * spb);
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0F0F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::DataCopy(xa, ga, KS * 8 * 5);
    AscendC::DataCopy(wvl, gwv, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    { // XS 预计算: xs[g] = -8 * (平面1+2+3+4)
        AscendC::Add(xs, xa[KS * 8], xa[2 * KS * 8], KS * 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(xs, xs, xa[3 * KS * 8], KS * 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(xs, xs, xa[4 * KS * 8], KS * 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(xs, xs, -8.0f, KS * 8);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0);
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32);
    AscendC::TEventID eq[2], eqf[2], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2], ec[2], ecf[2];
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>();
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(acc, 0.0f, 256);
    AscendC::Duplicate(acc1, 0.0f, 256);
    AscendC::PipeBarrier<PIPE_V>();
    {
        int pg[2][3], npend = 0; // 待 drain 组队列 {g, gi, qbuf 奇偶}, 滞后 2 组发射 (一组 = gate+up 两个 mmad)
// drain: acc += (C0_gate-128*C1)*(s*mult*sx_g) + (s*mult 原始)*XS_g, acc1 同理 (up 半); cp/sf 布局 [gate NI*16 | up NI*16]
// 放行部分 (无 M 依赖, 提到下一 sp 的 And 之前): 把两组的 gate/up s 全部 cast 出来, 立即放行 qbuf
#define RELEASE4(qp_) { \
            LocalTensor<uint8_t> qb_ = (qp_) ? qbuf1 : qbuf0; \
            AscendC::Cast<float, half, false>(sf, qb_[nfr * 512].ReinterpretCast<half>(), RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); /* gi0 gate s */ \
            AscendC::Cast<float, half, false>(sf[NI * 16], qb_[spb + nfr * 512].ReinterpretCast<half>(), RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); /* gi0 up s */ \
            AscendC::Cast<float, half, false>(sf2, qb_[nfr * 512 + NI * 32].ReinterpretCast<half>(), RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); /* gi1 gate s */ \
            AscendC::Cast<float, half, false>(sf2[NI * 16], qb_[spb + nfr * 512 + NI * 32].ReinterpretCast<half>(), RoundMode::CAST_NONE, FULL, (uint8_t)(NI / 4), cp8); /* gi1 up s */ \
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[qp_]); /* 提前放行 qbuf, 不让后续 DMA 等整个 drain */ \
        }
#define DRAIN4(g_, gi_) { \
            LocalTensor<float> sfx = (gi_) ? sf2 : sf; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[gi_]); \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::DataCopy(co0, l0c[(gi_) * 2 * NI * 256], AscendC::DataCopyParams(1, (uint16_t)(2 * NI), 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[gi_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co0, RoundMode::CAST_NONE, FULL, (uint8_t)(2 * NI), cps); /* C fractal 行0 */ \
            AscendC::Cast<float, int32_t, false>(cq, co0[16], RoundMode::CAST_NONE, FULL, (uint8_t)(2 * NI), cps); /* 行1 (全1) */ \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(bft, sfx, xs[(g_) * 8], FULL, (uint8_t)(NI / 2), bmk); /* 加性项用原始 s (mult 只作用于 C) */ \
            AscendC::Muls<float, false>(cq, cq, -128.0f, FULL, (uint8_t)(NI / 2), cpa); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(sfx, sfx, xa[(g_) * 8], FULL, (uint8_t)(NI / 2), bmk); \
            AscendC::Add<float, false>(cp, cp, cq, FULL, (uint8_t)(NI / 2), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            if ((gi_) == 1) AscendC::Muls<float, false>(sfx, sfx, 0.0625f, FULL, (uint8_t)(NI / 2), cpa); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::MulAddDst<float, float, false>(acc, cp, sfx, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::MulAddDst<float, float, false>(acc1, cp[NI * 16], sfx[NI * 16], FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(acc, acc, bft, FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::Add<float, false>(acc1, acc1, bft[NI * 16], FULL, (uint8_t)(NI / 4), bpp); \
            AscendC::SetVectorMask<half>(FULL, FULL); \
        }
        int seq = 0;
        for (int h = 0; h < KH; h++) {
            { // 紧凑 xu/全1 散射进 L1 fractal 行0/行1, LoadData 入 L0A (同 w2gu2)
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int c = 0; c < 4; c++) {
                    AscendC::DataCopy(l1[131072 + c * 512], gx[(uint64_t)h * khalf + c * 32], AscendC::DataCopyParams((uint16_t)KSH, 1, 3, 63));
                    AscendC::DataCopy(l1[131072 + c * 512 + 32], gx[(uint64_t)k], AscendC::DataCopyParams((uint16_t)KSH, 1, 0, 63));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(KSH * 4), 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (int sl = 0; sl < SP / KH; sl++) {
                int sp = h * (SP / KH) + sl, p = (seq++) & 1;
                LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
                AscendC::DataCopy(qb, gw[(uint64_t)sp * spb], AscendC::DataCopyParams(2, (uint16_t)(spb / 32), (uint16_t)((SP - 1) * spb / 32), 0)); // gate+up 双包聚合
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                if (npend == 2) RELEASE4(pg[0][2]); // 上一 sp 的 meta 先全部 cast + 放行 qbuf (重活仍滞后)
                for (int gi = 0; gi < 2; gi++) { // 组 2sp+gi: 整片 And -> L1 (跳 meta) -> L0B -> gate/up 两个 mmad
                    int g = 2 * sp + gi, gh = g - h * KSH;
                    if (npend == 2) {
                        DRAIN4(pg[0][0], pg[0][1]);
                        for (int q2 = 0; q2 < 3; q2++) pg[0][q2] = pg[1][q2];
                        npend = 1;
                    }
                    if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[0]);
                    AscendC::And<uint16_t, false>(wb0.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[gi * 16], FULL, (uint8_t)(2 * spb / 256), bmk);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[gi]);
                    AscendC::DataCopy(l1[gi * 49152], wb0, AscendC::DataCopyParams(2, (uint16_t)(nfr * 16), (uint16_t)(NI * 2), 0)); // 两包权重体, 跳过包尾 meta
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[0]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[gi]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[gi]);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[0]);
                    AscendC::LoadData(l0b, l1[gi * 49152], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                    AscendC::LoadData(l0b[nfr * 512], l1[gi * 49152 + nfr * 512], AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[gi]);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[gi]);
                    AscendC::MmadParams mm(2, (uint16_t)wc, 128, 0, false, true);
                    AscendC::Mmad(l0c[(uint64_t)gi * 2 * NI * 256], l0a[(uint64_t)gh * 2048], l0b, mm); // gate
                    AscendC::Mmad(l0c[(uint64_t)gi * 2 * NI * 256 + (uint64_t)NI * 256], l0a[(uint64_t)gh * 2048], l0b[nfr * 512], mm); // up
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[0]);
                    AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[gi]);
                    pg[npend][0] = g;
                    pg[npend][1] = gi;
                    pg[npend][2] = p;
                    npend++;
                }
            }
        }
        if (npend == 2) RELEASE4(pg[0][2]); // 收尾: 末 sp 的 meta cast + 放行
        for (int i = 0; i < npend; i++) DRAIN4(pg[i][0], pg[i][1]);
#undef DRAIN4
#undef RELEASE4
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(uint64_t)core * 512], acc, 256);
        AscendC::DataCopy(gy[(uint64_t)core * 512 + 256], acc1, 256);
        AscendC::Adds(ytl, acc, 0.0f, 256);
        AscendC::Adds(ytl[256], acc1, 0.0f, 256);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    { // ---- 融合尾部: silu(g)*u 过 f16 x 路由权 -> qx8(h, per-64) -> hrep ng 槽 + haux 3 平面 ----
        LocalTensor<float> hf = ub[212992].ReinterpretCast<float>(); // [w] f32 (量化段借放 i32)
        LocalTensor<float> abt = ub[214016].ReinterpretCast<float>(); // [w] f32
        LocalTensor<float> m64t = ub[215040].ReinterpretCast<float>(); // [ng][8] (兼作 sinvd)
        LocalTensor<half> xht = ub[216064].ReinterpretCast<half>(); // [w] half
        LocalTensor<uint8_t> xut = ub[217088]; // [w] u8
        LocalTensor<float> sct = ub[218112].ReinterpretCast<float>();
        LocalTensor<float> amax = sct, sx = sct[64], c127 = sct[128], ttv = sct[192];
        LocalTensor<float> s8t = ub[220160].ReinterpretCast<float>(); // [w/8] per-8 和
        LocalTensor<float> auxb = ub[221184].ReinterpretCast<float>(); // [3 平面][ng][8]
        AscendC::Muls(abt, ytl, -1.0f, wc); // silu(g) = g/(1+exp(-g))
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(abt, abt, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(abt, abt, 1.0f, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(hf, ytl, abt, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(hf, hf, ytl[256], wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt.ReinterpretCast<half>(), hf, RoundMode::CAST_NONE, wc); // 过 f16 与 GPU 的 h16 一致, 再乘 w
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hf, abt.ReinterpretCast<half>(), RoundMode::CAST_NONE, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(hf, hf, wvl.GetValue(core), wc);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gh2[sbase * 64], hf, wc); // h_all 写出 (调试对照)
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetVectorMask<float>(FULL, FULL);
        AscendC::Abs(abt, hf, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float>(m64t, abt, ng, 64, 1, 1, 8); // [ng][8]
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float>(amax, m64t, 1, ng * 8, 1, 1, 8); // [ng]
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(amax, amax, 1e-30f, ng);
        AscendC::Duplicate(c127, 127.0f, ng);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(sx, amax, 1.0f / 127.0f, ng);
        AscendC::Div(ttv, c127, amax, ng); // sinv
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(m64t, ttv, 1, AscendC::BrcbRepeatParams(1, 8)); // sinvd [ng][8]
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul<float, false>(abt, hf, m64t, FULL, (uint8_t)ng, AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1)); // 每 rep 64 值 x 本段 sinv
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hf.ReinterpretCast<int32_t>(), abt, RoundMode::CAST_RINT, wc); // hf 已消费, 借放 i32
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt, hf.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(abt, abt, 128.0f, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xht, abt, RoundMode::CAST_NONE, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xut, xht, RoundMode::CAST_NONE, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xht, xut, RoundMode::CAST_NONE, wc); // u8 -> half, 求子段和
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(abt, xht, RoundMode::CAST_NONE, wc);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float>(s8t, abt, ng, 64, 1, 1, 8); // [w/8] per-8 和 (xu 域)
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int g2 = 0; g2 < ng; g2++) { // 标量汇总: 平面 [sx64 | -8*P32h0 | -8*P32h1], P32 = sx64*(Σ32 xu - 4096)
            float sxv = sx.GetValue(g2);
            for (int d = 0; d < 8; d++) auxb.SetValue(g2 * 8 + d, sxv);
            for (int j = 0; j < 2; j++) {
                float s32 = 0;
                for (int i = 0; i < 4; i++) s32 += s8t.GetValue(g2 * 8 + j * 4 + i);
                float pv = -8.0f * sxv * (s32 - 4096.0f);
                for (int d = 0; d < 8; d++) auxb.SetValue((1 + j) * ng * 8 + g2 * 8 + d, pv);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int pl = 0; pl < 3; pl++) AscendC::DataCopy(ga2[pl * 24 * 8 + sbase * 8], auxb[pl * ng * 8], ng * 8); // 本专家 ng 槽的平面条目
        for (int q = 0; q < ng; q++) AscendC::DataCopy(gr2[(uint64_t)(sbase + q) * 1024], xut[q * 64], AscendC::DataCopyParams(2, 1, 0, 15)); // hrep 槽: 两个 fractal 的行0 各 32B
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// down 组合 gemv (W4, s@g64): 每核 768 行 x 8 专家 x 各自 w/64 个段; 每轮一个段: 跨 3 块聚合 DMA (26112B) -> 整片 And 2 平面
// -> 每平面 1 次 L1 拷贝 (跳 meta) + 1 次 LoadData (48 fractal) + 3 个 n=256 k=32 mmad -> 两半平面批量 drain (96 fractal 行一次 Cast)
// tbl[i] = 专家 i 的 down 基址; widths[i] = 专家 i 本芯列宽; A = hrep (槽 x1024B, L0A 常驻); y[n] f32 partial
extern "C" __global__ __aicore__ void k_gemm_w4sp(GM_ADDR w, GM_ADDR tbl, GM_ADDR widths, GM_ADDR hrep, GM_ADDR haux, GM_ADDR y, int32_t n, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 234 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int nr = n / cores; // 768
    const int NSP = 8; // 专家数
    const uint64_t spb = 16 * 512 + 512; // 8704 每 (块,段) 包
    // UB: qbuf 3x26624 (段聚合片 26112 = 3 块包, 3 级预取让 DMA 不断流) | wb 2x26624 (整片 And) | co [48 fractal] 48KB | cp/cq/sfv/sf0/sf1/pt | t8 | xa 2304 | mk 96
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[26624], qbuf2 = ub[53248];
    LocalTensor<uint8_t> wb0 = ub[79872], wb1 = ub[106496];
    LocalTensor<int32_t> co0 = ub[133120].ReinterpretCast<int32_t>(); // [48*256]
    LocalTensor<float> acc = ub[204800].ReinterpretCast<float>(); // [768]
    LocalTensor<float> cp = ub[207872].ReinterpretCast<float>(); // [2 半][768]
    LocalTensor<float> cq = ub[214016].ReinterpretCast<float>(); // [2 半][768]
    LocalTensor<float> sfv = ub[220160].ReinterpretCast<float>(); // [768] s64 列向量
    LocalTensor<float> sf0 = ub[223232].ReinterpretCast<float>(); // s64*sx64
    LocalTensor<float> sf1 = ub[226304].ReinterpretCast<float>(); // s64*sx64/16
    LocalTensor<float> pt = ub[229376].ReinterpretCast<float>(); // s64*(P0+P1)
    LocalTensor<float> t8 = ub[232448].ReinterpretCast<float>(); // [8] P0+P1 标量块
    LocalTensor<float> xa = ub[232704].ReinterpretCast<float>(); // 3 平面 [24][8] = 2304B
    LocalTensor<uint16_t> mk = ub[235008].ReinterpretCast<uint16_t>();
    GlobalTensor<uint8_t> gw, gr;
    GlobalTensor<float> ga, gy;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull); // 绝对寻址, 每专家基址查表
    gr.SetGlobalBuffer((__gm__ uint8_t*)hrep, 32 * 1024);
    ga.SetGlobalBuffer((__gm__ float*)haux, 3 * 24 * 8);
    gy.SetGlobalBuffer((__gm__ float*)y, n);
    db_gate(flags, gate_seq);
    uint64_t s_tbl[NSP];
    int wds[NSP], ub0[NSP], S = 0;
    {
        GlobalTensor<int64_t> gt;
        gt.SetGlobalBuffer((__gm__ int64_t*)tbl, NSP);
        AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gt);
        GlobalTensor<int32_t> gwd;
        gwd.SetGlobalBuffer((__gm__ int32_t*)widths, NSP);
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(gwd);
        for (int i = 0; i < NSP; i++) {
            s_tbl[i] = (uint64_t)*((__gm__ volatile int64_t*)tbl + i);
            wds[i] = (int)*((__gm__ volatile int32_t*)widths + i);
            ub0[i] = S;
            S += wds[i] / 64;
        }
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::Duplicate(mk, (uint16_t)0x0F0F, 16);
    AscendC::Duplicate(mk[16], (uint16_t)0xF0F0, 16);
    AscendC::Duplicate(mk[32], (uint16_t)16, 16); // lo 平面 x16 乘数
    AscendC::DataCopy(xa, ga, 3 * 24 * 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    { // hrep -> L1 -> L0A 常驻 (S 槽 x 2 fractal: 行0 = xu, 行1 = 全 1)
        AscendC::DataCopy(l1[131072], gr, S * 1024);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::LoadData(l0a, l1[131072], AscendC::LoadData2DParams(0, (uint16_t)(S * 2), 1, 0, 0, false, 0));
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0);
    AscendC::BinaryRepeatParams bpp(1, 1, 1, 8, 8, 8);
    AscendC::UnaryRepeatParams cp8(1, 1, 8, 4);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    AscendC::UnaryRepeatParams cps(1, 1, 2, 32);
    AscendC::TEventID eq[3], eqf[3], ewb[2], ewbf[2], ebl[2], eblf[2], em[2], emf[2];
    AscendC::TEventID ec[4], ecf[4]; // L0C 3 槽按轮 mod 3 (滞后 drain 不与下一段 mmad 抢槽)
    for (int i = 0; i < 2; i++) {
        eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ewb[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ewbf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        em[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
        emf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
    }
    for (int i = 0; i < 4; i++) {
        ec[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>();
        ecf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[i]);
    }
    eq[2] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>(); // 第 3 级 qbuf
    eqf[2] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[2]);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(acc, 0.0f, 768);
    AscendC::PipeBarrier<PIPE_V>();
    int pgq[2][2], npend = 0; // 待 drain {槽号 slot, 轮奇偶 par} (一轮 = 一个段, 6 个 mmad 在 L0C 原位累加成 48 fractal)
// 一轮 (段, 槽 sl_) 的批量 drain: lo 平面已 x16 与 hi 同量纲, 整段单 scale
// acc[768] += (C0-128*C1)*(s64*sx64[sl]/16) + s64*(P0[sl]+P1[sl])
#define DRAIN1S(sl_, par_) { \
            LocalTensor<uint8_t> qb_ = (par_) == 0 ? qbuf0 : ((par_) == 1 ? qbuf1 : qbuf2); \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            for (int b_ = 0; b_ < 3; b_++) /* 三块包尾的 s64 meta -> sfv[768]; 这是 drain 唯一读 qbuf 的地方 */ \
                AscendC::Cast<float, half, false>(sfv[b_ * 256], qb_[b_ * 8704 + 8192].ReinterpretCast<half>(), RoundMode::CAST_NONE, FULL, (uint8_t)4, cp8); \
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eqf[par_]); /* 提前放行 qbuf, 不让后续 DMA 等整个 drain */ \
            AscendC::DataCopyEnhancedParams ep_; \
            ep_.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX; \
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(ecf[par_]); \
            AscendC::DataCopy(co0, l0c[(par_) * 12288], AscendC::DataCopyParams(1, 48, 0, 0), ep_); \
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ec[par_]); \
            AscendC::SetVectorMask<float>(0, 0xFFFF); \
            AscendC::Cast<float, int32_t, false>(cp, co0, RoundMode::CAST_NONE, FULL, (uint8_t)48, cps); /* 48 fractal 行0 */ \
            AscendC::Cast<float, int32_t, false>(cq, co0[16], RoundMode::CAST_NONE, FULL, (uint8_t)48, cps); /* 行1 (全1) */ \
            AscendC::SetVectorMask<float>(0, 0xFF); \
            AscendC::Add<float, false>(t8, xa[24 * 8 + (sl_) * 8], xa[2 * 24 * 8 + (sl_) * 8], FULL, 1, bpp); /* P0+P1 */ \
            AscendC::Muls<float, false>(t8[8], xa[(sl_) * 8], 0.0625f, FULL, 1, cpa); /* sx64/16 */ \
            AscendC::SetVectorMask<float>(FULL, FULL); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Muls<float, false>(cq, cq, -128.0f, FULL, (uint8_t)12, cpa); \
            AscendC::Mul<float, false>(sf0, sfv, t8[8], FULL, (uint8_t)12, bmk); \
            AscendC::Mul<float, false>(pt, sfv, t8, FULL, (uint8_t)12, bmk); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(cp, cp, cq, FULL, (uint8_t)12, bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Mul<float, false>(cp, cp, sf0, FULL, (uint8_t)12, bpp); \
            AscendC::PipeBarrier<PIPE_V>(); \
            AscendC::Add<float, false>(acc, acc, cp, FULL, (uint8_t)12, bpp); \
            AscendC::Add<float, false>(acc, acc, pt, FULL, (uint8_t)12, bpp); \
            AscendC::SetVectorMask<half>(FULL, FULL); \
        }
    int t = 0;
    for (int e = 0; e < NSP; e++) {
        int u = wds[e] / 64;
        uint64_t gb_ = s_tbl[e] + (uint64_t)core * 3 * u * spb;
        for (int seg = 0; seg < u; seg++) {
            int p = t % 3;
            LocalTensor<uint8_t> qb = p == 0 ? qbuf0 : (p == 1 ? qbuf1 : qbuf2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[p]);
            AscendC::DataCopy(qb, gw[gb_ + (uint64_t)seg * spb], AscendC::DataCopyParams(3, 272, (uint16_t)((u - 1) * 272), 0)); // 聚合 3 块的本段包
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            if (npend == 2) { // 先 drain 最老的 (槽即将复用)
                DRAIN1S(pgq[0][0], pgq[0][1]);
                pgq[0][0] = pgq[1][0];
                pgq[0][1] = pgq[1][1];
                npend = 1;
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eq[p]);
            for (int h = 0; h < 2; h++) { // 半平面 h = 段内 k [h*32, h*32+32): 整片 And (lo 再 x16 对齐 hi) -> L1 (跳 meta) -> L0B
                int p2 = h;
                LocalTensor<uint8_t> wbx = p2 ? wb1 : wb0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::And<uint16_t, false>(wbx.ReinterpretCast<uint16_t>(), qb.ReinterpretCast<uint16_t>(), mk[h * 16], FULL, (uint8_t)102, bmk);
                if (h == 0) { // lo 平面 x16 (And 后高 nibble 为 0, int16 乘法不跨字节), 与 hi 平面同量纲
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul<int16_t, false>(wbx.ReinterpretCast<int16_t>(), wbx.ReinterpretCast<int16_t>(), mk[32].ReinterpretCast<int16_t>(), FULL, (uint8_t)102, bmk);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ewb[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::DataCopy(l1[p2 * 24576], wbx, AscendC::DataCopyParams(3, 256, 16, 0)); // 每块 8192B 权重, 跳过包尾 512B meta
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ewbf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ebl[p2]);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[p2]);
                AscendC::LoadData(l0b[p2 * 24576], l1[p2 * 24576], AscendC::LoadData2DParams(0, (uint16_t)48, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[p2]);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(em[p2]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(em[1]);
            AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[p]);
            AscendC::MmadParams mi(2, 256, 32, 0, false, true), ma(2, 256, 32, 0, false, false); // ma 在 C 上累加
            for (int b2 = 0; b2 < 3; b2++) {
                AscendC::Mmad(l0c[p * 12288 + b2 * 4096], l0a[(uint64_t)(ub0[e] + seg) * 1024], l0b[b2 * 8192], mi); // lo 半 (x16), 行0 = C0 (xu), 行1 = C1 (全 1)
                AscendC::Mmad(l0c[p * 12288 + b2 * 4096], l0a[(uint64_t)(ub0[e] + seg) * 1024 + 512], l0b[24576 + b2 * 8192], ma); // hi 半累加
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[0]);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(emf[1]);
            AscendC::SetFlag<AscendC::HardEvent::M_V>(ecf[p]);
            pgq[npend][0] = ub0[e] + seg;
            pgq[npend][1] = p;
            npend++;
            t++;
        }
    }
    for (int i = 0; i < npend; i++) DRAIN1S(pgq[i][0], pgq[i][1]);
#undef DRAIN1S
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gy[(uint64_t)core * nr], acc, 768);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ewbf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(emf[i]);
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eqf[2]);
    for (int i = 0; i < 4; i++) AscendC::WaitFlag<AscendC::HardEvent::V_M>(ec[i]);
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// ==================== prefill 批量专家 FFN (chunk T<=4096 = PF_T, fp16) ====================
// 移植 glm5.3-mixed k_pf_gu/k_pf_down (阶段结构/事件/x打包/hp池/写出完全同构), 反量化换 W2 affine: w = u*s + b (half 域)
// gu 包字节 (repack_w2): fractal (t,ni) 字节 32r+2n+p = Σ_gi crumb(组 4sp+gi, k=t*32+p*16+r)<<2gi
//   组 g=4sp+gi 的 fp16 B fractal ki = 2t+p (8 ki/组, k=ki*16+r); 平面 (gi,p) And 掩码 (0x0003/0x0300)<<2gi, 值 = u*4^gi*256^p
//   0xC000 平面含 i16 符号位: 拆 0x4000/0x8000 两次 And 相减 (同 glm hi 奇平面); Muls 2^-(2gi+8p) 还原 u (全程整数精确)
//   w = u*s + b: Mul s (s 复制成 [4t][NI][16] 每 rep 前进) + Add b (meta [gi][4t][NI][16] 天然就是 rep 序, 直接当 src1)
// down 半组包: fractal (t,ni) t<2, 平面 j: 组 g 由平面 2g(半0)/2g+1(半1) 各出 4 ki (ki = half*4+2t+p), b 子段序 [2half+t] 也天然连续
// 数值: u*s 一次 RNE + 加 b 一次 RNE (u∈{0,1,2} 时乘法精确); s/b 次正规已在 repack 钳 0

namespace {

constexpr int PF_T = 4096, PF_MC = 64, PF_NEXP = 384;
constexpr uint64_t PF_XP = 48ull * 4 * 4096, PF_YG = (uint64_t)PF_MC * 512 * 4;
constexpr uint64_t PF_XS = 12ull * 4 * 512; // x per-32 子段和 fractal 池 [12 sp][M1][16m][16seg] half (b 项 mmad 的 A)
constexpr uint64_t PF_SCR = PF_XP + PF_YG + PF_XS; // 每核 x 打包区 + yg + 子段和
constexpr uint64_t PF_SPB_GU = 43008, PF_GUBLK = 12 * PF_SPB_GU, PF_SPB_DN = 21504;
constexpr uint64_t PF_GU_B = 2 * PF_GUBLK, PF_EXPB = PF_GU_B + 8 * 3 * PF_SPB_DN; // 1548288 (与 npu.h EXP_BYTES 一致)
// gu UB 布局 (NI=16, nfr=64): qbuf 2x43008 | ti 32K | t2 32K | se 32K | so 32K | sd 2K | mk/etl/hofl/tixl/wvl
// 块尾借用: co @UB_TI (64KB, 平面区已消费), rm 借 qbuf (ewrf 挡下一次 MTE2); 阶段1 xg@0+stg@98304, 阶段3 @0 起 (PIPE_ALL 分隔)
constexpr uint32_t PG_TI = 86016, PG_T2 = 118784, PG_SE = 151552, PG_SO = 184320, PG_SD = 217088;
constexpr uint32_t PG_MK = 219648, PG_ETL = 220160, PG_HOFL = 223232, PG_TIXL = 224768, PG_WVL = 225024, PG_CO = 86016;
// down UB 布局 (nfr2=32): qbuf 2x21504 | ti/t2/se/so 各 16K | sd 1K | meta | co 64K 独立 | rm 借 qbuf 每 mi 16K
constexpr uint32_t PD_TI = 43008, PD_T2 = 59392, PD_SE = 75776, PD_SO = 92160, PD_SD = 108544;
constexpr uint32_t PD_MK = 109600, PD_ETL = 110112, PD_HOFL = 113184, PD_TIXL = 114720, PD_CO = 114976;

struct PfEv { // pf_gemm16 的事件集 (kernel 内分配一次, 调用内部 set/wait 平衡); epk 为 x 打包专用
    AscendC::TEventID eq[2], eqf[2], ewh[2], ewf[2], ebl[2], eblf[2], exa[2], exaf[2], em, emf, emv, epk, epkf;
    AscendC::TEventID ewr, ewrf; // 写出链: 转置(V)->写(MTE3), 写(MTE3)->下一块权重预取(MTE2)
};

__aicore__ inline void pf_ev_alloc(PfEv& ev) {
    for (int i = 0; i < 2; i++) {
        ev.eq[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
        ev.eqf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
        ev.ewh[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.ewf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ev.ebl[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        ev.eblf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
        ev.exa[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        ev.exaf[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    }
    ev.em = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    ev.emf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    ev.emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    ev.epk = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.epkf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
    ev.ewr = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    ev.ewrf = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
}

// 掩码表 (每槽 16 u16 = 32B): 槽 2gi+p = 平面掩码, 槽 7/8 = 0x4000/0x8000 (0xC000 拆分), 槽 9 = 全 1 (打包用)
__aicore__ inline void pf_mk_init(LocalTensor<uint16_t>& mk) {
    const uint16_t mv[10] = {0x0003, 0x0300, 0x000C, 0x0C00, 0x0030, 0x3000, 0x00C0, 0x4000, 0x8000, 0xFFFF};
    for (int i = 0; i < 10; i++) AscendC::Duplicate(mk[i * 16], mv[i], 16);
}

// 一个平面的 W2 -> fp16 affine 反量化: dst = ((And(qbu,mask) 转 half) * 2^-shift) * sd + bd
// nrep = 平面 u16 lane 数/128; nfr = byte fractal 数 (sd/bd 的 rep 数); spc = 1 走 0x4000/0x8000 拆分路径
__aicore__ inline void w2f_plane(LocalTensor<half>& dst, LocalTensor<uint16_t>& qbu, LocalTensor<uint16_t>& mk, int mki, int spc,
                                 float pw, LocalTensor<half>& sd, LocalTensor<half>& bd, LocalTensor<int16_t>& ti, LocalTensor<half>& t2,
                                 int nrep, int nfr) {
    AscendC::BinaryRepeatParams bmk(1, 1, 0, 8, 8, 0);
    AscendC::BinaryRepeatParams bph(1, 1, 1, 8, 8, 8);
    AscendC::BinaryRepeatParams bsc(1, 1, 0, 16, 16, 1); // rep = 半 fractal (128 half), src1 每 rep 前进 32B
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    if (!spc) {
        AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk[mki * 16], FULL, (uint8_t)nrep, bmk);
        AscendC::Cast<half, int16_t, false>(dst, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
    } else { // 0xC000: And 结果的 i16 符号位在 0x8000, 拆两平面相减 (bit0*16384 + bit1*32768, half 精确)
        AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk[7 * 16], FULL, (uint8_t)nrep, bmk);
        AscendC::Cast<half, int16_t, false>(t2, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
        AscendC::And<uint16_t, false>(ti.ReinterpretCast<uint16_t>(), qbu, mk[8 * 16], FULL, (uint8_t)nrep, bmk);
        AscendC::Cast<half, int16_t, false>(dst, ti, RoundMode::CAST_NONE, FULL, (uint8_t)nrep, cpa);
        AscendC::Sub<half, false>(dst, t2, dst, FULL, (uint8_t)nrep, bph);
    }
    if (pw != 1.0f) AscendC::Muls<half, false>(dst, dst, (half)pw, FULL, (uint8_t)nrep, cpa);
    AscendC::Mul<half, false>(dst, dst, sd, FULL, (uint8_t)nfr, bsc);
    AscendC::Mul<half, false>(dst[128], dst[128], sd, FULL, (uint8_t)nfr, bsc);
    AscendC::Add<half, false>(dst, dst, bd, FULL, (uint8_t)nfr, bsc);
    AscendC::Add<half, false>(dst[128], dst[128], bd, FULL, (uint8_t)nfr, bsc);
}

// fp16 x 打包 (glm pf_packx16 原样): xg [16 行][3072 half] -> gxp [kc][M1][8ki][16m][16k] (kc = h*24 + 半区内序号)
__aicore__ inline void pf_packx16(LocalTensor<uint8_t>& xg, LocalTensor<uint8_t>& stg, GlobalTensor<half>& gxp, uint64_t xpb,
                                  int M1, int mi, int h, LocalTensor<uint16_t>& ones, PfEv& ev) {
    AscendC::SetVectorMask<half>(0, 0xFFFFULL);
    AscendC::BinaryRepeatParams prm(1, 1, 0, 128, 8, 0); // rep 跨 12 kc: dst 跨 4096B, src 跨 256B
    for (int c = 0; c < 2; c++) {
        int kc0 = c * 12;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
        for (int ki = 0; ki < 8; ki++)
            for (int r = 0; r < 16; r++)
                AscendC::And<uint16_t, false>(stg[ki * 512 + r * 32].ReinterpretCast<uint16_t>(), xg[kc0 * 256 + ki * 32 + r * 6144].ReinterpretCast<uint16_t>(), ones, FULL, 12, prm);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.epk);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.epk);
        AscendC::DataCopy(gxp[xpb + ((uint64_t)(h * 24 + kc0) * M1 + mi) * 2048], stg.ReinterpretCast<half>(), AscendC::DataCopyParams(12, 128, 0, (uint16_t)((M1 - 1) * 128)));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
    }
    AscendC::SetVectorMask<half>(FULL, FULL);
}

__aicore__ inline uint64_t pf_chunk_bytes(int mc) { return (uint64_t)((mc + 15) / 16) * 8192; }

// 一次 [mc, nr] 的 W2->fp16 gemm (全 k 在 L0C 累加): A = 已打包 fp16 zZ 切片 (gxp+xpb), 权重与 decode 同布局
// GU=1: 每 sp 4 组 (gu 布局), GU=0: 每 sp 2 组半组布局 (down); mode 0: 行连续写 gyo (行距 512, 列块 b*256); 1: 按 tixl 原子散射 (行距 6144)
template <bool GU>
__aicore__ inline void pf_gemm_w2f(PfEv& ev, LocalTensor<uint8_t>& ub, LocalTensor<uint8_t>& l1, LocalTensor<half>& l0a, LocalTensor<half>& l0b, LocalTensor<float>& l0c,
                                   GlobalTensor<uint8_t>& gw, uint64_t wbase, GlobalTensor<half>& gxp, uint64_t xpb, GlobalTensor<float>& gyo, uint64_t yob,
                                   int mc, int nr, int k, int mode, LocalTensor<int32_t> tixl) {
    const int NI = 16, nfr = GU ? 64 : 32, GPS = GU ? 4 : 2; // byte fractal 数 / 每 sp 组数
    const int spb = GU ? (int)PF_SPB_GU : (int)PF_SPB_DN;
    const int nrep = nfr * 2; // 每平面 u16 lane 数 / 128
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[spb];
    LocalTensor<int16_t> ti = ub[GU ? PG_TI : PD_TI].ReinterpretCast<int16_t>();
    LocalTensor<half> t2 = ub[GU ? PG_T2 : PD_T2].ReinterpretCast<half>();
    LocalTensor<half> se = ub[GU ? PG_SE : PD_SE].ReinterpretCast<half>();
    LocalTensor<half> so = ub[GU ? PG_SO : PD_SO].ReinterpretCast<half>();
    LocalTensor<half> sd = ub[GU ? PG_SD : PD_SD].ReinterpretCast<half>(); // [GPS*2t? 实际 nfr/NI 个 t][NI][16] s 复制
    LocalTensor<uint16_t> mk = ub[GU ? PG_MK : PD_MK].ReinterpretCast<uint16_t>();
    int KS = k / 128, M1 = (mc + 15) / 16, NT = nfr / NI; // byte t fractal 数 (gu 4 / down 2)
    AscendC::SetVectorMask<half>(FULL, FULL);
    AscendC::UnaryRepeatParams cpa(1, 1, 8, 8);
    for (int i = 0; i < 2; i++) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    uint64_t woff = 0;
    int nblk = (nr + 255) / 256;
    for (int b = 0; b < nblk; b++) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf); // 上一块写出 (rm 借 qbuf) 完成后才允许本块权重预取
        for (int g = 0; g < KS; g++) {
            int sp = g / GPS, gi = g % GPS, p = sp & 1, x2 = g & 1;
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            if (gi == 0) { // 权重 sp 块双缓冲预取
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]);
                AscendC::DataCopy(qb, gw[wbase + woff + (uint64_t)sp * spb], spb);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[x2]); // x 切片 -> L1 x 槽
            AscendC::DataCopy(l1[131072 + x2 * 16384].ReinterpretCast<half>(), gxp[xpb + (uint64_t)g * M1 * 2048], M1 * 2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[x2]);
            if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            LocalTensor<half> ms = qb[nfr * 512].ReinterpretCast<half>(); // s [GPS][NI][16]
            LocalTensor<half> mb = qb[nfr * 512 + NI * (GU ? 128 : 64)].ReinterpretCast<half>(); // b [GPS][4 子段][NI][16]
            LocalTensor<uint16_t> qbu = qb.ReinterpretCast<uint16_t>();
            // sd = s[组] 复制成 [NT][NI][16] (rep 序); bd 直接取 meta 切片
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
            for (int t = 0; t < NT; t++) AscendC::Adds<half, false>(sd[t * NI * 16], ms[(GU ? gi : g) * NI * 16], (half)0.0f, FULL, (uint8_t)(NI * 16 / 128), cpa);
            AscendC::PipeBarrier<PIPE_V>();
            if (GU) { // 平面 (gi, p): 掩码槽 2gi+p, 幂 2^-(2gi+8p); b 切片 [gi][4t][NI][16]
                LocalTensor<half> bd = mb[gi * 4 * NI * 16];
                float pw0 = gi == 0 ? 1.0f : (gi == 1 ? 0.25f : (gi == 2 ? 0.0625f : 0.015625f));
                w2f_plane(se, qbu, mk, gi * 2, 0, pw0, sd, bd, ti, t2, nrep, nfr);
                w2f_plane(so, qbu, mk, gi * 2 + 1, gi == 3, pw0 * (1.0f / 256.0f), sd, bd, ti, t2, nrep, nfr);
            } else { // down 组 g = 平面 2g(半0)+2g+1(半1): 本函数每组调两轮, 轮 h 写 L1 的 ki [h*4, h*4+4)
            }
            if (GU) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                if (gi == GPS - 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]); // qb 消费完 (平面 + s/b 读毕)
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[x2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]); // se -> 偶 ki 槽 ([t][p][ni] 交错)
                AscendC::DataCopy(l1[x2 * 65536].ReinterpretCast<half>(), se, AscendC::DataCopyParams((uint16_t)NT, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                AscendC::DataCopy(l1[x2 * 65536 + (uint32_t)NI * 512].ReinterpretCast<half>(), so, AscendC::DataCopyParams((uint16_t)NT, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
            } else { // down: 两个半组平面 j=2g+h, 各出 [2t][2p][NI] 四个 ki, 依次写 L1 槽 h*4
                for (int h = 0; h < 2; h++) {
                    int j = 2 * (GU ? 0 : g) + h;
                    LocalTensor<half> bd = mb[(g * 4 + 2 * h) * NI * 16]; // 子段 [2half+t] -> [t][NI][16] 连续
                    float pw0 = j == 0 ? 1.0f : (j == 1 ? 0.25f : (j == 2 ? 0.0625f : 0.015625f));
                    if (h == 1) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]); AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]); }
                    w2f_plane(se, qbu, mk, j * 2, 0, pw0, sd, bd, ti, t2, nrep, nfr);
                    w2f_plane(so, qbu, mk, j * 2 + 1, j == 3, pw0 * (1.0f / 256.0f), sd, bd, ti, t2, nrep, nfr);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                    if (h == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[x2]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
                    AscendC::DataCopy(l1[x2 * 65536 + (uint32_t)h * 4 * NI * 512].ReinterpretCast<half>(), se, AscendC::DataCopyParams((uint16_t)NT, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                    AscendC::DataCopy(l1[x2 * 65536 + (uint32_t)(h * 4 + 1) * NI * 512].ReinterpretCast<half>(), so, AscendC::DataCopyParams((uint16_t)NT, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
                }
                if (gi == GPS - 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[x2]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[x2]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[x2]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
            AscendC::LoadData(l0a, l1[131072 + x2 * 16384].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)(M1 * 8), 1, 0, 0, false, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[x2]);
            AscendC::LoadData(l0b, l1[x2 * 65536].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)(8 * NI), 1, 0, 0, true, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[x2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::MmadParams mm((uint16_t)(mc == 1 ? 2 : mc), 256, 128, 0, false, g == 0); // 全 k 在 L0C 累加; m=1 走 gemv 模式须补 2
            AscendC::Mmad(l0c, l0a, l0b, mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_V>(ev.emv); // 全部 mmad 完成后一次 drain
        AscendC::WaitFlag<AscendC::HardEvent::M_V>(ev.emv);
        LocalTensor<float> co = ub[GU ? PG_CO : PD_CO].ReinterpretCast<float>(); // [mi][NI][16m][16n] f32 (平面区已消费, 块尾专用)
        AscendC::DataCopyEnhancedParams ep;
        ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
        for (int mi = 0; mi < M1; mi++)
            AscendC::DataCopy(co[(uint32_t)mi * NI * 256], l0c[mi * 256], AscendC::DataCopyParams((uint16_t)NI, 1, (uint16_t)(M1 - 1), 0), ep);
        AscendC::PipeBarrier<PIPE_ALL>();
        { // fractal -> 行连续 (每 (mi,ni) 一条 rep=16 拷贝) -> 每行单 burst 写出; rm 借 qbuf 区 (块首 ewrf 挡 MTE2)
            LocalTensor<float> rm = ub.ReinterpretCast<float>();
            AscendC::SetVectorMask<float>(0, 0xFFFF); // 16 f32 = 一个 fractal 行片
            int rml = GU ? 4 : 1; // down qbuf 区放不下 4 mi, 逐 mi 转置+写出
            for (int m0 = 0; m0 < M1; m0 += rml) {
                int me = M1 - m0 < rml ? M1 - m0 : rml;
                for (int mi = 0; mi < me; mi++)
                    for (int ni = 0; ni < NI; ni++)
                        AscendC::Adds<float, false>(rm[(uint32_t)mi * 16 * 256 + ni * 16], co[((uint32_t)(m0 + mi) * NI + ni) * 256], 0.0f, FULL, 16, AscendC::UnaryRepeatParams(1, 1, 32, 2));
                AscendC::SetVectorMask<float>(FULL, FULL);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewr);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewr);
                int r0 = m0 * 16, re = mc - r0 < me * 16 ? mc - r0 : me * 16;
                if (mode == 0) {
                    for (int r = 0; r < re; r++) AscendC::DataCopy(gyo[yob + (uint64_t)(r0 + r) * 512 + b * 256], rm[(uint32_t)r * 256], 256);
                } else {
                    for (int r = 0; r < re; r++) AscendC::DataCopy(gyo[yob + (uint64_t)tixl.GetValue(r0 + r) * 6144 + b * 256], rm[(uint32_t)r * 256], 256);
                }
                if (m0 + rml < M1) { // 下一轮 rm 复用前等写出 (V 覆盖 vs MTE3 读)
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                    AscendC::SetVectorMask<float>(0, 0xFFFF);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf); // 写出在 MTE3 排队, 与下一块 g 循环重叠
        }
        woff += (uint64_t)(KS / GPS) * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace

// gu 阶段: 每核分到 slot%8==core 的专家, 每 64-token 分片: 行聚集 -> x 打包 -> gu gemm (fp16) -> silu*路由权 -> f16 入 hp 池
// etab [384][2] i32 {m, tok_off}; tix/wrt [T*8]; xpool f16 [T][6144]; scr 每核 PF_SCR; hp 池 (hoff 按分片预算)
extern "C" __global__ __aicore__ void k_pf_gu(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR wrt, GM_ADDR xpool, GM_ADDR scr, GM_ADDR hp, int32_t layer, int32_t T, int32_t hole, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 240 * 1024);
    pipe.InitBuffer(l1_buf, 256 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    GlobalTensor<half> gxp16, gxpool, ghp16;
    gxp16.SetGlobalBuffer((__gm__ half*)scr, 8 * PF_SCR / 2);
    gxpool.SetGlobalBuffer((__gm__ half*)xpool, (uint64_t)T * 6144);
    ghp16.SetGlobalBuffer((__gm__ half*)hp, 16 << 20);
    GlobalTensor<float> gyg, gwrt;
    gyg.SetGlobalBuffer((__gm__ float*)scr, 8 * PF_SCR / 4);
    gwrt.SetGlobalBuffer((__gm__ float*)wrt, PF_T * 8 + 8);
    GlobalTensor<int32_t> get_, ghof, gtix;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    uint64_t scrb = (uint64_t)core * PF_SCR;
    uint64_t xp_h = scrb / 2, yg_f = (scrb + PF_XP) / 4; // x 打包区 (half 元素) / yg (f32 元素)
    LocalTensor<int32_t> etl = ub[PG_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[PG_HOFL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> tixl = ub[PG_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<float> wvl = ub[PG_WVL].ReinterpretCast<float>();
    LocalTensor<uint16_t> mk = ub[PG_MK].ReinterpretCast<uint16_t>();
    PfEv ev;
    pf_ev_alloc(ev);
    AscendC::SetVectorMask<half>(FULL, FULL);
    pf_mk_init(mk);
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<uint16_t> ones = mk[9 * 16];
    AscendC::DataCopy(etl, get_, PF_NEXP * 2);
    AscendC::DataCopy(hofl, ghof, PF_NEXP);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int slot = core; slot < PF_NEXP; slot += 8) {
        int m_all = etl.GetValue(slot * 2);
        if (m_all <= 0) continue;
        int toff = etl.GetValue(slot * 2 + 1);
        uint64_t hoff = (uint64_t)(uint32_t)hofl.GetValue(slot);
        uint64_t ge = (uint64_t)layer * PF_NEXP + slot; // 全局专家序号 -> 物理槽 (BAR 洞槽之后 +1)
        uint64_t wb_ = (ge + (ge >= (uint64_t)hole ? 1 : 0)) * PF_EXPB;
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            int M1 = (mc + 15) / 16;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            AscendC::DataCopy(wvl, gwrt[toff + m0], (mc + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            { // 阶段1: 行聚集 (k 分两半降 UB 占用) + x 打包
                LocalTensor<uint8_t> xg = ub; // [16][6144B] (半 k = 3072 half)
                LocalTensor<uint8_t> stg = ub[98304]; // [12 kc][8ki][512B] 打包 staging (48KB)
                for (int mi = 0; mi < M1; mi++) {
                    int mrows = mc - mi * 16 < 16 ? mc - mi * 16 : 16;
                    for (int h = 0; h < 2; h++) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (int r = 0; r < mrows; r++) {
                            int tk = tixl.GetValue(mi * 16 + r);
                            AscendC::DataCopy(xg[r * 6144].ReinterpretCast<half>(), gxpool[(uint64_t)tk * 6144 + h * 3072], 3072);
                        }
                        if (mrows < 16) {
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Duplicate(xg[mrows * 6144].ReinterpretCast<half>(), (half)0.0f, (16 - mrows) * 3072);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                        pf_packx16(xg, stg, gxp16, xp_h, M1, mi, h, ones, ev);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            pf_gemm_w2f<true>(ev, ub, l1, l0a, l0b, l0c, gw, wb_, gxp16, xp_h, gyg, yg_f, mc, 512, 6144, 0, tixl);
            { // 阶段3: silu(g)*u*路由权 -> clamp -> f16 -> 打包入 hp 池 (布局 [kc 2][M1][8ki][16m][16k])
                LocalTensor<float> yt = ub.ReinterpretCast<float>(); // [16][512] f32
                LocalTensor<float> tp = ub[32768].ReinterpretCast<float>(); // [16][256] f32
                LocalTensor<half> hh = ub[49152].ReinterpretCast<half>(); // [16][256] half
                LocalTensor<uint8_t> hstg = ub[57344]; // [2 kc][8ki][512B]
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetVectorMask<float>(FULL, FULL);
                AscendC::UnaryRepeatParams u_su(1, 1, 32, 64);
                AscendC::BinaryRepeatParams b_su(1, 1, 1, 32, 64, 32);
                AscendC::BinaryRepeatParams b_mu(1, 1, 1, 32, 32, 64);
                AscendC::BinaryRepeatParams hprm(1, 1, 0, 1, 16, 0); // h 打包: rep 跨 16 行, dst 跨 32B, src 跨一行
                for (int mi = 0; mi < M1; mi++) {
                    int mrows = mc - mi * 16 < 16 ? mc - mi * 16 : 16;
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(yt, gyg[yg_f + (uint64_t)mi * 16 * 512], 16 * 512);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (int c = 0; c < 4; c++) AscendC::Muls<float, false>(tp[c * 64], yt[c * 64], -1.0f, FULL, 16, u_su);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tp, tp, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(tp, tp, 1.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int c = 0; c < 4; c++) AscendC::Div<float, false>(tp[c * 64], yt[c * 64], tp[c * 64], FULL, 16, b_su);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int c = 0; c < 4; c++) AscendC::Mul<float, false>(tp[c * 64], tp[c * 64], yt[256 + c * 64], FULL, 16, b_mu);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int r = 0; r < mrows; r++) AscendC::Muls(tp[r * 256], tp[r * 256], wvl.GetValue(mi * 16 + r), 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(tp, tp, 65504.0f, 16 * 256); // f16 clamp (padding 行可能为大值)
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(tp, tp, -65504.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(hh, tp, RoundMode::CAST_NONE, 16 * 256);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::SetVectorMask<half>(0, 0xFFFFULL);
                    for (int kc = 0; kc < 2; kc++)
                        for (int ki = 0; ki < 8; ki++)
                            AscendC::And<uint16_t, false>(hstg[kc * 4096 + ki * 512].ReinterpretCast<uint16_t>(), hh.ReinterpretCast<uint16_t>()[kc * 128 + ki * 16], ones, FULL, 16, hprm);
                    AscendC::SetVectorMask<half>(FULL, FULL);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(ghp16[hoff / 2 + (uint64_t)mi * 2048], hstg.ReinterpretCast<half>(), AscendC::DataCopyParams(2, 128, 0, (uint16_t)((M1 - 1) * 128)));
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            hoff += pf_chunk_bytes(mc);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// down 行切: 每核处理全部专家在本核 768 行 (6144 列中 [core*768, +768)) 的 down, 原子散射进 y [T][6144] f32, 尾部转 f16 回传
extern "C" __global__ __aicore__ void k_pf_down(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR hp, GM_ADDR y, GM_ADDR y16, int32_t layer, int32_t T, int32_t hole, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 240 * 1024);
    pipe.InitBuffer(l1_buf, 256 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    GlobalTensor<half> ghp16;
    ghp16.SetGlobalBuffer((__gm__ half*)hp, 16 << 20);
    GlobalTensor<float> gy;
    gy.SetGlobalBuffer((__gm__ float*)y, (uint64_t)PF_T * 6144);
    GlobalTensor<int32_t> get_, ghof, gtix;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    LocalTensor<int32_t> etl = ub[PD_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[PD_HOFL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> tixl = ub[PD_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<uint16_t> mk = ub[PD_MK].ReinterpretCast<uint16_t>();
    PfEv ev;
    pf_ev_alloc(ev);
    AscendC::SetVectorMask<half>(FULL, FULL);
    pf_mk_init(mk);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(etl, get_, PF_NEXP * 2);
    AscendC::DataCopy(hofl, ghof, PF_NEXP);
    { // 清零本核列条带 y[:, core*768..+768) (多 burst 的 src 随 burst 前进, 必须逐行发)
        LocalTensor<float> z = ub.ReinterpretCast<float>();
        AscendC::Duplicate(z, 0.0f, 768);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int tt = 0; tt < T; tt++) AscendC::DataCopy(gy[(uint64_t)tt * 6144 + core * 768], z, 768);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    AscendC::SetAtomicAdd<float>(); // 整个 slot 循环常开 (只影响 MTE3 写 GM 的 y 散射)
    for (int slot = 0; slot < PF_NEXP; slot++) {
        int m_all = etl.GetValue(slot * 2);
        if (m_all <= 0) continue;
        int toff = etl.GetValue(slot * 2 + 1);
        uint64_t hoff = (uint64_t)(uint32_t)hofl.GetValue(slot);
        uint64_t ge = (uint64_t)layer * PF_NEXP + slot;
        uint64_t wb_ = (ge + (ge >= (uint64_t)hole ? 1 : 0)) * PF_EXPB + PF_GU_B + (uint64_t)core * 3 * PF_SPB_DN;
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            pf_gemm_w2f<false>(ev, ub, l1, l0a, l0b, l0c, gw, wb_, ghp16, hoff / 2, gy, (uint64_t)core * 768, mc, 768, 256, 1, tixl);
            hoff += pf_chunk_bytes(mc);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetAtomicNone();
    { // 本核列条带 f32 -> f16 回传 (条带只有本核写, 无需跨核同步); clamp 防溢出成 inf
        GlobalTensor<half> gy16;
        gy16.SetGlobalBuffer((__gm__ half*)y16, (uint64_t)PF_T * 6144);
        LocalTensor<float> yf = ub.ReinterpretCast<float>(); // [16][768] f32
        LocalTensor<half> yhv = ub[49152].ReinterpretCast<half>(); // [16][768] f16
        for (int t0 = 0; t0 < T; t0 += 16) {
            int rows = T - t0 < 16 ? T - t0 : 16;
            AscendC::DataCopy(yf, gy[(uint64_t)t0 * 6144 + core * 768], AscendC::DataCopyParams((uint16_t)rows, 96, 672, 0)); // 行距 6144 f32
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mins(yf, yf, 65504.0f, rows * 768);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(yf, yf, -65504.0f, rows * 768);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(yhv, yf, RoundMode::CAST_NONE, rows * 768);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gy16[(uint64_t)t0 * 6144 + core * 768], yhv, AscendC::DataCopyParams((uint16_t)rows, 48, 0, 336)); // 行距 6144 f16
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// ==================== W4A8 prefill 批量专家 FFN (bits=4, fp16; 结构照搬 k_pf_gu/k_pf_down) ====================
// 反量化 w = s*(nib-8) = plane*2^-shift*sd + (-8*sd); u16 平面见 notes/w4_12chip.md §4.1; hp 池布局 §4.2
// meta 扩展段 (host 一次写入): [wgu 层内槽偏移 i64 [384]][wexp 列宽 i32 [384]][holeb i64][holesz i64]

namespace {

constexpr uint64_t PF4_SPB_DN = 8704; // down 每段每块 (256 行 x 64k)
__aicore__ inline uint64_t pf4_spb_gu(int NI) { return (uint64_t)NI * 4 * 512 + (uint64_t)NI * 64; }
__aicore__ inline uint64_t pf4_chunk_bytes(int mc) { return (uint64_t)((mc + 15) / 16) * 6144; } // hp 预算统一按 u=3

// W4 掩码表: 槽 0..3 = 平面 (g0 偶/g0 奇/g1 偶/g1 奇=0xF000), 槽 7/8 = 0x7000/0x8000 (0xF000 拆分), 槽 9 = 全 1
__aicore__ inline void pf_mk4_init(LocalTensor<uint16_t>& mk) {
    const uint16_t mv[10] = {0x000F, 0x0F00, 0x00F0, 0xF000, 0, 0, 0, 0x7000, 0x8000, 0xFFFF};
    for (int i = 0; i < 10; i++) AscendC::Duplicate(mk[i * 16], mv[i], 16);
}

// 一次 [mc, nr] 的 W4->fp16 gemm; GU=1: nblk 块 (gate/up 各 w 行, NI=w/16, sp=2 组 x128k); GU=0: down (NI=16, 段=64k 步进)
// w2f_plane 直接复用 (spc 路径的 0x7000/0x8000 槽由 pf_mk4_init 填好)
template <bool GU>
__aicore__ inline void pf_gemm_w4f(PfEv& ev, LocalTensor<uint8_t>& ub, LocalTensor<uint8_t>& l1, LocalTensor<half>& l0a, LocalTensor<half>& l0b, LocalTensor<float>& l0c,
                                   GlobalTensor<uint8_t>& gw, uint64_t wbase, GlobalTensor<half>& gxp, uint64_t xpb, GlobalTensor<float>& gyo, uint64_t yob,
                                   int mc, int wexp, int mode, LocalTensor<int32_t> tixl) {
    const int NI = GU ? wexp / 16 : 16, nfr = GU ? 4 * NI : 16;
    const int KIG = GU ? 8 : 4; // 每 k 步 ki 数 (gu 组 128k / down 段 64k)
    const uint64_t spb = GU ? pf4_spb_gu(NI) : PF4_SPB_DN;
    const int nrep = nfr * 2; // 每平面 u16 lane 数 / 128
    LocalTensor<uint8_t> qbuf0 = ub, qbuf1 = ub[GU ? 43008 : 21504];
    LocalTensor<int16_t> ti = ub[GU ? PG_TI : PD_TI].ReinterpretCast<int16_t>();
    LocalTensor<half> t2 = ub[GU ? PG_T2 : PD_T2].ReinterpretCast<half>();
    LocalTensor<half> se = ub[GU ? PG_SE : PD_SE].ReinterpretCast<half>();
    LocalTensor<half> so = ub[GU ? PG_SO : PD_SO].ReinterpretCast<half>();
    LocalTensor<half> sd = ub[GU ? PG_SD : PD_SD].ReinterpretCast<half>(); // [NT][NI][16] s 复制
    LocalTensor<half> m8 = ub[GU ? 225280 : 109056].ReinterpretCast<half>(); // -8*sd (加性项)
    LocalTensor<uint16_t> mk = ub[GU ? PG_MK : PD_MK].ReinterpretCast<uint16_t>();
    int M1 = (mc + 15) / 16, NT = nfr / NI; // gu 4 / down 1
    int nsp = GU ? 24 : wexp / 64; // 每块 k 步数 (gu sp / down 段)
    int nblk = GU ? 2 : 3; // gu [gate|up]; down 每核 3 块 x256 行 (nr=768 由调用方保证)
    AscendC::SetVectorMask<half>(FULL, FULL);
    for (int i = 0; i < 2; i++) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    uint64_t woff = 0;
    for (int b = 0; b < nblk; b++) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf); // 上一块写出 (rm 借 qbuf) 完成后才允许本块权重预取
        for (int st = 0; st < nsp * (GU ? 2 : 1); st++) { // k 步: gu = (sp, 组) 二级, down = 段
            int sp = GU ? st / 2 : st, gi = GU ? st % 2 : 0, p = sp & 1, x2 = st & 1;
            LocalTensor<uint8_t> qb = p ? qbuf1 : qbuf0;
            if (gi == 0) { // 权重 sp/段 块双缓冲预取
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]);
                AscendC::DataCopy(qb, gw[wbase + woff + (uint64_t)sp * spb], (int)spb);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[x2]); // x 切片 -> L1 x 槽
            AscendC::DataCopy(l1[131072 + x2 * 16384].ReinterpretCast<half>(), gxp[xpb + (uint64_t)st * M1 * (KIG * 256)], M1 * KIG * 256);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[x2]);
            if (gi == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev.eq[p]);
            LocalTensor<half> ms = qb[nfr * 512].ReinterpretCast<half>(); // s [GU: 2 组][NI][16]
            LocalTensor<uint16_t> qbu = qb.ReinterpretCast<uint16_t>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
            for (int t = 0; t < NT; t++) AscendC::Adds(sd[t * NI * 16], ms[(GU ? gi : 0) * NI * 16], (half)0.0f, NI * 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(m8, sd, (half)-8.0f, NT * NI * 16); // 加性项 -8*s
            AscendC::PipeBarrier<PIPE_V>();
            if (GU) { // 组 gi 平面对: 掩码槽 2gi / 2gi+1 (u16 内 k 与 k+16), 幂 1/16^gi 与再 /256
                float pw0 = gi == 0 ? 1.0f : 0.0625f;
                w2f_plane(se, qbu, mk, gi * 2, 0, pw0, sd, m8, ti, t2, nrep, nfr);
                w2f_plane(so, qbu, mk, gi * 2 + 1, gi == 1, pw0 * (1.0f / 256.0f), sd, m8, ti, t2, nrep, nfr);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                if (gi == 1) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]); // qb 消费完 (两组平面 + s 读毕)
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[x2]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]); // se -> 偶 ki 槽 ([t][p][ni] 交错)
                AscendC::DataCopy(l1[x2 * 65536].ReinterpretCast<half>(), se, AscendC::DataCopyParams((uint16_t)NT, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                AscendC::DataCopy(l1[x2 * 65536 + (uint32_t)NI * 512].ReinterpretCast<half>(), so, AscendC::DataCopyParams((uint16_t)NT, (uint16_t)(NI * 512 / 32), 0, (uint16_t)(NI * 512 / 32)));
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
            } else { // down 段 = 4 平面 (ki0..3), 两轮 w2f_plane 对, 轮 h 写 ki (2h, 2h+1)
                for (int h = 0; h < 2; h++) {
                    float pw0 = h == 0 ? 1.0f : 0.0625f;
                    if (h == 1) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]); AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]); }
                    w2f_plane(se, qbu, mk, h * 2, 0, pw0, sd, m8, ti, t2, nrep, nfr);
                    w2f_plane(so, qbu, mk, h * 2 + 1, h == 1, pw0 * (1.0f / 256.0f), sd, m8, ti, t2, nrep, nfr);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                    if (h == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[x2]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[0]);
                    AscendC::DataCopy(l1[x2 * 65536 + (uint32_t)(2 * h) * NI * 512].ReinterpretCast<half>(), se, AscendC::DataCopyParams(1, (uint16_t)(NI * 512 / 32), 0, 0));
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[0]);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewh[1]);
                    AscendC::DataCopy(l1[x2 * 65536 + (uint32_t)(2 * h + 1) * NI * 512].ReinterpretCast<half>(), so, AscendC::DataCopyParams(1, (uint16_t)(NI * 512 / 32), 0, 0));
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[1]);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[p]); // qb 消费完 (4 平面 + meta)
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[x2]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(ev.ebl[x2]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev.exa[x2]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
            AscendC::LoadData(l0a, l1[131072 + x2 * 16384].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)(M1 * KIG), 1, 0, 0, false, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[x2]);
            AscendC::LoadData(l0b, l1[x2 * 65536].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)(KIG * NI), 1, 0, 0, true, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[x2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ev.em);
            AscendC::MmadParams mm((uint16_t)(mc == 1 ? 2 : mc), (uint16_t)(GU ? wexp : 256), (uint16_t)(KIG * 16), 0, false, st == 0); // 全 k 在 L0C 累加
            AscendC::Mmad(l0c, l0a, l0b, mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_V>(ev.emv); // 全部 mmad 完成后一次 drain
        AscendC::WaitFlag<AscendC::HardEvent::M_V>(ev.emv);
        LocalTensor<float> co = ub[GU ? PG_CO : PD_CO].ReinterpretCast<float>(); // [mi][NI][16m][16n] f32
        AscendC::DataCopyEnhancedParams ep;
        ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
        for (int mi = 0; mi < M1; mi++)
            AscendC::DataCopy(co[(uint32_t)mi * NI * 256], l0c[mi * 256], AscendC::DataCopyParams((uint16_t)NI, 1, (uint16_t)(M1 - 1), 0), ep);
        AscendC::PipeBarrier<PIPE_ALL>();
        { // fractal -> 行连续 -> 写出 (rm 借 qbuf 区); 行内 256 f32 (gu w<256 的尾部为垃圾, 消费方只读 [0,w))
            LocalTensor<float> rm = ub.ReinterpretCast<float>();
            AscendC::SetVectorMask<float>(0, 0xFFFF);
            int rml = GU ? 4 : 1;
            for (int m0 = 0; m0 < M1; m0 += rml) {
                int me = M1 - m0 < rml ? M1 - m0 : rml;
                for (int mi = 0; mi < me; mi++)
                    for (int ni = 0; ni < NI; ni++)
                        AscendC::Adds<float, false>(rm[(uint32_t)mi * 16 * 256 + ni * 16], co[((uint32_t)(m0 + mi) * NI + ni) * 256], 0.0f, FULL, 16, AscendC::UnaryRepeatParams(1, 1, 32, 2));
                AscendC::SetVectorMask<float>(FULL, FULL);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev.ewr);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev.ewr);
                int r0 = m0 * 16, re = mc - r0 < me * 16 ? mc - r0 : me * 16;
                if (mode == 0) {
                    for (int r = 0; r < re; r++) AscendC::DataCopy(gyo[yob + (uint64_t)(r0 + r) * 512 + b * 256], rm[(uint32_t)r * 256], 256);
                } else {
                    for (int r = 0; r < re; r++) AscendC::DataCopy(gyo[yob + (uint64_t)tixl.GetValue(r0 + r) * 6144 + b * 256], rm[(uint32_t)r * 256], 256);
                }
                if (m0 + rml < M1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                    AscendC::SetVectorMask<float>(0, 0xFFFF);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
        }
        woff += (uint64_t)nsp * spb;
    }
    for (int i = 0; i < 2; i++) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev.eqf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.ewf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(ev.eblf[i]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev.exaf[i]);
    }
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev.emf);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev.ewrf);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace

// gu 阶段 (W4): 每核分到 slot%8==core 的专家; wtab = meta 扩展段 ([wgu i64 384][wexp i32 384][holeb i64][holesz i64])
extern "C" __global__ __aicore__ void k_pf_gu4(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR wrt, GM_ADDR xpool, GM_ADDR scr, GM_ADDR hp, GM_ADDR wtab, int32_t layer, int32_t T, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 240 * 1024);
    pipe.InitBuffer(l1_buf, 256 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    GlobalTensor<half> gxp16, gxpool, ghp16;
    gxp16.SetGlobalBuffer((__gm__ half*)scr, 8 * PF_SCR / 2);
    gxpool.SetGlobalBuffer((__gm__ half*)xpool, (uint64_t)T * 6144);
    ghp16.SetGlobalBuffer((__gm__ half*)hp, 16 << 20);
    GlobalTensor<float> gyg, gwrt;
    gyg.SetGlobalBuffer((__gm__ float*)scr, 8 * PF_SCR / 4);
    gwrt.SetGlobalBuffer((__gm__ float*)wrt, PF_T * 8 + 8);
    GlobalTensor<int32_t> get_, ghof, gtix, gwt;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    gwt.SetGlobalBuffer((__gm__ int32_t*)wtab, (PF_NEXP * 8 + PF_NEXP * 4 + 32) / 4);
    uint64_t scrb = (uint64_t)core * PF_SCR;
    uint64_t xp_h = scrb / 2, yg_f = (scrb + PF_XP) / 4;
    LocalTensor<int32_t> etl = ub[PG_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[PG_HOFL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> tixl = ub[PG_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<float> wvl = ub[PG_WVL].ReinterpretCast<float>();
    LocalTensor<uint16_t> mk = ub[PG_MK].ReinterpretCast<uint16_t>();
    LocalTensor<int32_t> wofl = ub[227328].ReinterpretCast<int32_t>(); // [384][2] i64 槽偏移
    LocalTensor<int32_t> wexl = ub[230400].ReinterpretCast<int32_t>(); // [384] 列宽 + 尾部 holeb/holesz
    PfEv ev;
    pf_ev_alloc(ev);
    AscendC::SetVectorMask<half>(FULL, FULL);
    pf_mk4_init(mk);
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<uint16_t> ones = mk[9 * 16];
    AscendC::DataCopy(etl, get_, PF_NEXP * 2);
    AscendC::DataCopy(hofl, ghof, PF_NEXP);
    AscendC::DataCopy(wofl, gwt, PF_NEXP * 2);
    AscendC::DataCopy(wexl, gwt[PF_NEXP * 2], PF_NEXP + 8); // 384 + holeb/holesz + pad (32B 整倍数)
    AscendC::PipeBarrier<PIPE_ALL>();
    uint64_t holeb = (uint64_t)(uint32_t)wexl.GetValue(PF_NEXP) | ((uint64_t)(uint32_t)wexl.GetValue(PF_NEXP + 1) << 32);
    uint64_t holesz = (uint64_t)(uint32_t)wexl.GetValue(PF_NEXP + 2) | ((uint64_t)(uint32_t)wexl.GetValue(PF_NEXP + 3) << 32);
    const uint64_t W4LAYB = 629145600ull;
    for (int slot = core; slot < PF_NEXP; slot += 8) {
        int m_all = etl.GetValue(slot * 2);
        if (m_all <= 0) continue;
        int toff = etl.GetValue(slot * 2 + 1);
        uint64_t hoff = (uint64_t)(uint32_t)hofl.GetValue(slot);
        int wexp = wexl.GetValue(slot);
        uint64_t wb_ = (uint64_t)layer * W4LAYB + ((uint64_t)(uint32_t)wofl.GetValue(slot * 2) | ((uint64_t)(uint32_t)wofl.GetValue(slot * 2 + 1) << 32));
        if (wb_ >= holeb) wb_ += holesz; // 洞修正
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            int M1 = (mc + 15) / 16;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            AscendC::DataCopy(wvl, gwrt[toff + m0], (mc + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            { // 阶段1: 行聚集 (k 分两半) + x 打包 (与 W2 相同, x 侧与位宽无关)
                LocalTensor<uint8_t> xg = ub;
                LocalTensor<uint8_t> stg = ub[98304];
                for (int mi = 0; mi < M1; mi++) {
                    int mrows = mc - mi * 16 < 16 ? mc - mi * 16 : 16;
                    for (int h = 0; h < 2; h++) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (int r = 0; r < mrows; r++) {
                            int tk = tixl.GetValue(mi * 16 + r);
                            AscendC::DataCopy(xg[r * 6144].ReinterpretCast<half>(), gxpool[(uint64_t)tk * 6144 + h * 3072], 3072);
                        }
                        if (mrows < 16) {
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Duplicate(xg[mrows * 6144].ReinterpretCast<half>(), (half)0.0f, (16 - mrows) * 3072);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                        pf_packx16(xg, stg, gxp16, xp_h, M1, mi, h, ones, ev);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev.epkf);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            pf_gemm_w4f<true>(ev, ub, l1, l0a, l0b, l0c, gw, wb_, gxp16, xp_h, gyg, yg_f, mc, wexp, 0, tixl);
            { // 阶段3: silu(g)*u*路由权 -> clamp -> f16 -> 打包入 hp 池 ([uc = w/64][M1][4ki][16m][16k])
                LocalTensor<float> yt = ub.ReinterpretCast<float>(); // [16][512] f32
                LocalTensor<float> tp = ub[32768].ReinterpretCast<float>(); // [16][256] f32 (前 w 有效)
                LocalTensor<half> hh = ub[49152].ReinterpretCast<half>();
                LocalTensor<uint8_t> hstg = ub[57344]; // [3 uc][4ki][512B]
                int uc = wexp / 64;
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetVectorMask<float>(FULL, FULL);
                AscendC::UnaryRepeatParams u_su(1, 1, 32, 64);
                AscendC::BinaryRepeatParams b_su(1, 1, 1, 32, 64, 32);
                AscendC::BinaryRepeatParams b_mu(1, 1, 1, 32, 32, 64);
                AscendC::BinaryRepeatParams hprm(1, 1, 0, 1, 16, 0);
                int nq = wexp / 64; // 每行 64-段数 (silu 向量按 64 对齐处理 w 个值)
                for (int mi = 0; mi < M1; mi++) {
                    int mrows = mc - mi * 16 < 16 ? mc - mi * 16 : 16;
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(yt, gyg[yg_f + (uint64_t)mi * 16 * 512], 16 * 512);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (int c = 0; c < nq; c++) AscendC::Muls<float, false>(tp[c * 64], yt[c * 64], -1.0f, FULL, 16, u_su);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tp, tp, 16 * 256); // 整 256 宽算 (w 之外为垃圾, 不写出)
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(tp, tp, 1.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int c = 0; c < nq; c++) AscendC::Div<float, false>(tp[c * 64], yt[c * 64], tp[c * 64], FULL, 16, b_su);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int c = 0; c < nq; c++) AscendC::Mul<float, false>(tp[c * 64], tp[c * 64], yt[256 + c * 64], FULL, 16, b_mu);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int r = 0; r < mrows; r++) AscendC::Muls(tp[r * 256], tp[r * 256], wvl.GetValue(mi * 16 + r), 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(tp, tp, 65504.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(tp, tp, -65504.0f, 16 * 256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(hh, tp, RoundMode::CAST_NONE, 16 * 256);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::SetVectorMask<half>(0, 0xFFFFULL);
                    for (int kc = 0; kc < uc; kc++)
                        for (int ki = 0; ki < 4; ki++)
                            AscendC::And<uint16_t, false>(hstg[kc * 2048 + ki * 512].ReinterpretCast<uint16_t>(), hh.ReinterpretCast<uint16_t>()[kc * 64 + ki * 16], ones, FULL, 16, hprm);
                    AscendC::SetVectorMask<half>(FULL, FULL);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (int kc = 0; kc < uc; kc++)
                        AscendC::DataCopy(ghp16[hoff / 2 + ((uint64_t)kc * M1 + mi) * 1024], hstg.ReinterpretCast<half>()[kc * 1024], 1024);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            hoff += pf4_chunk_bytes(mc);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// down 行切 (W4): 每核处理全部专家在本核 768 行的 down (k = 本芯列宽, 64 段步进), 原子散射进 y, 尾部转 f16 回传
extern "C" __global__ __aicore__ void k_pf_down4(GM_ADDR w, GM_ADDR etab, GM_ADDR hofft, GM_ADDR tix, GM_ADDR hp, GM_ADDR y, GM_ADDR y16, GM_ADDR wtab, int32_t layer, int32_t T, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 240 * 1024);
    pipe.InitBuffer(l1_buf, 256 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    db_gate(flags, gate_seq);
    GlobalTensor<uint8_t> gw;
    gw.SetGlobalBuffer((__gm__ uint8_t*)w, 0x7FFFFFFFFFull);
    GlobalTensor<half> ghp16;
    ghp16.SetGlobalBuffer((__gm__ half*)hp, 16 << 20);
    GlobalTensor<float> gy;
    gy.SetGlobalBuffer((__gm__ float*)y, (uint64_t)PF_T * 6144);
    GlobalTensor<int32_t> get_, ghof, gtix, gwt;
    get_.SetGlobalBuffer((__gm__ int32_t*)etab, PF_NEXP * 2);
    ghof.SetGlobalBuffer((__gm__ int32_t*)hofft, PF_NEXP);
    gtix.SetGlobalBuffer((__gm__ int32_t*)tix, PF_T * 8 + 8);
    gwt.SetGlobalBuffer((__gm__ int32_t*)wtab, (PF_NEXP * 8 + PF_NEXP * 4 + 32) / 4);
    LocalTensor<int32_t> etl = ub[PD_ETL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> hofl = ub[PD_HOFL].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> tixl = ub[PD_TIXL].ReinterpretCast<int32_t>();
    LocalTensor<uint16_t> mk = ub[PD_MK].ReinterpretCast<uint16_t>();
    LocalTensor<int32_t> wofl = ub[181248].ReinterpretCast<int32_t>(); // [384][2] i64
    LocalTensor<int32_t> wexl = ub[184320].ReinterpretCast<int32_t>(); // [384] + holeb/holesz
    PfEv ev;
    pf_ev_alloc(ev);
    AscendC::SetVectorMask<half>(FULL, FULL);
    pf_mk4_init(mk);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(etl, get_, PF_NEXP * 2);
    AscendC::DataCopy(hofl, ghof, PF_NEXP);
    AscendC::DataCopy(wofl, gwt, PF_NEXP * 2);
    AscendC::DataCopy(wexl, gwt[PF_NEXP * 2], PF_NEXP + 8); // 384 + holeb/holesz + pad (32B 整倍数)
    { // 清零本核列条带 y[:, core*768..+768)
        LocalTensor<float> z = ub.ReinterpretCast<float>();
        AscendC::Duplicate(z, 0.0f, 768);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int tt = 0; tt < T; tt++) AscendC::DataCopy(gy[(uint64_t)tt * 6144 + core * 768], z, 768);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    uint64_t holeb = (uint64_t)(uint32_t)wexl.GetValue(PF_NEXP) | ((uint64_t)(uint32_t)wexl.GetValue(PF_NEXP + 1) << 32);
    uint64_t holesz = (uint64_t)(uint32_t)wexl.GetValue(PF_NEXP + 2) | ((uint64_t)(uint32_t)wexl.GetValue(PF_NEXP + 3) << 32);
    const uint64_t W4LAYB = 629145600ull;
    AscendC::SetAtomicAdd<float>();
    for (int slot = 0; slot < PF_NEXP; slot++) {
        int m_all = etl.GetValue(slot * 2);
        if (m_all <= 0) continue;
        int toff = etl.GetValue(slot * 2 + 1);
        uint64_t hoff = (uint64_t)(uint32_t)hofl.GetValue(slot);
        int wexp = wexl.GetValue(slot);
        int u = wexp / 64, NIb = wexp / 16;
        uint64_t gub = 2ull * 24 * ((uint64_t)NIb * 4 * 512 + (uint64_t)NIb * 64);
        uint64_t wb_ = (uint64_t)layer * W4LAYB + ((uint64_t)(uint32_t)wofl.GetValue(slot * 2) | ((uint64_t)(uint32_t)wofl.GetValue(slot * 2 + 1) << 32));
        if (wb_ >= holeb) wb_ += holesz; // 洞修正
        wb_ += gub + (uint64_t)core * 3 * u * PF4_SPB_DN;
        for (int m0 = 0; m0 < m_all; m0 += PF_MC) {
            int mc = m_all - m0 < PF_MC ? m_all - m0 : PF_MC;
            AscendC::DataCopy(tixl, gtix[toff + m0], (mc + 7) / 8 * 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            pf_gemm_w4f<false>(ev, ub, l1, l0a, l0b, l0c, gw, wb_, ghp16, hoff / 2, gy, (uint64_t)core * 768, mc, wexp, 1, tixl);
            hoff += pf4_chunk_bytes(mc);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetAtomicNone();
    { // 本核列条带 f32 -> f16 回传
        GlobalTensor<half> gy16;
        gy16.SetGlobalBuffer((__gm__ half*)y16, (uint64_t)PF_T * 6144);
        LocalTensor<float> yf = ub.ReinterpretCast<float>();
        LocalTensor<half> yhv = ub[49152].ReinterpretCast<half>();
        for (int t0 = 0; t0 < T; t0 += 16) {
            int rows = T - t0 < 16 ? T - t0 : 16;
            AscendC::DataCopy(yf, gy[(uint64_t)t0 * 6144 + core * 768], AscendC::DataCopyParams((uint16_t)rows, 96, 672, 0));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mins(yf, yf, 65504.0f, rows * 768);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(yf, yf, -65504.0f, rows * 768);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(yhv, yf, RoundMode::CAST_NONE, rows * 768);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gy16[(uint64_t)t0 * 6144 + core * 768], yhv, AscendC::DataCopyParams((uint16_t)rows, 48, 0, 336));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}
