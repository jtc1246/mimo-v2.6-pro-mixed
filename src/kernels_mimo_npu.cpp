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

// ==================== prefill 批量专家 FFN (chunk T<=1024, fp16) ====================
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

// ---- split-KV decode 扫描 (自 tests/npu_attn k_adec 探针产品化) ----
// 每芯存全局注意力层 KV 分片 (per-head 平面): K fractal 序 [head][cap/16组][6][512] i8, ksc [head][cap] f16,
// V [head][cap][128] i8, vsc [head][cap] f16; cap 为 1024 对齐容量 (整批全读 + 尾批 S 掩码, 免部分读逻辑)
// qpkt 上传: [8头][3072B q面板(探针转置打包) + 32B qsc] = 24832B, 其后可选当前行 [8][192]K + [8]ksc + [8][128]V + [8]vsc = 2592B
// 插入: slot = nrows-1 恒在核 7 的批区间, 由核 7 开头做 (K 6x32B 跨步写, V 128B, scale 32B RMW), 无核间同步
// 输出 per (core, head): po[(core*8+h)*2048] = o^T [128v][16q] f32, pml[(core*8+h)*32] = [16 M][16 L]
// 在线 softmax 跨批 rescale (探针的"按批无 rescale"已修正); 批几何恒 1024, 核按整批均分
extern "C" __global__ __aicore__ void k_kvdec(GM_ADDR kq, GM_ADDR ksc, GM_ADDR vq, GM_ADDR vsc, GM_ADDR qpkt, GM_ADDR po, GM_ADDR pml,
                                              int32_t nrows, int32_t cap, int32_t ins_slot, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 228 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 80 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<int8_t> l0a8 = l0a_buf.Get<int8_t>();
    LocalTensor<half> l0ah = l0a_buf.Get<half>();
    LocalTensor<int8_t> l0b8 = l0b_buf.Get<int8_t>();
    LocalTensor<half> l0bh = l0b_buf.Get<half>();
    LocalTensor<int32_t> l0ci = l0c_buf.Get<int32_t>();
    LocalTensor<float> l0cf = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    const int BK = 1024, TK = 256, VK = 256;
    // UB 布局 (探针 + 扩展): si32@0 64K | sf32@65536 64K (PV 期借 vh) | pf@131072 32K (批尾借作 L0C drain tmp) | brf@163840 32K (PV 借 vh2)
    // | brh@196608 8K | 标量区@204800 | oacc@212992 8K | 状态@221184 | 插入行@222208
    constexpr uint32_t UA = 0, UBF = 65536, UP = 131072, UBR = 163840, UO = 196608, USC = 204800, UOA = 212992, UST = 221184, UINS = 222208;
    constexpr uint32_t L1K = 0, L1Q = 196608, L1V = 0, L1P = 131072;
    GlobalTensor<int8_t> gkq, gvq, gqp8;
    GlobalTensor<half> gksc, gvsc, gqph;
    GlobalTensor<float> gpo, gpml;
    gkq.SetGlobalBuffer((__gm__ int8_t*)kq);
    gksc.SetGlobalBuffer((__gm__ half*)ksc);
    gvq.SetGlobalBuffer((__gm__ int8_t*)vq);
    gvsc.SetGlobalBuffer((__gm__ half*)vsc);
    gqp8.SetGlobalBuffer((__gm__ int8_t*)qpkt);
    gqph.SetGlobalBuffer((__gm__ half*)qpkt);
    gpo.SetGlobalBuffer((__gm__ float*)po);
    gpml.SetGlobalBuffer((__gm__ float*)pml);
    db_gate(flags, gate_seq);
    if (ins_slot >= 0 && core == 7) { // 当前行插入 (slot = nrows-1 在核 7 批区间内)
        AscendC::DataCopy(ub[UINS].ReinterpretCast<int8_t>(), gqp8[24832], 2592);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int h = 0; h < 8; h++) { // K: 6x32B 进 fractal (组内行 slot%16); V: 128B 连续
            AscendC::DataCopy(gkq[(int64_t)h * cap * 192 + (int64_t)(ins_slot / 16) * 3072 + (ins_slot % 16) * 32], ub[UINS + (uint32_t)h * 192].ReinterpretCast<int8_t>(), AscendC::DataCopyParams(6, 1, 0, 15));
            AscendC::DataCopy(gvq[(int64_t)h * cap * 128 + (int64_t)ins_slot * 128], ub[UINS + 1568 + (uint32_t)h * 128].ReinterpretCast<int8_t>(), 128);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int h = 0; h < 8; h++) { // scale 32B RMW (本 kernel 独占写方, 无竞态)
            int64_t ko = (int64_t)h * cap + ins_slot, vo = ko;
            int64_t kb32 = (ko * 2) & ~31LL, vb32 = (vo * 2) & ~31LL;
            AscendC::DataCopy(ub[UINS + 2624 + (uint32_t)h * 64].ReinterpretCast<half>(), gksc[kb32 / 2], 16);
            AscendC::DataCopy(ub[UINS + 2656 + (uint32_t)h * 64].ReinterpretCast<half>(), gvsc[vb32 / 2], 16);
            AscendC::PipeBarrier<PIPE_ALL>();
            ub[UINS + 2624 + (uint32_t)h * 64].ReinterpretCast<half>().SetValue((int)(ko * 2 - kb32) / 2, ub[UINS + 1536].ReinterpretCast<half>().GetValue(h));
            ub[UINS + 2656 + (uint32_t)h * 64].ReinterpretCast<half>().SetValue((int)(vo * 2 - vb32) / 2, ub[UINS + 1552].ReinterpretCast<half>().GetValue(h));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gksc[kb32 / 2], ub[UINS + 2624 + (uint32_t)h * 64].ReinterpretCast<half>(), 16);
            AscendC::DataCopy(gvsc[vb32 / 2], ub[UINS + 2656 + (uint32_t)h * 64].ReinterpretCast<half>(), 16);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    int nbat = (nrows + BK - 1) / BK;
    int b0 = nbat * core / 8, b1 = nbat * (core + 1) / 8;
    AscendC::TEventID e2v = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::TEventID e21 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    AscendC::TEventID e1m = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    AscendC::TEventID em1 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    AscendC::TEventID emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    AscendC::TEventID ecpv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>();
    AscendC::TEventID ev3 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::TEventID ev3b = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::TEventID e2va[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>()};
    AscendC::TEventID ev2m[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>()};
    AscendC::TEventID ev23[4] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>()};
    AscendC::TEventID e13[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>()};
    AscendC::TEventID e31p[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>()};
    bool pend2m[2] = {false, false}, pend23[4] = {false, false, false, false}, pend13[2] = {false, false}, pem = false, pecpv = false;
    LocalTensor<int32_t> si32 = ub[UA].ReinterpretCast<int32_t>();
    LocalTensor<float> sf32 = ub[UBF].ReinterpretCast<float>();
    LocalTensor<half> pf = ub[UP].ReinterpretCast<half>();
    LocalTensor<float> brf = ub[UBR].ReinterpretCast<float>();
    LocalTensor<half> brh = ub[UO].ReinterpretCast<half>();
    LocalTensor<half> sqsc = ub[USC].ReinterpretCast<half>();
    LocalTensor<float> sqscf = ub[USC + 64].ReinterpretCast<float>();
    LocalTensor<half> ksch = ub[USC + 128].ReinterpretCast<half>();
    LocalTensor<float> kscf = ub[USC + 2176].ReinterpretCast<float>();
    LocalTensor<float> oacc = ub[UOA].ReinterpretCast<float>();
    LocalTensor<float> otmp = ub[UP].ReinterpretCast<float>(); // 批尾 drain 借 pf 区 (该批 pf 已被 L1 拷贝消费完)
    LocalTensor<float> sM = ub[UST].ReinterpretCast<float>(); // [16]
    LocalTensor<float> sLa = ub[UST + 64].ReinterpretCast<float>();
    LocalTensor<float> nMv = ub[UST + 128].ReinterpretCast<float>();
    LocalTensor<float> foV = ub[UST + 192].ReinterpretCast<float>();
    LocalTensor<float> lbv = ub[UST + 512].ReinterpretCast<float>();
    AscendC::DataCopyEnhancedParams ep;
    ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    for (int h = 0; h < 8; h++) {
        { // q 面板 (探针转置打包) + qsc
            AscendC::DataCopy(l1[L1Q].ReinterpretCast<int8_t>(), gqp8[(int64_t)h * 3104], 6 * 512);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
            if (pem) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); pem = false; }
            AscendC::LoadData(l0b8, l1[L1Q].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 6, 1, 0, 0, true, 0));
            AscendC::DataCopy(sqsc, gqph[((int64_t)h * 3104 + 3072) / 2], 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
            AscendC::Cast(sqscf, sqsc, RoundMode::CAST_NONE, 16);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Duplicate(sM, -3e38f, 16);
        AscendC::Duplicate(sLa, 0.0f, 16);
        AscendC::Duplicate(oacc, 0.0f, 2048);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int b = b0; b < b1; b++) {
            int64_t kb = (int64_t)b * BK;
            int nk = nrows - kb < BK ? (int)(nrows - kb) : BK;
            AscendC::DataCopy(l1[L1K].ReinterpretCast<int8_t>(), gkq[(int64_t)h * cap * 192 + kb * 192], BK * 192); // 整批读 (cap 1024 对齐)
            AscendC::DataCopy(ksch, gksc[(int64_t)h * cap + kb], BK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
            { // QK: 4 个 m=256 mmad -> 一次 drain
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
                for (int t = 0; t < 4; t++) {
                    if (pem) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); pem = false; }
                    AscendC::LoadData(l0a8, l1[L1K + (uint32_t)t * TK * 192].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 96, 1, 0, 0, false, 0));
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                    AscendC::Mmad(l0ci[t * 4096], l0a8, l0b8, AscendC::MmadParams(TK, 16, 192, 0, false, true));
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(em1);
                    pem = true;
                }
                AscendC::SetFlag<AscendC::HardEvent::M_V>(emv);
                AscendC::WaitFlag<AscendC::HardEvent::M_V>(emv);
                AscendC::DataCopy(si32, l0ci, AscendC::DataCopyParams(1, 64, 0, 0), ep);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            constexpr uint64_t FULL_ = 0xffffffffffffffffULL;
            AscendC::SetVectorMask<float>(FULL_, FULL_);
            AscendC::Cast<float, int32_t, false>(sf32, si32, RoundMode::CAST_NONE, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Cast<float, int32_t, false>(sf32[255 * 64], si32[255 * 64], RoundMode::CAST_NONE, FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
            AscendC::Cast<float, half, false>(kscf, ksch, RoundMode::CAST_NONE, FULL_, 16, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(brf, kscf, 128, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(sf32, sf32, brf, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
            AscendC::Mul<float, false>(sf32[8], sf32[8], brf, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(sf32, sf32, sqscf, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::Mul<float, false>(sf32[8], sf32[8], sqscf[8], FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            if (nk < BK) { // 尾批: 掩掉 [nk, 1024) 行 (P=0, V/scale 垃圾无害)
                AscendC::Duplicate(sf32[(uint32_t)nk * 16], -3e38f, (BK - nk) * 16);
                AscendC::SetVectorMask<float>(FULL_, FULL_);
                AscendC::PipeBarrier<PIPE_V>();
            }
            LocalTensor<float> mx = brf; // 对折 max -> mx[0..16]
            AscendC::Max<float, false>(mx, sf32, sf32[512 * 16], FULL_, 128, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            for (int el = 4096; el >= 16; el >>= 1) {
                if (el >= 64) {
                    AscendC::Max<float, false>(mx, mx, mx[el], FULL_, (uint8_t)(el / 64), AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                } else {
                    AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                    AscendC::Max<float, false>(mx, mx, mx[el], FULL_, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::SetVectorMask<float>(FULL_, FULL_);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            // 在线状态: nM = max(sM, mx); fo = exp(sM - nM); sM = nM
            AscendC::Max(nMv, sM, mx, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(foV, sM, nMv, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(foV, foV, 16);
            AscendC::Adds(sM, nMv, 0.0f, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub<float, false>(sf32, sf32, nMv, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::Sub<float, false>(sf32[8], sf32[8], nMv[8], FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp<float, false>(sf32, sf32, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Exp<float, false>(sf32[255 * 64], sf32[255 * 64], FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<half, float, false>(pf, sf32, RoundMode::CAST_NONE, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::Cast<half, float, false>(pf[255 * 64], sf32[255 * 64], RoundMode::CAST_NONE, FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3);
            AscendC::PipeBarrier<PIPE_V>();
            for (int el = 8192; el >= 16; el >>= 1) { // Lb = 对折 sum (就地)
                if (el >= 64) {
                    AscendC::Add<float, false>(sf32, sf32, sf32[el], FULL_, (uint8_t)(el / 64), AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                } else {
                    AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                    AscendC::Add<float, false>(sf32, sf32, sf32[el], FULL_, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::SetVectorMask<float>(FULL_, FULL_);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Adds(lbv, sf32, 0.0f, 16); // Lb 暂存 (sf32 即将被 PV 借用)
            AscendC::Mul(sLa, sLa, foV, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(sLa, sLa, lbv, 16);
            AscendC::PipeBarrier<PIPE_ALL>();
            { // PV (探针软件流水): vi 双缓 -> Cast/Mul -> vh2 四槽 -> L1 双槽 -> 装载 + m=128 f16 mmad (本批累加 L0C, 批尾 drain)
                LocalTensor<half> vh = ub[UBF].ReinterpretCast<half>();
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3);
                AscendC::SetVectorMask<half>(FULL_, FULL_);
                for (int s = 0; s < 4; s++) {
                    int p = s & 1;
                    LocalTensor<int8_t> vi = ub[UA + (uint32_t)p * 32768].ReinterpretCast<int8_t>();
                    LocalTensor<half> vsl = ub[USC + 6272 + (uint32_t)p * 512].ReinterpretCast<half>();
                    if (s >= 2 || pend2m[p]) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2m[p]); pend2m[p] = false; }
                    AscendC::DataCopy(vi, gvq[((int64_t)h * cap + kb + (int64_t)s * VK) * 128], VK * 128);
                    AscendC::DataCopy(vsl, gvsc[(int64_t)h * cap + kb + (int64_t)s * VK], VK);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2va[p]);
                }
                for (int s = 0; s < 4; s++) {
                    int p = s & 1;
                    LocalTensor<int8_t> vi = ub[UA + (uint32_t)p * 32768].ReinterpretCast<int8_t>();
                    LocalTensor<half> vsl = ub[USC + 6272 + (uint32_t)p * 512].ReinterpretCast<half>();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2va[p]);
                    AscendC::Cast<half, int8_t, false>(vh, vi, RoundMode::CAST_NONE, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::Cast<half, int8_t, false>(vh[255 * 128], vi[255 * 128], RoundMode::CAST_NONE, FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::Brcb(brh, vsl, 32, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev2m[p]);
                    pend2m[p] = true;
                    AscendC::PipeBarrier<PIPE_V>();
                    for (int wb = 0; wb < 8; wb++) {
                        int q2 = wb & 3;
                        LocalTensor<half> v2 = ub[UBR + (uint32_t)q2 * 8192].ReinterpretCast<half>();
                        if (pend23[q2]) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev23[q2]); pend23[q2] = false; }
                        AscendC::Mul<half, false>(v2, vh[wb * 16], brh, FULL_, 32, AscendC::BinaryRepeatParams(1, 8, 1, 8, 64, 8));
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3b);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3b);
                        if (wb == 0 && pend13[p]) { AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]); pend13[p] = false; }
                        AscendC::DataCopy(l1[(uint32_t)(L1V + p * 65536 + wb * 8192)].ReinterpretCast<half>(), v2, 4096);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev23[q2]);
                        pend23[q2] = true;
                    }
                    AscendC::DataCopy(l1[(uint32_t)(L1P + p * 8192)].ReinterpretCast<half>(), pf[(uint32_t)s * VK * 16], VK * 16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(e31p[p]);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(e31p[p]);
                    if (pem) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); pem = false; }
                    AscendC::LoadData(l0ah, l1[(uint32_t)(L1V + p * 65536)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 64, 1, 0, 0, true, 0));
                    AscendC::LoadData(l0ah[64 * 256], l1[(uint32_t)(L1V + p * 65536 + 32768)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 64, 1, 0, 0, true, 0));
                    AscendC::LoadData(l0bh[16384], l1[(uint32_t)(L1P + p * 8192)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 16, 1, 0, 0, true, 0));
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]);
                    pend13[p] = true;
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                    if (s == 0 && pecpv) { AscendC::WaitFlag<AscendC::HardEvent::V_M>(ecpv); pecpv = false; } // 等上一批 drain 读完 L0C
                    AscendC::Mmad(l0cf[16384], l0ah, l0bh[16384], AscendC::MmadParams(128, 16, VK, 0, false, s == 0));
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(em1);
                    pem = true;
                }
            }
            { // 批尾: drain PV L0C -> otmp, oacc = oacc*fo + otmp
                AscendC::SetFlag<AscendC::HardEvent::M_V>(emv);
                AscendC::WaitFlag<AscendC::HardEvent::M_V>(emv);
                AscendC::PipeBarrier<PIPE_ALL>(); // pf 区 (otmp) 的 MTE3 读已完 (e13 等待链), 全屏障简化 (正确性优先)
                AscendC::DataCopy(otmp, l0cf[16384], AscendC::DataCopyParams(1, 8, 0, 0), ep);
                AscendC::SetFlag<AscendC::HardEvent::V_M>(ecpv);
                pecpv = true;
                AscendC::PipeBarrier<PIPE_V>();
                LocalTensor<float> fofull = ub[UP + 8192].ReinterpretCast<float>(); // fo 倍增铺满 [128][16] (pf 区此刻已死)
                AscendC::Adds(fofull, foV, 0.0f, 16);
                AscendC::PipeBarrier<PIPE_V>();
                for (int n2 = 16; n2 < 2048; n2 *= 2) {
                    AscendC::Adds(fofull[(uint32_t)n2], fofull, 0.0f, n2);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Mul(oacc, oacc, fofull, 2048);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(oacc, oacc, otmp, 2048);
                constexpr uint64_t FULLF = 0xffffffffffffffffULL;
                AscendC::SetVectorMask<half>(FULLF, FULLF);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gpo[((int64_t)core * 8 + h) * 2048], oacc, 2048);
        AscendC::DataCopy(gpml[((int64_t)core * 8 + h) * 32], sM, 16);
        AscendC::DataCopy(gpml[((int64_t)core * 8 + h) * 32 + 16], sLa, 16);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    for (int i = 0; i < 2; i++) {
        if (pend2m[i]) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2m[i]);
        if (pend13[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[i]);
    }
    for (int i = 0; i < 4; i++)
        if (pend23[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev23[i]);
    if (pem) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1);
    if (pecpv) AscendC::WaitFlag<AscendC::HardEvent::V_M>(ecpv);
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// split-KV 芯内归并: 核 h 合并 8 个核分片的 (o, M, L) -> 芯级 (o, M, L); out [8头][128v][16q] f32, outml [8头][16 M][16 L]
extern "C" __global__ __aicore__ void k_kvmrg(GM_ADDR po, GM_ADDR pml, GM_ADDR out, GM_ADDR outml, GM_ADDR flags, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 64 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    int h = (int)AscendC::GetBlockIdx();
    GlobalTensor<float> gpo, gpml, gout, goml;
    gpo.SetGlobalBuffer((__gm__ float*)po);
    gpml.SetGlobalBuffer((__gm__ float*)pml);
    gout.SetGlobalBuffer((__gm__ float*)out);
    goml.SetGlobalBuffer((__gm__ float*)outml);
    LocalTensor<float> ml = ub.ReinterpretCast<float>(); // [8 核][32]
    LocalTensor<float> ms = ub[1024].ReinterpretCast<float>(); // M* [16]
    LocalTensor<float> lf = ub[1088].ReinterpretCast<float>(); // L* [16]
    LocalTensor<float> fc = ub[1152].ReinterpretCast<float>(); // 当前核 fo [16]
    LocalTensor<float> fcfull = ub[18432].ReinterpretCast<float>(); // fc 倍增铺满 [128][16]
    LocalTensor<float> oF = ub[2048].ReinterpretCast<float>(); // [128][16]
    LocalTensor<float> ot = ub[10240].ReinterpretCast<float>();
    AscendC::TEventID e2v = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::TEventID ev2 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
    bool pv2 = false;
    for (int c = 0; c < 8; c++) AscendC::DataCopy(ml[c * 32], gpml[((int64_t)c * 8 + h) * 32], 32);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Adds(ms, ml, 0.0f, 16);
    AscendC::PipeBarrier<PIPE_V>();
    for (int c = 1; c < 8; c++) {
        AscendC::Max(ms, ms, ml[c * 32], 16);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Duplicate(lf, 0.0f, 16);
    AscendC::Duplicate(oF, 0.0f, 2048);
    AscendC::PipeBarrier<PIPE_V>();
    for (int c = 0; c < 8; c++) {
        AscendC::Sub(fc, ml[c * 32], ms, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(fc, fc, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ml[c * 32 + 16], ml[c * 32 + 16], fc, 16); // L_c * fc
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(lf, lf, ml[c * 32 + 16], 16);
        AscendC::Adds(fcfull, fc, 0.0f, 16); // fc 倍增铺满 2048 (128 行 x 16 头)
        AscendC::PipeBarrier<PIPE_V>();
        for (int n2 = 16; n2 < 2048; n2 *= 2) {
            AscendC::Adds(fcfull[(uint32_t)n2], fcfull, 0.0f, n2);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (pv2) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2); pv2 = false; } // 上一轮 Add 读完 ot
        AscendC::DataCopy(ot, gpo[((int64_t)c * 8 + h) * 2048], 2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
        AscendC::Mul(ot, ot, fcfull, 2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(oF, oF, ot, 2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev2);
        pv2 = true;
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (pv2) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gout[(int64_t)h * 2048], oF, 2048);
    AscendC::DataCopy(goml[(int64_t)h * 32], ms, 16);
    AscendC::DataCopy(goml[(int64_t)h * 32 + 16], lf, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// ---- 注意力权重 W8A16 gemv (decode m=1, qkv 行切 / o 列切共用; 自 tests/npu_attn k_w8gv 探针产品化) ----
// w: 本芯本层打包 [blk][kf][16r][16k] i8 (blk = 16 输出行, kf = 16 k); sc: [blk][16] f16 每行 scale
// x: 紧凑 f16 [k] (片上散射进 L1 面板各 fractal 行0, m=2 mmad 只读行0/行1, 行1 垃圾不影响 y 行0)
// y: [nblk*16] f32 紧凑; nblk = 本芯总块数, 核间 (nblk*core/8, nblk*(core+1)/8) 自然均衡 (支持不整除)
// k 任意 16 倍数且 <= 6144 (面板 nkf*512B <= 192KB, w 槽固定 196608/245760)
struct AgvEv { // 相间复用的事件组 (每相开始/结束时 pending 全平衡)
    AscendC::TEventID e2v, e2vb, ev2, ev2b, e1m, em1, emv;
    AscendC::TEventID ev3[2], e3v2[2], e31[2], e13[2];
};

__aicore__ inline void agv_phase(LocalTensor<uint8_t>& ub, LocalTensor<uint8_t>& l1, LocalTensor<half>& l0a, LocalTensor<half>& l0b, LocalTensor<float>& l0c, AgvEv& ev,
                                 GM_ADDR w, GM_ADDR sc, GM_ADDR x, GM_ADDR y, int32_t nblk, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TEventID e2v = ev.e2v, e2vb = ev.e2vb, ev2 = ev.ev2, ev2b = ev.ev2b, e1m = ev.e1m, em1 = ev.em1, emv = ev.emv;
    AscendC::TEventID* ev3 = ev.ev3;
    AscendC::TEventID* e3v2 = ev.e3v2;
    AscendC::TEventID* e31 = ev.e31;
    AscendC::TEventID* e13 = ev.e13;
    int cores = (int)AscendC::GetBlockNum(), core = (int)AscendC::GetBlockIdx();
    int b0 = (int)((int64_t)nblk * core / cores), b1 = (int)((int64_t)nblk * (core + 1) / cores);
    int nkf = k / 16, nck = (nkf + 95) / 96;
    GlobalTensor<int8_t> gw;
    GlobalTensor<half> gsc, gx;
    GlobalTensor<float> gy;
    gw.SetGlobalBuffer((__gm__ int8_t*)w, (uint64_t)nblk * 16 * k);
    gsc.SetGlobalBuffer((__gm__ half*)sc, (uint64_t)nblk * 16);
    gx.SetGlobalBuffer((__gm__ half*)x, (uint64_t)k);
    gy.SetGlobalBuffer((__gm__ float*)y, (uint64_t)nblk * 16);
    db_gate(flags, gate_seq);
    // UB: wi8 双缓 2x24K @0; wfB 双缓 2x48K @49152; sc @147456; y @151552; x 紧凑 @155648
    constexpr uint32_t UW = 0, UF = 49152, US = 147456, UY = 151552, UX = 155648;
    { // x 紧凑 GM -> UB -> 散射 L1 面板 (fractal kf 的行0 = x[kf*16, +16), 其余行垃圾不读)
        AscendC::DataCopy(ub[UX].ReinterpretCast<half>(), gx, nkf * 16);
        AscendC::PipeBarrier<PIPE_ALL>();
        LocalTensor<half> l1h = l1.ReinterpretCast<half>();
        for (int g = 0; g < nkf; g += 16) {
            int nb = nkf - g < 16 ? nkf - g : 16; // UB->L1 跨步 nburst <=16 安全 (310P 坑)
            AscendC::DataCopy(l1h[(uint32_t)g * 256], ub[UX + (uint32_t)g * 32].ReinterpretCast<half>(), AscendC::DataCopyParams((uint16_t)nb, 1, 0, 15));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    constexpr uint64_t FULLM = 0xffffffffffffffffULL;
    AscendC::SetVectorMask<half>(FULLM, FULLM);
    bool p2vA = false, p2vB = false, pem = false, p3v[2] = {false, false}, p13[2] = {false, false};
    for (int rb = b0; rb < b1; rb++) {
        int64_t roff = (int64_t)rb * 16 * k;
        { // 预取 chunk0 + sc 到槽 0
            if (p2vA) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2); p2vA = false; }
            int ckf0 = nkf < 96 ? nkf : 96;
            AscendC::DataCopy(ub[UW].ReinterpretCast<int8_t>(), gw[roff], ckf0 * 256);
            AscendC::DataCopy(ub[US].ReinterpretCast<half>(), gsc[(int64_t)rb * 16], 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
        }
        for (int ck = 0; ck < nck; ck++) {
            int p = ck & 1;
            int ckf = nkf - ck * 96 < 96 ? nkf - ck * 96 : 96;
            LocalTensor<int8_t> wi = ub[UW + (uint32_t)p * 24576].ReinterpretCast<int8_t>();
            LocalTensor<half> wfB = ub[UF + (uint32_t)p * 49152].ReinterpretCast<half>();
            if (ck + 1 < nck) { // 预取下一 chunk 到对侧槽
                int nkf2 = nkf - (ck + 1) * 96 < 96 ? nkf - (ck + 1) * 96 : 96;
                if (p == 0) { if (p2vB) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2b); p2vB = false; } }
                else if (p2vA) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2); p2vA = false; }
                AscendC::DataCopy(ub[UW + (uint32_t)(p ^ 1) * 24576].ReinterpretCast<int8_t>(), gw[roff + (int64_t)(ck + 1) * 24576], nkf2 * 256);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p ? e2v : e2vb);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p ? e2vb : e2v);
            if (p3v[p]) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(e3v2[p]); p3v[p] = false; } // wfB 被 L1 拷贝读完
            AscendC::Cast<half, int8_t, false>(wfB, wi, RoundMode::CAST_NONE, FULLM, (uint8_t)(ckf * 2), AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p ? ev2b : ev2);
            if (p) p2vB = true; else p2vA = true;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3[p]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3[p]);
            if (p13[p]) { AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]); p13[p] = false; } // L1 槽 p 被装载完
            AscendC::DataCopy(l1[(uint32_t)(196608 + p * 49152)].ReinterpretCast<half>(), wfB, ckf * 256);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(e3v2[p]);
            p3v[p] = true;
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(e31[p]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(e31[p]);
            for (int mm = 0; mm * 32 < ckf; mm++) {
                int mkf = ckf - mm * 32 < 32 ? ckf - mm * 32 : 32;
                if (pem) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); pem = false; }
                AscendC::LoadData(l0a, l1[(uint32_t)((ck * 96 + mm * 32) * 512)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)mkf, 1, 0, 0, false, 0)); // A = x 面板
                AscendC::LoadData(l0b, l1[(uint32_t)(196608 + p * 49152 + mm * 16384)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint16_t)mkf, 1, 0, 0, false, 0)); // B = w [n][k] 内部序
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::Mmad(l0c, l0a, l0b, AscendC::MmadParams(2, 16, mkf * 16, 0, false, ck == 0 && mm == 0)); // y^T [2][16行], 行0 有效
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(em1);
                pem = true;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]);
            p13[p] = true;
        }
        AscendC::SetFlag<AscendC::HardEvent::M_V>(emv);
        AscendC::WaitFlag<AscendC::HardEvent::M_V>(emv);
        AscendC::DataCopyEnhancedParams ep;
        ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
        AscendC::DataCopy(ub[UY].ReinterpretCast<float>(), l0c, AscendC::DataCopyParams(1, 1, 0, 0), ep); // [16m][16n], 行0 = 本块 16 个输出
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast<float, half, false>(ub[UY + 1024].ReinterpretCast<float>(), ub[US].ReinterpretCast<half>(), RoundMode::CAST_NONE, FULLM, 1, AscendC::UnaryRepeatParams(1, 1, 8, 4)); // sc[16] -> f32
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<float>(0, 0xFFFF);
        AscendC::Mul<float, false>(ub[UY].ReinterpretCast<float>(), ub[UY].ReinterpretCast<float>(), ub[UY + 1024].ReinterpretCast<float>(), FULLM, 1, AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
        AscendC::SetVectorMask<half>(FULLM, FULLM);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[(int64_t)rb * 16], ub[UY].ReinterpretCast<float>(), 16); // 紧凑 y
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (p2vA) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2);
    if (p2vB) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2b);
    for (int i = 0; i < 2; i++) {
        if (p3v[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(e3v2[i]);
        if (p13[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[i]);
    }
    if (pem) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1);
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq); // 注: AscendC::GetSystemCycle 在 310P 返回 0 (已实测), kernel 内无可用计时源
}

__aicore__ inline void agv_init(AscendC::TPipe& pipe, AscendC::TBuf<AscendC::TPosition::VECCALC>& ub_buf, AscendC::TBuf<AscendC::TPosition::A1>& l1_buf,
                                AscendC::TBuf<AscendC::TPosition::A2>& l0a_buf, AscendC::TBuf<AscendC::TPosition::B2>& l0b_buf, AscendC::TBuf<AscendC::TPosition::CO1>& l0c_buf, AgvEv& ev)
{
    pipe.InitBuffer(ub_buf, 200 * 1024);
    pipe.InitBuffer(l1_buf, 288 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 4 * 1024);
    ev.e2v = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    ev.e2vb = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    ev.ev2 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
    ev.ev2b = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
    ev.e1m = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    ev.em1 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    ev.emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    for (int i = 0; i < 2; i++) {
        ev.ev3[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
        ev.e3v2[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>();
        ev.e31[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
        ev.e13[i] = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>();
    }
}

extern "C" __global__ __aicore__ void k_w8agv(GM_ADDR w, GM_ADDR sc, GM_ADDR x, GM_ADDR y, int32_t nblk, int32_t k, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    AgvEv ev;
    agv_init(pipe, ub_buf, l1_buf, l0a_buf, l0b_buf, l0c_buf, ev);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    agv_phase(ub, l1, l0a, l0b, l0c, ev, w, sc, x, y, nblk, k, flags, gate_seq, done_seq);
}

// qkv+o 两相合并版: 同一 kernel 两个门铃相 (x 共用上传缓冲, 相间由 host 回合协议互斥), 省一次 kernel 入队/派发
extern "C" __global__ __aicore__ void k_w8agv2(GM_ADDR w1, GM_ADDR sc1, GM_ADDR y1, int32_t nblk1, int32_t k1, int32_t seq1,
                                               GM_ADDR w2, GM_ADDR sc2, GM_ADDR y2, int32_t nblk2, int32_t k2, int32_t seq2, GM_ADDR x, GM_ADDR flags)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    AgvEv ev;
    agv_init(pipe, ub_buf, l1_buf, l0a_buf, l0b_buf, l0c_buf, ev);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    agv_phase(ub, l1, l0a, l0b, l0c, ev, w1, sc1, x, y1, nblk1, k1, flags, seq1, seq1);
    agv_phase(ub, l1, l0a, l0b, l0c, ev, w2, sc2, x, y2, nblk2, k2, flags, seq2, seq2);
}

// ---- 按维度拆 (头 x V 列) 的单头 decode 扫描: k_kvdec 的单头克隆, V 宽 vw 参数化 (128/组内芯数, 16/32/64/128) ----
// 本芯平面 (单头): K fractal 序 [cap/16组][6][512] i8 (全量 192 维), ksc/vsc [cap] f16, V [cap][vw] i8 (本芯列切片)
// qpkt: [3072 q面板(探针转置打包)][32B qsc] + 插入行 @3104: [192 K][32B scales (ksc,vsc)][vw V] (V @3328 对齐)
// 组内各芯 K/S/softmax 完全相同 (同数据同指令), o 为本芯 V 列切片, 互相零通信; 输出 o^T [vw v][16 q] 未归一 + (M, L)
extern "C" __global__ __aicore__ void k_kvdec1(GM_ADDR kq, GM_ADDR ksc, GM_ADDR vq, GM_ADDR vsc, GM_ADDR qpkt, GM_ADDR po, GM_ADDR pml,
                                               int32_t nrows, int32_t cap, int32_t ins_slot, int32_t vw, GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 228 * 1024);
    pipe.InitBuffer(l1_buf, 200 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 80 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<int8_t> l0a8 = l0a_buf.Get<int8_t>();
    LocalTensor<half> l0ah = l0a_buf.Get<half>();
    LocalTensor<int8_t> l0b8 = l0b_buf.Get<int8_t>();
    LocalTensor<half> l0bh = l0b_buf.Get<half>();
    LocalTensor<int32_t> l0ci = l0c_buf.Get<int32_t>();
    LocalTensor<float> l0cf = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    const int BK = 1024, TK = 256, VK = 256;
    constexpr uint32_t UA = 0, UBF = 65536, UP = 131072, UBR = 163840, UO = 196608, USC = 204800, UOA = 212992, UST = 221184, UINS = 222208;
    constexpr uint32_t L1K = 0, L1Q = 196608, L1V = 0, L1P = 131072;
    GlobalTensor<int8_t> gkq, gvq, gqp8;
    GlobalTensor<half> gksc, gvsc, gqph;
    GlobalTensor<float> gpo, gpml;
    gkq.SetGlobalBuffer((__gm__ int8_t*)kq);
    gksc.SetGlobalBuffer((__gm__ half*)ksc);
    gvq.SetGlobalBuffer((__gm__ int8_t*)vq);
    gvsc.SetGlobalBuffer((__gm__ half*)vsc);
    gqp8.SetGlobalBuffer((__gm__ int8_t*)qpkt);
    gqph.SetGlobalBuffer((__gm__ half*)qpkt);
    gpo.SetGlobalBuffer((__gm__ float*)po);
    gpml.SetGlobalBuffer((__gm__ float*)pml);
    db_gate(flags, gate_seq);
    if (ins_slot >= 0 && core == 7) { // 当前行插入: K 6x32B 跨步, scale 32B RMW, V 直写 (vw>=32) 或 32B RMW (vw=16)
        AscendC::DataCopy(ub[UINS].ReinterpretCast<int8_t>(), gqp8[3104], 352);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gkq[(int64_t)(ins_slot / 16) * 3072 + (ins_slot % 16) * 32], ub[UINS].ReinterpretCast<int8_t>(), AscendC::DataCopyParams(6, 1, 0, 15));
        if (vw >= 32) AscendC::DataCopy(gvq[(int64_t)ins_slot * vw], ub[UINS + 224].ReinterpretCast<int8_t>(), vw);
        AscendC::PipeBarrier<PIPE_ALL>();
        { // scale RMW
            int64_t kb32 = ((int64_t)ins_slot * 2) & ~31LL;
            AscendC::DataCopy(ub[UINS + 384].ReinterpretCast<half>(), gksc[kb32 / 2], 16);
            AscendC::DataCopy(ub[UINS + 416].ReinterpretCast<half>(), gvsc[kb32 / 2], 16);
            AscendC::PipeBarrier<PIPE_ALL>();
            ub[UINS + 384].ReinterpretCast<half>().SetValue((int)((int64_t)ins_slot * 2 - kb32) / 2, ub[UINS + 192].ReinterpretCast<half>().GetValue(0));
            ub[UINS + 416].ReinterpretCast<half>().SetValue((int)((int64_t)ins_slot * 2 - kb32) / 2, ub[UINS + 192].ReinterpretCast<half>().GetValue(1));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gksc[kb32 / 2], ub[UINS + 384].ReinterpretCast<half>(), 16);
            AscendC::DataCopy(gvsc[kb32 / 2], ub[UINS + 416].ReinterpretCast<half>(), 16);
        }
        if (vw == 16) { // V 切片 16B: 32B 窗口 RMW
            int64_t w = ((int64_t)ins_slot & ~1LL) * 16;
            AscendC::DataCopy(ub[UINS + 448].ReinterpretCast<int8_t>(), gvq[w], 32);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int i = 0; i < 16; i++) ub.SetValue(UINS + 448 + (ins_slot & 1) * 16 + i, ub.GetValue(UINS + 224 + i));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gvq[w], ub[UINS + 448].ReinterpretCast<int8_t>(), 32);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    int nbat = (nrows + BK - 1) / BK;
    int b0 = nbat * core / 8, b1 = nbat * (core + 1) / 8;
    AscendC::TEventID e2v = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::TEventID e21 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    AscendC::TEventID e1m = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    AscendC::TEventID em1 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    AscendC::TEventID emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    AscendC::TEventID ecpv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_M>();
    AscendC::TEventID ev3 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::TEventID ev3b = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::TEventID e2va[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>()};
    AscendC::TEventID ev2m[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>()};
    AscendC::TEventID ev23[4] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>()};
    AscendC::TEventID e13[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>()};
    AscendC::TEventID e31p[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>()};
    bool pend2m[2] = {false, false}, pend23[4] = {false, false, false, false}, pend13[2] = {false, false}, pem = false, pecpv = false;
    LocalTensor<int32_t> si32 = ub[UA].ReinterpretCast<int32_t>();
    LocalTensor<float> sf32 = ub[UBF].ReinterpretCast<float>();
    LocalTensor<half> pf = ub[UP].ReinterpretCast<half>();
    LocalTensor<float> brf = ub[UBR].ReinterpretCast<float>();
    LocalTensor<half> brh = ub[UO].ReinterpretCast<half>();
    LocalTensor<half> sqsc = ub[USC].ReinterpretCast<half>();
    LocalTensor<float> sqscf = ub[USC + 64].ReinterpretCast<float>();
    LocalTensor<half> ksch = ub[USC + 128].ReinterpretCast<half>();
    LocalTensor<float> kscf = ub[USC + 2176].ReinterpretCast<float>();
    LocalTensor<float> oacc = ub[UOA].ReinterpretCast<float>();
    LocalTensor<float> otmp = ub[UP].ReinterpretCast<float>();
    LocalTensor<float> sM = ub[UST].ReinterpretCast<float>();
    LocalTensor<float> sLa = ub[UST + 64].ReinterpretCast<float>();
    LocalTensor<float> nMv = ub[UST + 128].ReinterpretCast<float>();
    LocalTensor<float> foV = ub[UST + 192].ReinterpretCast<float>();
    LocalTensor<float> lbv = ub[UST + 512].ReinterpretCast<float>();
    AscendC::DataCopyEnhancedParams ep;
    ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    { // q 面板 + qsc (单头)
        AscendC::DataCopy(l1[L1Q].ReinterpretCast<int8_t>(), gqp8, 6 * 512);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
        AscendC::LoadData(l0b8, l1[L1Q].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 6, 1, 0, 0, true, 0));
        AscendC::DataCopy(sqsc, gqph[1536], 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
        AscendC::Cast(sqscf, sqsc, RoundMode::CAST_NONE, 16);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Duplicate(sM, -3e38f, 16);
    AscendC::Duplicate(sLa, 0.0f, 16);
    AscendC::Duplicate(oacc, 0.0f, vw * 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int b = b0; b < b1; b++) {
        int64_t kb = (int64_t)b * BK;
        int nk = nrows - kb < BK ? (int)(nrows - kb) : BK;
        AscendC::DataCopy(l1[L1K].ReinterpretCast<int8_t>(), gkq[kb * 192], BK * 192);
        AscendC::DataCopy(ksch, gksc[kb], BK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
        { // QK: 4 个 m=256 mmad -> 一次 drain (与 k_kvdec 相同)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
            for (int t = 0; t < 4; t++) {
                if (pem) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); pem = false; }
                AscendC::LoadData(l0a8, l1[L1K + (uint32_t)t * TK * 192].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 96, 1, 0, 0, false, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::Mmad(l0ci[t * 4096], l0a8, l0b8, AscendC::MmadParams(TK, 16, 192, 0, false, true));
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(em1);
                pem = true;
            }
            AscendC::SetFlag<AscendC::HardEvent::M_V>(emv);
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(emv);
            AscendC::DataCopy(si32, l0ci, AscendC::DataCopyParams(1, 64, 0, 0), ep);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        constexpr uint64_t FULL_ = 0xffffffffffffffffULL;
        AscendC::SetVectorMask<float>(FULL_, FULL_);
        AscendC::Cast<float, int32_t, false>(sf32, si32, RoundMode::CAST_NONE, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::Cast<float, int32_t, false>(sf32[255 * 64], si32[255 * 64], RoundMode::CAST_NONE, FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
        AscendC::Cast<float, half, false>(kscf, ksch, RoundMode::CAST_NONE, FULL_, 16, AscendC::UnaryRepeatParams(1, 1, 8, 4));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brf, kscf, 128, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul<float, false>(sf32, sf32, brf, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
        AscendC::Mul<float, false>(sf32[8], sf32[8], brf, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul<float, false>(sf32, sf32, sqscf, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
        AscendC::Mul<float, false>(sf32[8], sf32[8], sqscf[8], FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
        AscendC::PipeBarrier<PIPE_V>();
        if (nk < BK) {
            AscendC::Duplicate(sf32[(uint32_t)nk * 16], -3e38f, (BK - nk) * 16);
            AscendC::SetVectorMask<float>(FULL_, FULL_);
            AscendC::PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> mx = brf;
        AscendC::Max<float, false>(mx, sf32, sf32[512 * 16], FULL_, 128, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
        for (int el = 4096; el >= 16; el >>= 1) {
            if (el >= 64) {
                AscendC::Max<float, false>(mx, mx, mx[el], FULL_, (uint8_t)(el / 64), AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                AscendC::Max<float, false>(mx, mx, mx[el], FULL_, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::SetVectorMask<float>(FULL_, FULL_);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Max(nMv, sM, mx, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(foV, sM, nMv, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(foV, foV, 16);
        AscendC::Adds(sM, nMv, 0.0f, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<float, false>(sf32, sf32, nMv, FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
        AscendC::Sub<float, false>(sf32[8], sf32[8], nMv[8], FULL_, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp<float, false>(sf32, sf32, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::Exp<float, false>(sf32[255 * 64], sf32[255 * 64], FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast<half, float, false>(pf, sf32, RoundMode::CAST_NONE, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 4, 8));
        AscendC::Cast<half, float, false>(pf[255 * 64], sf32[255 * 64], RoundMode::CAST_NONE, FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 4, 8));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3);
        AscendC::PipeBarrier<PIPE_V>();
        for (int el = 8192; el >= 16; el >>= 1) {
            if (el >= 64) {
                AscendC::Add<float, false>(sf32, sf32, sf32[el], FULL_, (uint8_t)(el / 64), AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                AscendC::Add<float, false>(sf32, sf32, sf32[el], FULL_, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::SetVectorMask<float>(FULL_, FULL_);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Adds(lbv, sf32, 0.0f, 16);
        AscendC::Mul(sLa, sLa, foV, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(sLa, sLa, lbv, 16);
        AscendC::PipeBarrier<PIPE_ALL>();
        { // PV: vi 双缓 -> Cast/Mul -> v2 槽 -> L1 双槽 -> 转置装载 + m=vw f16 mmad
            LocalTensor<half> vh = ub[UBF].ReinterpretCast<half>();
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3);
            AscendC::SetVectorMask<half>(FULL_, FULL_);
            for (int s = 0; s < 4; s++) {
                int p = s & 1;
                LocalTensor<int8_t> vi = ub[UA + (uint32_t)p * 32768].ReinterpretCast<int8_t>();
                LocalTensor<half> vsl = ub[USC + 6272 + (uint32_t)p * 512].ReinterpretCast<half>();
                if (s >= 2 || pend2m[p]) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2m[p]); pend2m[p] = false; }
                AscendC::DataCopy(vi, gvq[(kb + (int64_t)s * VK) * vw], VK * vw);
                AscendC::DataCopy(vsl, gvsc[kb + (int64_t)s * VK], VK);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2va[p]);
            }
            for (int s = 0; s < 4; s++) {
                int p = s & 1;
                LocalTensor<int8_t> vi = ub[UA + (uint32_t)p * 32768].ReinterpretCast<int8_t>();
                LocalTensor<half> vsl = ub[USC + 6272 + (uint32_t)p * 512].ReinterpretCast<half>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2va[p]);
                if (vw == 128) {
                    AscendC::Cast<half, int8_t, false>(vh, vi, RoundMode::CAST_NONE, FULL_, 255, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::Cast<half, int8_t, false>(vh[255 * 128], vi[255 * 128], RoundMode::CAST_NONE, FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                } else {
                    AscendC::Cast<half, int8_t, false>(vh, vi, RoundMode::CAST_NONE, FULL_, (uint8_t)(2 * vw), AscendC::UnaryRepeatParams(1, 1, 8, 4));
                }
                AscendC::Brcb(brh, vsl, 32, AscendC::BrcbRepeatParams(1, 8));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev2m[p]);
                pend2m[p] = true;
                AscendC::PipeBarrier<PIPE_V>();
                for (int wb = 0; wb < vw / 16; wb++) {
                    int q2 = wb & 3;
                    LocalTensor<half> v2 = ub[UBR + (uint32_t)q2 * 8192].ReinterpretCast<half>();
                    if (pend23[q2]) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev23[q2]); pend23[q2] = false; }
                    AscendC::Mul<half, false>(v2, vh[wb * 16], brh, FULL_, 32, AscendC::BinaryRepeatParams(1, (uint16_t)(vw / 16), 1, 8, (uint8_t)(vw / 2), 8));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3b);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3b);
                    if (wb == 0 && pend13[p]) { AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]); pend13[p] = false; }
                    AscendC::DataCopy(l1[(uint32_t)(L1V + p * 65536 + wb * 8192)].ReinterpretCast<half>(), v2, 4096);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev23[q2]);
                    pend23[q2] = true;
                }
                AscendC::DataCopy(l1[(uint32_t)(L1P + p * 8192)].ReinterpretCast<half>(), pf[(uint32_t)s * VK * 16], VK * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(e31p[p]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(e31p[p]);
                if (pem) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); pem = false; }
                if (vw == 128) {
                    AscendC::LoadData(l0ah, l1[(uint32_t)(L1V + p * 65536)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 64, 1, 0, 0, true, 0));
                    AscendC::LoadData(l0ah[64 * 256], l1[(uint32_t)(L1V + p * 65536 + 32768)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 64, 1, 0, 0, true, 0));
                } else {
                    AscendC::LoadData(l0ah, l1[(uint32_t)(L1V + p * 65536)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint8_t)vw, 1, 0, 0, true, 0));
                }
                AscendC::LoadData(l0bh[16384], l1[(uint32_t)(L1P + p * 8192)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 16, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]);
                pend13[p] = true;
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                if (s == 0 && pecpv) { AscendC::WaitFlag<AscendC::HardEvent::V_M>(ecpv); pecpv = false; }
                AscendC::Mmad(l0cf[16384], l0ah, l0bh[16384], AscendC::MmadParams(vw, 16, VK, 0, false, s == 0));
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(em1);
                pem = true;
            }
        }
        { // 批尾: drain + oacc = oacc*fo + otmp
            AscendC::SetFlag<AscendC::HardEvent::M_V>(emv);
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(emv);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(otmp, l0cf[16384], AscendC::DataCopyParams(1, (uint16_t)(vw / 16), 0, 0), ep);
            AscendC::SetFlag<AscendC::HardEvent::V_M>(ecpv);
            pecpv = true;
            AscendC::PipeBarrier<PIPE_V>();
            LocalTensor<float> fofull = ub[UP + 8192].ReinterpretCast<float>();
            AscendC::Adds(fofull, foV, 0.0f, 16);
            AscendC::PipeBarrier<PIPE_V>();
            for (int n2 = 16; n2 < vw * 16; n2 *= 2) {
                AscendC::Adds(fofull[(uint32_t)n2], fofull, 0.0f, n2);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Mul(oacc, oacc, fofull, vw * 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(oacc, oacc, otmp, vw * 16);
            constexpr uint64_t FULLF = 0xffffffffffffffffULL;
            AscendC::SetVectorMask<half>(FULLF, FULLF);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gpo[(int64_t)core * vw * 16], oacc, vw * 16);
    AscendC::DataCopy(gpml[(int64_t)core * 32], sM, 16);
    AscendC::DataCopy(gpml[(int64_t)core * 32 + 16], sLa, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < 2; i++) {
        if (pend2m[i]) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2m[i]);
        if (pend13[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[i]);
    }
    for (int i = 0; i < 4; i++)
        if (pend23[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev23[i]);
    if (pem) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1);
    if (pecpv) AscendC::WaitFlag<AscendC::HardEvent::V_M>(ecpv);
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// 单头芯内归并: 合并 8 核分片 (o, M, L) -> 芯级; grid 8 (核 0 干活, 其余只写完成槽, poll_done 要求 8 槽齐); out = o^T [vw v][16 q] f32 (未归一), outml [16 M][16 L]
extern "C" __global__ __aicore__ void k_kvmrg1(GM_ADDR po, GM_ADDR pml, GM_ADDR out, GM_ADDR outml, int32_t vw, GM_ADDR flags, int32_t done_seq)
{
    if (AscendC::GetBlockIdx() != 0) { db_done(flags, done_seq); return; }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 64 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    GlobalTensor<float> gpo, gpml, gout, goml;
    gpo.SetGlobalBuffer((__gm__ float*)po);
    gpml.SetGlobalBuffer((__gm__ float*)pml);
    gout.SetGlobalBuffer((__gm__ float*)out);
    goml.SetGlobalBuffer((__gm__ float*)outml);
    LocalTensor<float> ml = ub.ReinterpretCast<float>(); // [8 核][32]
    LocalTensor<float> ms = ub[1024].ReinterpretCast<float>();
    LocalTensor<float> lf = ub[1088].ReinterpretCast<float>();
    LocalTensor<float> fc = ub[1152].ReinterpretCast<float>();
    LocalTensor<float> fcfull = ub[18432].ReinterpretCast<float>(); // [vw][16] 铺满
    LocalTensor<float> oF = ub[2048].ReinterpretCast<float>();
    LocalTensor<float> ot = ub[10240].ReinterpretCast<float>();
    AscendC::TEventID e2v = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::TEventID ev2 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
    bool pv2 = false;
    for (int c = 0; c < 8; c++) AscendC::DataCopy(ml[c * 32], gpml[(int64_t)c * 32], 32);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Adds(ms, ml, 0.0f, 16);
    AscendC::PipeBarrier<PIPE_V>();
    for (int c = 1; c < 8; c++) {
        AscendC::Max(ms, ms, ml[c * 32], 16);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Duplicate(lf, 0.0f, 16);
    AscendC::Duplicate(oF, 0.0f, vw * 16);
    AscendC::PipeBarrier<PIPE_V>();
    for (int c = 0; c < 8; c++) {
        AscendC::Sub(fc, ml[c * 32], ms, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(fc, fc, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(ml[c * 32 + 16], ml[c * 32 + 16], fc, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(lf, lf, ml[c * 32 + 16], 16);
        AscendC::Adds(fcfull, fc, 0.0f, 16);
        AscendC::PipeBarrier<PIPE_V>();
        for (int n2 = 16; n2 < vw * 16; n2 *= 2) {
            AscendC::Adds(fcfull[(uint32_t)n2], fcfull, 0.0f, n2);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (pv2) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2); pv2 = false; }
        AscendC::DataCopy(ot, gpo[(int64_t)c * vw * 16], vw * 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
        AscendC::Mul(ot, ot, fcfull, vw * 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(oF, oF, ot, vw * 16);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev2);
        pv2 = true;
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (pv2) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gout, oF, vw * 16);
    AscendC::DataCopy(goml, ms, 16);
    AscendC::DataCopy(goml[16], lf, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    db_done(flags, done_seq);
}

// ---- 按维度拆的单头 prefill 注意力: 工作项 = 128 q 行 tile (8 token x 16 q头), 核间轮转, 免芯内归并 ----
// 平面与 k_kvdec1 同格式 (单头, V 宽 vw)。q 面板 per tile: 8 个 decode 格式面板拼接 + qsc f16[128], 24832B
// 因果界片上算: token t 的 key 上界 = pos0 + t + 1 (t >= T 的 pad 列 = 0, 死列由归一化侧 fo=0 湮灭)
// 输出 per tile j: po[j*8*vw*16] = [8 tt][vw v][16 q] f32 (未归一, vsc 已折进 P), pml[j*256] = [128 M][128 L]
extern "C" __global__ __aicore__ void k_kvpf1(GM_ADDR kq, GM_ADDR ksc, GM_ADDR vq, GM_ADDR vsc, GM_ADDR qp,
                                              GM_ADDR po, GM_ADDR pml, int32_t ntile, int32_t T, int32_t pos0, int32_t cap, int32_t vw,
                                              GM_ADDR flags, int32_t gate_seq, int32_t done_seq)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 208 * 1024);
    pipe.InitBuffer(l1_buf, 128 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 128 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<int8_t> l0a8 = l0a_buf.Get<int8_t>();
    LocalTensor<half> l0ah = l0a_buf.Get<half>();
    LocalTensor<int8_t> l0b8 = l0b_buf.Get<int8_t>();
    LocalTensor<half> l0bh = l0b_buf.Get<half>();
    LocalTensor<int32_t> l0ci = l0c_buf.Get<int32_t>();
    LocalTensor<float> l0cf = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    const int KB = 64;
    // UB: si32@0 32K | sf32@32768 32K (两者批尾借作 otmp) | pf@65536 16K | vh@81920 16K | vi@98304 8K | v2@106496 2K | vscbh@108544 2K
    // | oacc@114688 <=64K | scr@180224 16K | 标量区@196608
    constexpr uint32_t UA = 0, UBF = 32768, UP = 65536, UV = 81920, UVI = 98304, UV2 = 106496, UVB = 108544, UOA = 114688, UBR = 180224, USC = 196608;
    constexpr uint32_t L1Q = 0, L1K = 24576, L1P = 36864, L1V = 53248;
    GlobalTensor<int8_t> gkq, gvq, gqp8;
    GlobalTensor<half> gksc, gvsc, gqph;
    GlobalTensor<float> gpo, gpml;
    gkq.SetGlobalBuffer((__gm__ int8_t*)kq);
    gksc.SetGlobalBuffer((__gm__ half*)ksc);
    gvq.SetGlobalBuffer((__gm__ int8_t*)vq);
    gvsc.SetGlobalBuffer((__gm__ half*)vsc);
    gqp8.SetGlobalBuffer((__gm__ int8_t*)qp);
    gqph.SetGlobalBuffer((__gm__ half*)qp);
    gpo.SetGlobalBuffer((__gm__ float*)po);
    gpml.SetGlobalBuffer((__gm__ float*)pml);
    LocalTensor<int32_t> si32 = ub[UA].ReinterpretCast<int32_t>();
    LocalTensor<float> sf32 = ub[UBF].ReinterpretCast<float>();
    LocalTensor<float> otmp = ub[UA].ReinterpretCast<float>(); // 批尾借 si32+sf32 区
    LocalTensor<half> pf = ub[UP].ReinterpretCast<half>();
    LocalTensor<half> vh = ub[UV].ReinterpretCast<half>();
    LocalTensor<int8_t> vi = ub[UVI].ReinterpretCast<int8_t>();
    LocalTensor<half> v2 = ub[UV2].ReinterpretCast<half>();
    LocalTensor<half> vscbh = ub[UVB].ReinterpretCast<half>();
    LocalTensor<float> oacc = ub[UOA].ReinterpretCast<float>();
    LocalTensor<float> scr = ub[UBR].ReinterpretCast<float>();
    LocalTensor<half> ksch = ub[USC].ReinterpretCast<half>();
    LocalTensor<half> qsch = ub[USC + 128].ReinterpretCast<half>();
    LocalTensor<half> vsclh = ub[USC + 384].ReinterpretCast<half>();
    LocalTensor<float> kscf = ub[USC + 512].ReinterpretCast<float>();
    LocalTensor<float> qscf = ub[USC + 768].ReinterpretCast<float>();
    LocalTensor<float> brf = ub[USC + 1280].ReinterpretCast<float>();
    LocalTensor<float> sM = ub[USC + 3328].ReinterpretCast<float>();
    LocalTensor<float> sLa = ub[USC + 3840].ReinterpretCast<float>();
    LocalTensor<float> nMv = ub[USC + 4352].ReinterpretCast<float>();
    LocalTensor<float> foV = ub[USC + 4864].ReinterpretCast<float>();
    LocalTensor<float> lbv = ub[USC + 5376].ReinterpretCast<float>();
    LocalTensor<float> mxv = ub[USC + 5888].ReinterpretCast<float>();
    AscendC::DataCopyEnhancedParams ep;
    ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    constexpr uint64_t FULL_ = 0xffffffffffffffffULL;
    db_gate(flags, gate_seq);
    AscendC::SetVectorMask<float>(FULL_, FULL_);
    for (int j = core; j < ntile; j += 8) {
        int64_t pb = j;
        AscendC::DataCopy(l1[L1Q].ReinterpretCast<int8_t>(), gqp8[pb * 24832], 24576);
        AscendC::DataCopy(qsch, gqph[(pb * 24832 + 24576) / 2], 128);
        AscendC::PipeBarrier<PIPE_ALL>();
        int nb[8], kmax = 0;
        for (int tt = 0; tt < 8; tt++) {
            int t = j * 8 + tt;
            nb[tt] = t < T ? pos0 + t + 1 : 0;
            if (nb[tt] > kmax) kmax = nb[tt];
        }
        for (int tt = 0; tt < 8; tt++) // 面板 = 8 个 decode 格式子面板 ([N1][K1] 序)
            AscendC::LoadData(l0b8[tt * 3072], l1[L1Q + (uint32_t)tt * 3072].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 6, 1, 0, 0, true, 0));
        AscendC::Cast<float, half, false>(qscf, qsch, RoundMode::CAST_NONE, FULL_, 2, AscendC::UnaryRepeatParams(1, 1, 8, 4));
        AscendC::Duplicate(sM, -3e38f, 128);
        AscendC::Duplicate(sLa, 0.0f, 128);
        AscendC::Duplicate(oacc, 0.0f, vw * 64);
        AscendC::Duplicate(oacc[(uint32_t)vw * 64], 0.0f, vw * 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        int nkb = (kmax + KB - 1) / KB;
        for (int b = 0; b < nkb; b++) {
            int k0 = b * KB;
            { // QK: 8 发 n=16 mmad -> S 分块 [8 tt][64 key][16 q]
                AscendC::DataCopy(l1[L1K].ReinterpretCast<int8_t>(), gkq[(int64_t)k0 * 192], KB * 192);
                AscendC::DataCopy(ksch, gksc[k0], KB);
                AscendC::DataCopy(vi, gvq[(int64_t)k0 * vw], KB * vw);
                AscendC::DataCopy(vsclh, gvsc[k0], KB);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0a8, l1[L1K].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 24, 1, 0, 0, false, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int tt = 0; tt < 8; tt++)
                    AscendC::Mmad(l0ci[tt * 1024], l0a8, l0b8[tt * 3072], AscendC::MmadParams(KB, 16, 192, 0, false, true));
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(si32, l0ci, AscendC::DataCopyParams(1, 32, 0, 0), ep);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::Cast<float, int32_t, false>(sf32, si32, RoundMode::CAST_NONE, FULL_, 128, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Cast<float, half, false>(kscf, ksch, RoundMode::CAST_NONE, FULL_, 1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Brcb(brf, kscf, 8, AscendC::BrcbRepeatParams(1, 8)); // [64 key][8 f32 同值]
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int tt = 0; tt < 8; tt++) { // qsc (每列常量)
                AscendC::Mul<float, false>(sf32[(uint32_t)tt * 1024], sf32[(uint32_t)tt * 1024], qscf[tt * 16], FULL_, 8, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
                AscendC::Mul<float, false>(sf32[(uint32_t)tt * 1024 + 8], sf32[(uint32_t)tt * 1024 + 8], qscf[tt * 16 + 8], FULL_, 8, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int tt = 0; tt < 8; tt++) { // ksc (每行标量)
                AscendC::Mul<float, false>(sf32[(uint32_t)tt * 1024], sf32[(uint32_t)tt * 1024], brf, FULL_, 8, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
                AscendC::Mul<float, false>(sf32[(uint32_t)tt * 1024 + 8], sf32[(uint32_t)tt * 1024 + 8], brf, FULL_, 8, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int tt = 0; tt < 8; tt++) { // 因果掩码: 块 tt 行 >= nb[tt]-k0 置 -3e38 (连续)
                int bq = nb[tt] - k0;
                if (bq < 0) bq = 0;
                if (bq < KB) AscendC::Duplicate(sf32[(uint32_t)tt * 1024 + (uint32_t)bq * 16], -3e38f, (KB - bq) * 16);
            }
            AscendC::SetVectorMask<float>(FULL_, FULL_);
            AscendC::PipeBarrier<PIPE_V>();
            { // 列向 max 对折 (每 tt 独立) -> mxv[128]
                for (int tt = 0; tt < 8; tt++)
                    AscendC::Max<float, false>(scr[(uint32_t)tt * 512], sf32[(uint32_t)tt * 1024], sf32[(uint32_t)tt * 1024 + 512], FULL_, 8, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                for (int el = 256; el >= 16; el >>= 1) {
                    if (el < 64) AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                    for (int tt = 0; tt < 8; tt++)
                        AscendC::Max<float, false>(scr[(uint32_t)tt * 512], scr[(uint32_t)tt * 512], scr[(uint32_t)tt * 512 + (uint32_t)el], FULL_, el >= 64 ? (uint8_t)(el / 64) : (uint8_t)1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    if (el < 64) AscendC::SetVectorMask<float>(FULL_, FULL_);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (int tt = 0; tt < 8; tt++) AscendC::Adds(mxv[tt * 16], scr[(uint32_t)tt * 512], 0.0f, 16);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Max(nMv, sM, mxv, 128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(foV, sM, nMv, 128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(foV, foV, 128);
            AscendC::Adds(sM, nMv, 0.0f, 128);
            AscendC::PipeBarrier<PIPE_V>();
            for (int tt = 0; tt < 8; tt++) { // S -= nM (每列常量)
                AscendC::Sub<float, false>(sf32[(uint32_t)tt * 1024], sf32[(uint32_t)tt * 1024], nMv[tt * 16], FULL_, 8, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
                AscendC::Sub<float, false>(sf32[(uint32_t)tt * 1024 + 8], sf32[(uint32_t)tt * 1024 + 8], nMv[tt * 16 + 8], FULL_, 8, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp<float, false>(sf32, sf32, FULL_, 128, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<half, float, false>(pf, sf32, RoundMode::CAST_NONE, FULL_, 128, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::PipeBarrier<PIPE_V>();
            { // vsc 折进 P (f16 每行标量): vscbh [64 key][16 half 同值], pf 分块 [8 tt][64][16]
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Brcb(vscbh, vsclh, 8, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetVectorMask<half>(FULL_, FULL_);
                for (int tt = 0; tt < 8; tt++)
                    AscendC::Mul<half, false>(pf[(uint32_t)tt * 1024], pf[(uint32_t)tt * 1024], vscbh, FULL_, 8, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::SetVectorMask<float>(FULL_, FULL_);
                AscendC::PipeBarrier<PIPE_V>();
            }
            { // L 对折 (就地毁 sf32) -> lbv; La = La*fo + Lb
                for (int el = 512; el >= 16; el >>= 1) {
                    if (el < 64) AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                    for (int tt = 0; tt < 8; tt++)
                        AscendC::Add<float, false>(sf32[(uint32_t)tt * 1024], sf32[(uint32_t)tt * 1024], sf32[(uint32_t)tt * 1024 + (uint32_t)el], FULL_, el >= 64 ? (uint8_t)(el / 64) : (uint8_t)1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    if (el < 64) AscendC::SetVectorMask<float>(FULL_, FULL_);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (int tt = 0; tt < 8; tt++) AscendC::Adds(lbv[tt * 16], sf32[(uint32_t)tt * 1024], 0.0f, 16);
                AscendC::Mul(sLa, sLa, foV, 128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(sLa, sLa, lbv, 128);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            { // PV: 8 发 n=16 f16 mmad, o^T 分块 [8 tt][vw v][16 q]
                AscendC::Cast<half, int8_t, false>(vh, vi, RoundMode::CAST_NONE, FULL_, (uint8_t)(vw / 2), AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::PipeBarrier<PIPE_V>();
                for (int vb = 0; vb < vw / 16; vb++) { // 跨步 Adds 转分形 (vb 主序), v2 [64 key][16 v]
                    AscendC::Adds<half, false>(v2, vh[vb * 16], (half)0.0f, FULL_, 8, AscendC::UnaryRepeatParams(1, (uint16_t)(vw / 16), 8, (uint8_t)(vw / 2)));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(l1[(uint32_t)(L1V + vb * 2048)].ReinterpretCast<half>(), v2, 1024);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopy(l1[L1P].ReinterpretCast<half>(), pf, KB * 128);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::LoadData(l0ah, l1[L1V].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, (uint8_t)(vw / 4), 1, 0, 0, true, 0));
                AscendC::LoadData(l0bh[16384], l1[L1P].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 32, 1, 0, 0, true, 0));
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int tt = 0; tt < 8; tt++)
                    AscendC::Mmad(l0cf[16384 + tt * vw * 16], l0ah, l0bh[16384 + tt * 1024], AscendC::MmadParams(vw, 16, KB, 0, false, true));
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(otmp, l0cf[16384], AscendC::DataCopyParams(1, (uint16_t)(vw / 2), 0, 0), ep);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            { // oacc = oacc*fo + otmp
                for (int tt = 0; tt < 8; tt++) {
                    AscendC::Mul<float, false>(oacc[(uint32_t)tt * vw * 16], oacc[(uint32_t)tt * vw * 16], foV[tt * 16], FULL_, (uint8_t)(vw / 8), AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
                    AscendC::Mul<float, false>(oacc[(uint32_t)tt * vw * 16 + 8], oacc[(uint32_t)tt * vw * 16 + 8], foV[tt * 16 + 8], FULL_, (uint8_t)(vw / 8), AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(oacc, oacc, otmp, vw * 64); // 两段 (vw=128 时 repeat 超 255)
                AscendC::Add(oacc[(uint32_t)vw * 64], oacc[(uint32_t)vw * 64], otmp[(uint32_t)vw * 64], vw * 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        AscendC::DataCopy(gpo[pb * 8 * vw * 16], oacc, 8 * vw * 16);
        AscendC::DataCopy(gpml[pb * 256], sM, 128);
        AscendC::DataCopy(gpml[pb * 256 + 128], sLa, 128);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    db_done(flags, done_seq);
}
