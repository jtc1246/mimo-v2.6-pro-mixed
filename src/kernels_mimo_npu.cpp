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
