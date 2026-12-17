// 310P decode 注意力形状探针: 每核扫自己的 key 区间, 批 1024 key
// S^T = K·q^T (b8 i8xi8 mmad, K 行天然 A fractal 免反量化) -> f32 缩放 (ksc brcb + qsc blk0) -> 对折 max -> exp -> P f16 -> PV (V i8->f16, f16 mmad, o^T 累加 L0C)
// 简化: 按批 softmax (批内 max, 无跨批 rescale), o 跨批直接累加 -> 单批配置与 host 精确对拍; 多批只测吞吐
// abl 掩码 (运行时分支): 1 跳 QK mmad+drain 2 跳 softmax 向量 4 跳 V 全路径 8 跳 K 拷贝
#include "kernel_operator.h"

using AscendC::LocalTensor;
using AscendC::GlobalTensor;
using AscendC::RoundMode;

namespace {

constexpr uint64_t FULL = 0xffffffffffffffffULL;
constexpr int BK = 1024, TK = 256, VK = 256; // 批 key / QK 子块 / V 子批; 转置 LoadData: fractal j = 源线性第 j 个 512B 块内转置, repeat 必须 <=64
// UB: A = S i32 drain 区 (PV 阶段借放 V i8), B = f32 工作区 (PV 阶段借放 V f16), P, brcb 草稿, o drain, 小杂项
constexpr uint32_t UA = 0, UBF = 65536, UP = 131072, UBR = 163840, UO = 196608, USC = 204800, UEND = 212992;
constexpr uint32_t L1K = 0, L1Q = 196608, L1V = 0, L1P = 131072, L1END = 199680; // PV 双槽全部复用 K 区 (QK 装载完后字节已死): V 槽 0/65536, P 槽 131072/139264

} // namespace

extern "C" __global__ __aicore__ void k_adec(GM_ADDR kq, GM_ADDR ksc, GM_ADDR qb, GM_ADDR qsc, GM_ADDR vq, GM_ADDR vsc,
                                             GM_ADDR out_o, GM_ADDR out_ml, int32_t nper, int32_t abl) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, UEND);
    pipe.InitBuffer(l1_buf, L1END);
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
    int64_t k0 = (int64_t)core * nper;
    GlobalTensor<int8_t> gkq, gvq, gqb;
    GlobalTensor<half> gksc, gvsc, gqsc;
    GlobalTensor<float> go, gml;
    gkq.SetGlobalBuffer((__gm__ int8_t*)kq);
    gksc.SetGlobalBuffer((__gm__ half*)ksc);
    gqb.SetGlobalBuffer((__gm__ int8_t*)qb);
    gqsc.SetGlobalBuffer((__gm__ half*)qsc);
    gvq.SetGlobalBuffer((__gm__ int8_t*)vq);
    gvsc.SetGlobalBuffer((__gm__ half*)vsc);
    go.SetGlobalBuffer((__gm__ float*)out_o);
    gml.SetGlobalBuffer((__gm__ float*)out_ml);
    // 事件 (预分配, 每批内 Set/Wait 平衡)
    AscendC::TEventID e2v = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::TEventID e21 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    AscendC::TEventID e1m = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    AscendC::TEventID em1 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    AscendC::TEventID emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    AscendC::TEventID e31 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>();
    AscendC::TEventID ev3 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::TEventID ev3b = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::TEventID e2va[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>()};
    AscendC::TEventID ev2m[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>()};
    AscendC::TEventID ev23[4] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>()};
    AscendC::TEventID e13[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>()};
    AscendC::TEventID e31p[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>()};
    bool pend2m[2] = {false, false}, pend23[4] = {false, false, false, false}, pend13[2] = {false, false};
    // q^T 常驻 L0B[0]: 6 个 b8 fractal 转置装载 (host 已按 src[32r+2n+p] 打包)
    AscendC::DataCopy(l1[L1Q].ReinterpretCast<int8_t>(), gqb, 6 * 512);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
    AscendC::LoadData(l0b8, l1[L1Q].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 6, 1, 0, 0, true, 0));
    // qsc 常驻 UB (f32)
    LocalTensor<half> sqsc = ub[USC].ReinterpretCast<half>();
    LocalTensor<float> sqscf = ub[USC + 64].ReinterpretCast<float>();
    AscendC::DataCopy(sqsc, gqsc, 16);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
    AscendC::Cast(sqscf, sqsc, RoundMode::CAST_NONE, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> si32 = ub[UA].ReinterpretCast<int32_t>(); // [1024][16] drain
    LocalTensor<float> sf32 = ub[UBF].ReinterpretCast<float>(); // [1024][16] 工作区
    LocalTensor<half> pf = ub[UP].ReinterpretCast<half>(); // P [1024][16]
    LocalTensor<float> brf = ub[UBR].ReinterpretCast<float>(); // ksc brcb [1024][8] / fold 草稿
    LocalTensor<half> brh = ub[UO].ReinterpretCast<half>(); // vsc brcb [256][16] (借 oacc 区, PV 期间 oacc 未用; UBR 整块给 vh2 四槽)
    LocalTensor<half> ksch = ub[USC + 128].ReinterpretCast<half>(); // [1024]
    LocalTensor<float> kscf = ub[USC + 2176].ReinterpretCast<float>(); // [1024]
    LocalTensor<half> vsch = ub[USC + 6272].ReinterpretCast<half>(); // [256]
    LocalTensor<float> oacc = ub[UO].ReinterpretCast<float>(); // o^T [128][16]
    AscendC::DataCopyEnhancedParams ep;
    ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    int nbat = nper / BK;
    bool fst = true; // 全局首个 mmad 前不等 em1, 之后 LoadData/Mmad 严格交替
    for (int b = 0; b < nbat; b++) {
        int64_t kb = k0 + (int64_t)b * BK;
        if (!(abl & 8)) AscendC::DataCopy(l1[L1K].ReinterpretCast<int8_t>(), gkq[kb * 192], BK * 192); // K 批 (fractal 连续)
        AscendC::DataCopy(ksch, gksc[kb], BK);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
        if (!(abl & 1)) { // QK: 4 个 m=256 mmad -> L0C [4][16 M1][16m][16h] i32 -> 一次 drain
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(e21);
            for (int t = 0; t < 4; t++) {
                if (!fst) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1);
                fst = false;
                AscendC::LoadData(l0a8, l1[L1K + (uint32_t)t * TK * 192].ReinterpretCast<int8_t>(), AscendC::LoadData2DParams(0, 96, 1, 0, 0, false, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::Mmad(l0ci[t * 4096], l0a8, l0b8, AscendC::MmadParams(TK, 16, 192, 0, false, true));
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(em1);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_V>(emv);
            AscendC::WaitFlag<AscendC::HardEvent::M_V>(emv);
            AscendC::DataCopy(si32, l0ci, AscendC::DataCopyParams(1, 64, 0, 0), ep); // 64 个 1KB 矩阵块
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if (!(abl & 2)) {
            AscendC::SetVectorMask<float>(FULL, FULL);
            AscendC::Cast<float, int32_t, false>(sf32, si32, RoundMode::CAST_NONE, FULL, 255, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Cast<float, int32_t, false>(sf32[255 * 64], si32[255 * 64], RoundMode::CAST_NONE, FULL, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
            AscendC::Cast<float, half, false>(kscf, ksch, RoundMode::CAST_NONE, FULL, 16, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(brf, kscf, 128, AscendC::BrcbRepeatParams(1, 8)); // [1024][8]
            AscendC::PipeBarrier<PIPE_V>();
            // 每 rep 8 个偶(奇)块 = 8 个 key 的半行; src1 = 对应 8 个 brcb 块
            AscendC::Mul<float, false>(sf32, sf32, brf, FULL, 128, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
            AscendC::Mul<float, false>(sf32[8], sf32[8], brf, FULL, 128, AscendC::BinaryRepeatParams(2, 2, 1, 16, 16, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(sf32, sf32, sqscf, FULL, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::Mul<float, false>(sf32[8], sf32[8], sqscf[8], FULL, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            LocalTensor<float> mx = brf; // 对折 max -> mx[0..16] = 批 max
            AscendC::Max<float, false>(mx, sf32, sf32[512 * 16], FULL, 128, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            for (int el = 4096; el >= 16; el >>= 1) { // 当前长度 2*el -> el
                if (el >= 64) {
                    AscendC::Max<float, false>(mx, mx, mx[el], FULL, (uint8_t)(el / 64), AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                } else {
                    AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                    AscendC::Max<float, false>(mx, mx, mx[el], FULL, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::SetVectorMask<float>(FULL, FULL);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Sub<float, false>(sf32, sf32, mx, FULL, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::Sub<float, false>(sf32[8], sf32[8], mx[8], FULL, 128, AscendC::BinaryRepeatParams(2, 2, 0, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp<float, false>(sf32, sf32, FULL, 255, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Exp<float, false>(sf32[255 * 64], sf32[255 * 64], FULL, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<half, float, false>(pf, sf32, RoundMode::CAST_NONE, FULL, 255, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::Cast<half, float, false>(pf[255 * 64], sf32[255 * 64], RoundMode::CAST_NONE, FULL, 1, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3); // pf 写毕 -> MTE3 可读 (PIPE_ALL 不足以压住这条序, 实测)
            AscendC::PipeBarrier<PIPE_V>();
            for (int el = 8192; el >= 16; el >>= 1) { // L = 对折 sum (就地)
                if (el >= 64) {
                    AscendC::Add<float, false>(sf32, sf32, sf32[el], FULL, (uint8_t)(el / 64), AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                } else {
                    AscendC::SetVectorMask<float>(0, (1ULL << el) - 1);
                    AscendC::Add<float, false>(sf32, sf32, sf32[el], FULL, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::SetVectorMask<float>(FULL, FULL);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gml[(int64_t)core * 32], mx, 16); // (bm, L) 最后一批留档
            AscendC::DataCopy(gml[(int64_t)core * 32 + 16], sf32, 16);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2v);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3); // 配平 (softmax 跳过时)
        }
        if (abl & 16) { // 诊断: P 由 host 直接提供 (qsc 缓冲 32 元素之后)
            AscendC::DataCopy(pf, gqsc[32], BK * 16);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (abl & 128) { // 诊断: pf 经 GM 弹跳 (V 写 -> MTE3 出 -> MTE2 回)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3);
            AscendC::DataCopy(gqsc[32], pf, BK * 16);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(pf, gqsc[32], BK * 16);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (!(abl & 4)) { // PV 软件流水: vi 双缓冲 (MTE2 预取) -> Cast/Mul (V) -> vh2 8KB 乒乓 -> L1 双槽 (MTE3) -> 装载+mmad (MTE1/M)
            LocalTensor<half> vh = ub[UBF].ReinterpretCast<half>(); // [256][128] (sf32 已死)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3); // pf 就绪 (本批一次)
            if ((abl & 64) && core == 0 && b == 0) { // 诊断 dump (流水外)
                AscendC::DataCopy(go[8 * 2048], pf[(uint32_t)(((abl >> 8) & ~63)) * 16].ReinterpretCast<float>(), 512);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::SetVectorMask<half>(FULL, FULL);
            for (int s = 0; s < 4; s++) {
                int p = s & 1;
                LocalTensor<int8_t> vi = ub[UA + (uint32_t)p * 32768].ReinterpretCast<int8_t>();
                LocalTensor<half> vsl = ub[USC + 6272 + (uint32_t)p * 512].ReinterpretCast<half>();
                if (s >= 2 || pend2m[p]) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2m[p]); pend2m[p] = false; } // 批内 s>=2 等本批 Cast 释放槽 (硬件流水), s<2 等跨批挂起
                AscendC::DataCopy(vi, gvq[(kb + (int64_t)s * VK) * 128], VK * 128);
                AscendC::DataCopy(vsl, gvsc[kb + (int64_t)s * VK], VK);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2va[p]);
            }
            for (int s = 0; s < 4; s++) {
                int p = s & 1;
                LocalTensor<int8_t> vi = ub[UA + (uint32_t)p * 32768].ReinterpretCast<int8_t>();
                LocalTensor<half> vsl = ub[USC + 6272 + (uint32_t)p * 512].ReinterpretCast<half>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(e2va[p]);
                if (!(abl & 4096)) {
                    AscendC::Cast<half, int8_t, false>(vh, vi, RoundMode::CAST_NONE, FULL, 255, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::Cast<half, int8_t, false>(vh[255 * 128], vi[255 * 128], RoundMode::CAST_NONE, FULL, 1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                }
                AscendC::Brcb(brh, vsl, 32, AscendC::BrcbRepeatParams(1, 8));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev2m[p]); // vi+vsl 都消费完才放行槽位 (早放行曾让 s0/s1 的 vsc 被预取覆盖)
                pend2m[p] = true;
                AscendC::PipeBarrier<PIPE_V>();
                for (int wb = 0; wb < (abl & 2048 ? 0 : 8); wb++) { // 缩放+重排合一, vh2 四槽轮转 (稳态零等待); bit2048 = 整段消融
                    int q = wb & 3;
                    LocalTensor<half> v2 = ub[UBR + (uint32_t)q * 8192].ReinterpretCast<half>(); // 借 brf 区 (softmax 已死)
                    if (pend23[q]) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev23[q]); pend23[q] = false; }
                    AscendC::Mul<half, false>(v2, vh[wb * 16], brh, FULL, 32, AscendC::BinaryRepeatParams(1, 8, 1, 8, 64, 8));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3b);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3b);
                    if (wb == 0 && pend13[p]) { AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]); pend13[p] = false; } // L1V 槽 p 被装载完
                    if (!(abl & 1024)) AscendC::DataCopy(l1[(uint32_t)(L1V + p * 65536 + wb * 8192)].ReinterpretCast<half>(), v2, 4096); // bit1024 = 消融 L1 拷贝
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev23[q]);
                    pend23[q] = true;
                }
                AscendC::DataCopy(l1[(uint32_t)(L1P + p * 8192)].ReinterpretCast<half>(), pf[(uint32_t)s * VK * 16], VK * 16);
                if (abl & 256) continue; // 消融: 只留反量化+staging (注意: e31p/e13/em1 不配平, 只测速)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(e31p[p]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(e31p[p]);
                if (!fst) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1);
                fst = false;
                AscendC::LoadData(l0ah, l1[(uint32_t)(L1V + p * 65536)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 64, 1, 0, 0, true, 0));
                AscendC::LoadData(l0ah[64 * 256], l1[(uint32_t)(L1V + p * 65536 + 32768)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 64, 1, 0, 0, true, 0));
                AscendC::LoadData(l0bh[16384], l1[(uint32_t)(L1P + p * 8192)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 16, 1, 0, 0, true, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]);
                pend13[p] = true;
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::Mmad(l0cf[16384], l0ah, l0bh[16384], AscendC::MmadParams(128, 16, VK, 0, false, b == 0 && s == 0));
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(em1);
            }
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (!fst) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); // 收尾配平
    for (int i = 0; i < 2; i++) {
        if (pend2m[i]) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2m[i]);
        if (pend13[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[i]);
    }
    for (int i = 0; i < 4; i++)
        if (pend23[i]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev23[i]);
    if (!(abl & 4)) { // o^T -> GM
        AscendC::SetFlag<AscendC::HardEvent::M_V>(emv);
        AscendC::WaitFlag<AscendC::HardEvent::M_V>(emv);
        AscendC::DataCopy(oacc, l0cf[16384], AscendC::DataCopyParams(1, 8, 0, 0), ep);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(go[(int64_t)core * 128 * 16], oacc, 128 * 16);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}


// ---- Q8_0 权重 gemv 探针 (W8A16, m=1 decode 形态) ----
// w GM 已按 A-fractal 序打包: [行块 n/16][kf 384][16r][16k] i8; sc GM 按 fractal 复制并转置: [行块][384 kf][16 r] f16 (g32 对应的 scale 每对 kf 重复一次, 9.0bpw; 8.5bpw 口径另行折算)
// x B 面板 GM 预打包 [384 kf][16n][16k] f16 (仅 n=0 行有效); y GM [行块][16m][16n] f32 (host 取 n=0 列)
extern "C" __global__ __aicore__ void k_w8gv(GM_ADDR w, GM_ADDR sc, GM_ADDR xb, GM_ADDR y, int32_t nper, int32_t abl) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 200 * 1024);
    pipe.InitBuffer(l1_buf, 288 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 4 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<half> l0a = l0a_buf.Get<half>();
    LocalTensor<half> l0b = l0b_buf.Get<half>();
    LocalTensor<float> l0c = l0c_buf.Get<float>();
    int core = (int)AscendC::GetBlockIdx();
    GlobalTensor<int8_t> gw;
    GlobalTensor<half> gsc, gxb;
    GlobalTensor<float> gy;
    gw.SetGlobalBuffer((__gm__ int8_t*)w);
    gsc.SetGlobalBuffer((__gm__ half*)sc);
    gxb.SetGlobalBuffer((__gm__ half*)xb);
    gy.SetGlobalBuffer((__gm__ float*)y);
    // UB: wi8 双缓 2x24K @0; wfB 双缓 2x48K @49152; sc @147456; y @151552
    constexpr uint32_t UW = 0, UF = 49152, US = 147456, UY = 151552;
    AscendC::TEventID e2v = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::TEventID e2vb = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::TEventID ev2 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
    AscendC::TEventID ev2b = GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>();
    AscendC::TEventID ev3[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>()};
    AscendC::TEventID e3v2[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>()};
    AscendC::TEventID e31[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE1>()};
    AscendC::TEventID e13[2] = {GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>(), GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_MTE3>()};
    AscendC::TEventID e1m = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE1_M>();
    AscendC::TEventID em1 = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_MTE1>();
    AscendC::TEventID emv = GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_V>();
    AscendC::DataCopy(l1.ReinterpretCast<half>(), gxb, 384 * 256); // x 面板常驻 L1 196608B; w f16 槽 2x48K @196608/245760
    constexpr uint64_t FULLM = 0xffffffffffffffffULL;
    AscendC::SetVectorMask<half>(FULLM, FULLM);
    bool p2vA = false, p2vB = false, pem = false, p3v[2] = {false, false}, p13[2] = {false, false};
    int64_t base = (int64_t)core * nper;
    for (int rb = 0; rb < nper / 16; rb++) {
        int64_t roff = (base / 16 + rb) * (16LL * 6144);
        int64_t soff = (base / 16 + rb) * 16;
        { // 预取 chunk0 + sc 到槽 0
            if (p2vA) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2); p2vA = false; }
            if (!(abl & 4)) AscendC::DataCopy(ub[UW].ReinterpretCast<int8_t>(), gw[roff], 24576);
            AscendC::DataCopy(ub[US].ReinterpretCast<half>(), gsc[soff], 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(e2v);
        }
        for (int ck = 0; ck < 4; ck++) {
            int p = ck & 1;
            LocalTensor<int8_t> wi = ub[UW + (uint32_t)p * 24576].ReinterpretCast<int8_t>();
            LocalTensor<half> wfB = ub[UF + (uint32_t)p * 49152].ReinterpretCast<half>(); // Cast 输出双缓 (scale 在 y 端乘)
            if (ck + 1 < 4) { // 预取下一 chunk 到对侧槽 (与本 chunk 计算重叠)
                if (p == 0) { if (p2vB) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2b); p2vB = false; } }
                else if (p2vA) { AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev2); p2vA = false; }
                if (!(abl & 4)) AscendC::DataCopy(ub[UW + (uint32_t)(p ^ 1) * 24576].ReinterpretCast<int8_t>(), gw[roff + (int64_t)(ck + 1) * 24576], 24576);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p ? e2v : e2vb);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p ? e2vb : e2v);
            if (p3v[p]) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(e3v2[p]); p3v[p] = false; } // wfB 被 L1 拷贝读完
            if (!(abl & 2)) AscendC::Cast<half, int8_t, false>(wfB, wi, RoundMode::CAST_NONE, FULLM, 192, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p ? ev2b : ev2);
            if (p) p2vB = true; else p2vA = true;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev3[p]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev3[p]);
            if (p13[p]) { AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE3>(e13[p]); p13[p] = false; } // L1 槽 p 被装载完
            if (!(abl & 8)) AscendC::DataCopy(l1[(uint32_t)(196608 + p * 49152)].ReinterpretCast<half>(), wfB, 24576);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(e3v2[p]);
            p3v[p] = true;
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE1>(e31[p]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE1>(e31[p]);
            for (int mm = 0; mm < (abl & 1 ? 0 : 3); mm++) {
                if (pem) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(em1); pem = false; }
                AscendC::LoadData(l0a, l1[(uint32_t)(ck * 49152 + mm * 16384)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 32, 1, 0, 0, false, 0)); // A = x 面板 (行0=x)
                AscendC::LoadData(l0b, l1[(uint32_t)(196608 + p * 49152 + mm * 16384)].ReinterpretCast<half>(), AscendC::LoadData2DParams(0, 32, 1, 0, 0, false, 0)); // B = w (打包已是 [n][k] 内部序)
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(e1m);
                AscendC::Mmad(l0c, l0a, l0b, AscendC::MmadParams(2, 16, 512, 0, false, ck == 0 && mm == 0)); // y^T [2][16行], 行0 有效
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
        AscendC::Mul<float, false>(ub[UY].ReinterpretCast<float>(), ub[UY].ReinterpretCast<float>(), ub[UY + 1024].ReinterpretCast<float>(), FULLM, 1, AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2)); // y[16] x sc[16]
        AscendC::SetVectorMask<half>(FULLM, FULLM);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gy[base + (int64_t)rb * 16], ub[UY].ReinterpretCast<float>(), 16); // 紧凑 y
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
}
