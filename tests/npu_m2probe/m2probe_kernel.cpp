// m=2 b8 mmad 的 A 操作数布局探针: 验证 u8 A 的 zZ fractal 是否为 [16m][32k] (每 m 行 32B, 行主序)
// A GM 布局候选: 每 32-k 块一个 512B fractal, 行 0 = xu 该块 32B (偏移 0), 行 1 = 第二行 32B (偏移 32)
// 单核: A(2048B, k=128) / B(32KB 包字节, k=128 x n=256, 与生产 And 平面同序) -> mmad(m, 256, k) -> C 两行写 GM
#include "kernel_operator.h"

using AscendC::LocalTensor;
using AscendC::GlobalTensor;

extern "C" __global__ __aicore__ void k_m2probe(GM_ADDR a, GM_ADDR bpk, GM_ADDR c, int32_t m, int32_t k)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf;
    pipe.InitBuffer(ub_buf, 64 * 1024);
    pipe.InitBuffer(l1_buf, 128 * 1024);
    pipe.InitBuffer(l0a_buf, 64 * 1024);
    pipe.InitBuffer(l0b_buf, 64 * 1024);
    pipe.InitBuffer(l0c_buf, 256 * 1024);
    LocalTensor<uint8_t> ub = ub_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l1 = l1_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0a = l0a_buf.Get<uint8_t>();
    LocalTensor<uint8_t> l0b = l0b_buf.Get<uint8_t>();
    LocalTensor<int32_t> l0c = l0c_buf.Get<int32_t>();
    if (AscendC::GetBlockIdx() != 0) return;
    int nfr = (k / 32) * 16; // B fractal 数 (n=256)
    GlobalTensor<uint8_t> ga, gb;
    GlobalTensor<int32_t> gc;
    ga.SetGlobalBuffer((__gm__ uint8_t*)a, (uint64_t)(k / 32) * 512);
    gb.SetGlobalBuffer((__gm__ uint8_t*)bpk, (uint64_t)nfr * 512);
    gc.SetGlobalBuffer((__gm__ int32_t*)c, 2 * 16 * 256);
    AscendC::DataCopy(l1, gb, nfr * 512);
    AscendC::DataCopy(l1[65536], ga, (k / 32) * 512);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::LoadData(l0b, l1, AscendC::LoadData2DParams(0, (uint16_t)nfr, 1, 0, 0, true, 0));
    AscendC::LoadData(l0a, l1[65536], AscendC::LoadData2DParams(0, (uint16_t)(k / 32), 1, 0, 0, false, 0));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::MmadParams mm((uint16_t)m, 256, (uint16_t)k, 0, false, true);
    AscendC::Mmad(l0c, l0a, l0b, mm);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyEnhancedParams ep;
    ep.blockMode = AscendC::BlockMode::BLOCK_MODE_MATRIX;
    AscendC::DataCopy(ub.ReinterpretCast<int32_t>(), l0c, AscendC::DataCopyParams(1, 16, 0, 0), ep);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gc, ub.ReinterpretCast<int32_t>(), 16 * 16 * 16); // 16 fractal x [16m][16n] i32
    AscendC::PipeBarrier<PIPE_ALL>();
}
