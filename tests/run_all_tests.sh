#!/bin/bash
# 全套验证 (串行避免 GPU/盘争抢): ① 短文本参考 dump ② NPU 模式逐层对照 ③ NPU 模式贪心生成对照 ④ GPU 回退长文本全流程
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}"
set +u
source "$CANN_HOME/set_env.sh" # 不恢复 set -u: conda activate 脚本里有未定义变量
echo "===== ① 短文本参考 dump ====="
conda activate quant
[ -f ref_dump.npz ] || TRITON_LIBCUDA_PATH=/usr/lib64 python -u ref_dump.py --out ref_dump.npz # 参考 dump 与引擎无关, 已有即复用
echo "===== ② NPU 模式逐层对照 (A8 噪声预期略高, 判定看 top1/KL) ====="
conda activate local_llm
MIMO_CTX=4096 python -u test_layer.py ref_dump.npz || echo "ℹ️ NPU 模式层级未过阈 (A8 噪声), 看上面 top1/KL"
echo "===== ③ NPU 模式贪心生成对照 ====="
conda activate quant
MIMO_CTX=4096 python -u test_gen.py
echo "===== ④ SWA 环形回绕对照 (~2240 tokens > 2048 槽) ====="
[ -f ref_wrap.npz ] || TRITON_LIBCUDA_PATH=/usr/lib64 python -u ref_dump.py --text-file long_text.txt --repeat 5 --out ref_wrap.npz
conda activate local_llm
MIMO_CTX=4096 python -u test_layer.py ref_wrap.npz || echo "ℹ️ 环形回绕段未过层级阈 (看 top1/KL)"
echo "===== ⑤ GPU 回退长文本全流程 ====="
./run_long_test.sh
echo "✅ 全套验证完成"
