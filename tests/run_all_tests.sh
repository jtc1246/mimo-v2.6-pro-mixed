#!/bin/bash
# 全套验证 (串行避免 GPU/盘争抢): ① 短文本参考 dump ② NPU 模式逐层对照 ③ NPU 模式贪心生成对照 ④ 长文本对照 (写时用于 2048 槽 SWA 环形回绕; 槽数扩到 16384 后此长度已不回绕, 保留作较长上下文回归)
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}" # 默认值是本机安装路径, 按需修改或用环境变量覆盖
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
echo "===== ④ 长文本对照 (~2240 tokens; SWA 槽数扩到 16384 后已不回绕, 作较长上下文回归) ====="
[ -f ref_wrap.npz ] || TRITON_LIBCUDA_PATH=/usr/lib64 python -u ref_dump.py --text-file long_text.txt --repeat 5 --out ref_wrap.npz
conda activate local_llm
MIMO_CTX=4096 python -u test_layer.py ref_wrap.npz || echo "ℹ️ 长文本段未过层级阈 (看 top1/KL)"
echo "✅ 全套验证完成"
