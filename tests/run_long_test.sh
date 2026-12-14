#!/bin/bash
# 长文本 (~400 token) 逐层对照全流程: 覆盖 SWA 窗口裁剪 (pos>128)、sink 深度、注意力多段合并
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}"
set +u
source "$CANN_HOME/set_env.sh" # libmimo 链接 ascendcl, 即使 MIMO_NPU=0 加载 so 也需要
conda activate quant
[ -f ref_long.npz ] || TRITON_LIBCUDA_PATH=/usr/lib64 python -u ref_dump.py --text-file long_text.txt --out ref_long.npz # 与引擎无关, 已有即复用
conda activate local_llm
MIMO_NPU=0 MIMO_CTX=4096 python -u test_layer.py ref_long.npz || echo "ℹ️ 非同路由长文本未过严判 (预期内, 看 top1/KL)"
conda activate quant
TRITON_LIBCUDA_PATH=/usr/lib64 python -u ref_dump.py --text-file long_text.txt --force-route engine_routes.npz --out ref_long_forced.npz
conda activate local_llm
MIMO_NPU=0 MIMO_CTX=4096 python -u test_layer.py ref_long_forced.npz --forced
echo "✅ 长文本对照全流程完成"
