#!/bin/bash
# 本人本地使用的启动脚本, server.py 参数和路径都写死为本机配置, 其它环境按需修改 (或直接 python -u server.py 加自己的参数)
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
conda activate local_llm
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}" # 默认值是本机安装路径, 按需修改或用环境变量覆盖
set +u
source "$CANN_HOME/set_env.sh"
set -u
# ⚠️ --cache-dir 是仓库外的本机路径, 其它环境需修改; 权重/tokenizer 路径用 MIMO_MODELS / MIMO_DIR 环境变量或 --model-dir / --tokenizer 覆盖
exec python -u server.py --port 8002 --cache-dir ../mimo_cache
