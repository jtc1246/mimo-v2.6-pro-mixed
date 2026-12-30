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
# ⚠️ --cache-dir / --sampler-rootfs 都是仓库外的本机路径, 其它环境需修改; 权重/tokenizer 路径用 MIMO_MODELS / MIMO_DIR 环境变量或 --model-dir / --tokenizer 覆盖
# sampler_rootfs.tar 从 https://github.com/jtc1246/mimo-v2.6-pro-mixed/releases/download/wasm/sampler_rootfs.tar.7z 下载后 7z x 解压, 不用自定义采样可去掉该参数
exec python -u server.py --port 8002 --cache-dir /root/local_llm/kv_caches/mimo_v26 --sampler-rootfs /root/local_llm/sampler_rootfs.tar
