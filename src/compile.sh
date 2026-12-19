#!/bin/bash
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
conda activate local_llm
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}" # 默认值是本机安装路径, 按需修改或用环境变量覆盖
if [ -z "${WAMR_DIR:-}" ]; then
    echo "⚠️ 未设置 WAMR_DIR, 编译出的 so 不支持自定义采样 (其余功能不受影响)" >&2
elif [ ! -f "$WAMR_DIR/build-scripts/runtime_lib.cmake" ]; then
    echo "❌ WAMR_DIR=$WAMR_DIR 不是 wasm-micro-runtime 源码目录" >&2
    exit 1
fi
set +u
source "$CANN_HOME/set_env.sh"
set -u
rm -rf cmake_build
cmake -S . -B cmake_build
cmake --build cmake_build -j
echo "✅ 编译完成: $(readlink -f cmake_build/libmimo.so)"
