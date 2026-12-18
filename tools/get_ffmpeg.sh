#!/bin/bash
# 下载静态 ffmpeg/ffprobe (多模态的音视频解码用, 无任何系统依赖, 解压即用); 下载后 mimo_mm.py 会自动找到 tools/ffmpeg
# 包来自本仓库的 github release (johnvansickle 的静态构建重新打包, 只留 ffmpeg/ffprobe 和许可文件)
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
curl -L -o mimo_ffmpeg_amd64.tar.xz "https://github.com/jtc1246/mimo-v2.6-pro-mixed/releases/download/ffmpeg/mimo_ffmpeg_amd64.tar.xz"
tar -xf mimo_ffmpeg_amd64.tar.xz
./ffmpeg -version | sed -n 1p
echo "✅ ffmpeg 就绪: $(readlink -f ffmpeg)"
