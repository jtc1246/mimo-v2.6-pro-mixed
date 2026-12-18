#!/bin/bash
# 下载静态 ffmpeg/ffprobe (多模态的音视频解码用, 无任何系统依赖); 下载后 mimo_mm.py 会自动找到 tools/ffmpeg
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
curl -L -o ffmpeg-release-amd64-static.tar.xz "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"
tar -xf ffmpeg-release-amd64-static.tar.xz
for d in ffmpeg-*-static; do :; done # 取字典序最后一个 (版本最新)
ln -sf "$d/ffmpeg" ffmpeg
ln -sf "$d/ffprobe" ffprobe
./ffmpeg -version | sed -n 1p
echo "✅ ffmpeg 就绪: $(readlink -f ffmpeg)"
