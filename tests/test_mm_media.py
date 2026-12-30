#!/usr/bin/env python3
# 媒体转换端到端测试 (加载三个塔, 不需要推理引擎; conda local_llm + CANN 环境):
# 合成媒体 (PIL 图片 + ffmpeg lavfi 音视频) -> convert, 验证 token 布局/数量 (vs 官方 API 估算代码)、embedding 数、缓存往返与 mtime
import math, os, shutil, subprocess, sys, time
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo_mm
import mimo_tok

REPO = os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd")
HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "mm_media")
CACHE = "/root/local_llm/test_kv_caches/mimo_mm_cache_tmp"
os.makedirs(MEDIA, exist_ok=True)
shutil.rmtree(CACHE, ignore_errors=True)
os.makedirs(CACHE)
mimo_tok.load(f"{REPO}/tokenizer.json")
mimo_mm.load(REPO, f"{REPO}/audio_tokenizer", 0, CACHE, os.path.join(CACHE, "tmp"))
FF = mimo_mm.G_ffmpeg[0]
fails = 0
VS, VE, VSTART, VEND, AS, AE = mimo_mm.VS, mimo_mm.VE, mimo_mm.VSTART, mimo_mm.VEND, mimo_mm.AS, mimo_mm.AE
IMG_PAD, VID_PAD, AUD_PAD = mimo_mm.IMG_PAD, mimo_mm.VID_PAD, mimo_mm.AUD_PAD


def chk(name, ok):
    global fails
    fails += not ok
    print(f"{'✅' if ok else '❌'} {name}", flush=True)


def ff(args):
    subprocess.run([FF, "-v", "error", "-y"] + args, check=True)


# ---- 合成测试媒体 ----
img_path = os.path.join(MEDIA, "img_640x400.png")
im = Image.new("RGB", (640, 400), (200, 30, 30))
im.save(img_path)
wav_path = os.path.join(MEDIA, "sine_10p6s.wav")
ff(["-f", "lavfi", "-i", "sine=frequency=523:duration=10.6:sample_rate=48000", wav_path])
vid_path = os.path.join(MEDIA, "testsrc_7s_640x360_av.mp4") # 带声音的视频
ff(["-f", "lavfi", "-i", "testsrc=duration=7:size=640x360:rate=30", "-f", "lavfi", "-i", "sine=frequency=440:duration=7",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", vid_path])
vid_mute_path = os.path.join(MEDIA, "testsrc_5s_mute.mp4") # 无音轨
ff(["-f", "lavfi", "-i", "testsrc=duration=5:size=320x240:rate=25", "-c:v", "libx264", "-pix_fmt", "yuv420p", vid_mute_path])

# ---- 图片 ----
ids, embd, key = mimo_mm.convert("image", open(img_path, "rb").read())
hb, wb = mimo_mm.smart_resize(400, 640, mimo_mm.IMG_MIN_PX, mimo_mm.IMG_MAX_PX) # 400 round 到 384 (python round 是银行家舍入, 与官方一致)
n = (hb // 16) * (wb // 16) // 4
chk(f"图片 token 结构与数量 ({n})", ids == [VS] + [IMG_PAD] * n + [VE] and embd.shape == (n, 6144))
chk("图片 embedding 数值有限", bool(np.isfinite(embd).all()) and 1e-4 < float(np.abs(embd).mean()) < 1e3)

# ---- 音频: token 数按官方公式 (mel 帧链路), ~= 时长*6.25 ----
ids, embd, _ = mimo_mm.convert("audio", open(wav_path, "rb").read())
spec_len = int(10.6 * 24000) // 240 + 1
t = (spec_len - 1) // 2 + 1
t = t // 2 + int(t % 2 != 0)
want = math.ceil(t / 4)
chk(f"音频 token 结构与数量 ({want} ≈ 10.6s*6.25)", ids == [AS] + [AUD_PAD] * want + [AE] and embd.shape == (want, 6144))


def parse_video(ids): # -> (组列表 [(时间戳文本, 视觉 pad 数, 音频 pad 数)], 是否有音频段)
    assert ids[0] == VSTART and ids[-1] == VEND
    i, groups = 1, []
    while i < len(ids) - 1:
        j = ids.index(VS, i)
        ts = mimo_tok.decode(ids[i:j])
        k = ids.index(VE, j)
        nv = k - j - 1
        assert all(t == VID_PAD for t in ids[j + 1:k])
        i = k + 1
        na = 0
        if ids[i] == AS:
            k2 = ids.index(AE, i)
            na = k2 - i - 1
            assert all(t == AUD_PAD for t in ids[i + 1:k2])
            i = k2 + 1
        groups.append((ts, nv, na))
    return groups


# ---- 带声音的视频: 交错布局 + 数量对官方估算 ----
ids, embd, _ = mimo_mm.convert("video", open(vid_path, "rb").read())
groups = parse_video(ids)
n_frames = math.ceil(7 * 2) # fps=2
grids = n_frames // 2
# 单帧像素预算: min(总预算摊帧, default 档 300 token) -> 640x360 (0.23M) 不用缩, 32 对齐后 640x352
hb, wb = mimo_mm.smart_resize(360, 640, mimo_mm.IMG_MIN_PX, min(mimo_mm.TOTAL_MAX_TOKENS * 1024 * 2 // n_frames, mimo_mm.FRAME_DEFAULT_MAX_PX))
nv_want = (hb // 16) * (wb // 16) // 4
chk(f"视频组数 ({grids}) 与每组视觉 token ({nv_want} ≤ 300)", len(groups) == grids and all(g[1] == nv_want for g in groups) and nv_want <= 300)
chk("时间戳为 00:00..00:06 且每组都有音频段", [g[0] for g in groups] == [f"00:0{i}" for i in range(7)] and all(g[2] > 0 for g in groups))
ts_tok = mimo_tok.encode("00:03") # 实际 5 个 (数字逐位分词); 官方 API 估算代码里的 "3 个" 只是粗估 (文档自称仅供参考)
chk(f"时间戳整段按文本分词 ({len(ts_tok)} 个/组)", 2 <= len(ts_tok) <= 6)
total_a = sum(g[2] for g in groups)
spec_len = int(7 * 24000) // 240 + 1
t = (spec_len - 1) // 2 + 1
t = t // 2 + int(t % 2 != 0)
atok = math.ceil(t / 4)
chk(f"音频 pad 总数 ({total_a}) 与整条音轨 token ({atok}) 相差 <= 1", abs(total_a - atok) <= 1)
chk("embedding 数 = 占位数", embd.shape[0] == grids * nv_want + total_a)

# ---- 无音轨视频: 纯视频布局 ----
ids2, embd2, _ = mimo_mm.convert("video", open(vid_mute_path, "rb").read())
groups2 = parse_video(ids2)
chk("无音轨: 组数 5, 没有音频段", len(groups2) == 5 and all(g[2] == 0 for g in groups2))
chk("无音轨: embedding 数 = 视觉占位数", embd2.shape[0] == sum(g[1] for g in groups2))

# ---- 缓存: 第二次转换命中 (结果一致), mtime 被更新 ----
key_path = os.path.join(CACHE, "media", key)
chk("缓存文件存在", os.path.isfile(key_path))
os.utime(key_path, (time.time() - 3600, time.time() - 3600)) # 人为改旧
old_m = os.path.getmtime(key_path)
t0 = time.time()
ids3, embd3, key3 = mimo_mm.convert("image", open(img_path, "rb").read())
chk(f"缓存命中: 结果一致且远快于首算 ({time.time() - t0:.3f}s)", key3 == key and ids3 == [VS] + [IMG_PAD] * n + [VE] and time.time() - t0 < 1)
with mimo_mm.G_lock: # 直接重算一次对照 (绕过缓存)
    ids4, embd4, _ = mimo_mm.conv_image(open(img_path, "rb").read())
chk("缓存命中 embedding 与重算逐位一致", np.array_equal(embd4.float().numpy(), embd3) and ids4 == ids3)
chk("读取后 mtime 更新 (最后使用时间)", os.path.getmtime(key_path) > old_m + 3000)
import json as _json
raw = open(key_path, "rb").read()
hl = int.from_bytes(raw[:8], "little")
meta = _json.loads(raw[8:8 + hl])
print(f"   缓存元数据: {meta}")
chk("元数据字段齐全", all(k in meta for k in ("v", "type", "orig_bytes", "width", "height", "n_tokens", "n_embd", "created")))

print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
