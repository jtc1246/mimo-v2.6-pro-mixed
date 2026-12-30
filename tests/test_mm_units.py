#!/usr/bin/env python3
# 多模态的离线单元测试 (不需要塔/引擎, 但 import mimo 需要 CANN 环境):
# ① 自实现 mel / 重采样的行为验证 (环境没有 torchaudio, 用信号学性质验证: 正弦频点/幅度/长度)
# ② smart_resize + 图片 token 数与官方 API 文档的估算代码逐例一致
# ③ server 层: 媒体只能在 user 消息 / http 链接拒绝 / fps 等字段拒绝 / 关闭开关拒绝 / 占位位置收集正确 (用桩替代真塔)
import math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo_mm
import mimo_tok
import server

REPO = os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd")
mimo_tok.load(f"{REPO}/tokenizer.json")
mimo_mm.G_hann = torch.hann_window(960)
mimo_mm.G_melfb = mimo_mm.mel_fbank(481, 128, 24000)
fails = 0


def chk(name, ok):
    global fails
    fails += not ok
    print(f"{'✅' if ok else '❌'} {name}", flush=True)


# ① mel: 纯正弦的能量应集中在对应 mel 滤波器 (HTK 刻度)
fb = mimo_mm.G_melfb
chk("mel 滤波器组形状/非负", fb.shape == (481, 128) and float(fb.min()) >= 0)
hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
ok = True
for f0 in (200.0, 1000.0, 4000.0, 9000.0):
    t = torch.arange(24000 * 2, dtype=torch.float32) / 24000
    wave = torch.sin(2 * math.pi * f0 * t)
    mel = mimo_mm.melspec(wave) # (帧数, 128)
    peak = int(mel.mean(0).argmax())
    expect = (hz2mel(f0) - hz2mel(0.0)) / (hz2mel(12000.0) - hz2mel(0.0)) * 129 - 1 # 滤波器 i 的中心 = mel 格点 i+1 (共 130 个格点)
    ok &= abs(peak - expect) <= 1.5
chk("mel 正弦频点落在期望滤波器 (HTK)", ok)
chk("mel 帧数 = T/240+1 (center=True)", mimo_mm.melspec(torch.zeros(24000)).shape == (24000 // 240 + 1, 128))

# ① 重采样: 长度 / 频率保持 / 幅度
ok = True
for orig, f0 in ((48000, 440.0), (44100, 523.0), (16000, 300.0)):
    n = orig * 2
    t = torch.arange(n, dtype=torch.float32) / orig
    w = torch.sin(2 * math.pi * f0 * t)
    r = mimo_mm.resample(w, orig, 24000)
    ok &= r.shape[0] == math.ceil(24000 * n / orig)
    t2 = torch.arange(r.shape[0], dtype=torch.float32) / 24000
    ref = torch.sin(2 * math.pi * f0 * t2)
    mid = slice(1000, r.shape[0] - 1000) # 掐头去尾避开边界
    corr = float((r[mid] * ref[mid]).sum() / (r[mid].norm() * ref[mid].norm()))
    ok &= corr > 0.9999 and abs(float(r[mid].abs().max()) - 1.0) < 0.02
chk("重采样 48k/44.1k/16k -> 24k: 长度/频率/幅度", ok)
chk("同采样率原样返回", mimo_mm.resample(torch.ones(100), 24000, 24000).shape[0] == 100)


# ② 图片 token 数 vs 官方估算代码 (图片文档的 min 分支笔误 "h/beta" 已按视频文档/真实 processor 改成 "h*beta" — 除以 >1 的 beta 会把过小的图越缩越小, 明显是文档 bug)
def calc_image_tokens_official(height, width):
    factor = 32
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > 8388608:
        beta = math.sqrt((height * width) / 8388608)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < 8192:
        beta = math.sqrt(8192 / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return (h_bar // 16) * (w_bar // 16) // 4


ok = True
for h, w in [(1080, 1920), (512, 512), (4320, 7680), (33, 100), (100, 33), (640, 480), (3000, 4000), (64, 64), (719, 1281)]:
    hb, wb = mimo_mm.smart_resize(h, w, mimo_mm.IMG_MIN_PX, mimo_mm.IMG_MAX_PX)
    mine = (hb // 16) * (wb // 16) // 4
    off = calc_image_tokens_official(h, w)
    if mine != off:
        print(f"   {h}x{w}: 自己 {mine} vs 官方 {off}")
        ok = False
chk("图片 token 数与官方估算代码逐例一致", ok)
try:
    mimo_mm.smart_resize(32, 30000, 8192, 8388608)
    chk("宽高比 >200 拒绝", False)
except mimo_mm.MediaError:
    chk("宽高比 >200 拒绝", True)


# ③ server 层 (塔用桩替代): 位置收集 / 角色限制 / 各种 400
class StubMM: # 两个媒体块: 图片 (3 占位) 与音频 (2 占位)
    MediaError = mimo_mm.MediaError

    def convert(self, kind, data):
        if kind == "image":
            return [151652, 151655, 151655, 151655, 151653], np.ones((3, 6144), dtype=np.float32), "k1"
        if kind == "audio":
            return [151673, 151669, 151669, 151674], np.full((2, 6144), 2.0, dtype=np.float32), "k2"
        raise self.MediaError("桩不支持 video")


import base64
b64 = "data:image/png;base64," + base64.b64encode(b"xx").decode()
wav64 = base64.b64encode(b"yy").decode()
server.G_mm = StubMM()
msgs = [{"role": "user", "content": [{"type": "text", "text": "看"}, {"type": "image_url", "image_url": {"url": b64}},
                                     {"type": "text", "text": "和"}, {"type": "input_audio", "input_audio": {"data": wav64}}]}]
mm_out = {}
ids = server.build_tokens(server.convert_messages(msgs), True, mm_out=mm_out)
S = mimo_tok.CTL["<|im_start|>"]
want = [S] + mimo_tok.encode("user\n看") + [151652, 151655, 151655, 151655, 151653] + mimo_tok.encode("和") + [151673, 151669, 151669, 151674] + [mimo_tok.CTL["<|im_end|>"], S] + mimo_tok.encode("assistant\n")
chk("媒体块原位内嵌 (文字-图-文字-音频)", ids == want)
i0 = ids.index(151655)
j0 = ids.index(151669)
chk("占位位置收集正确 (升序)", mm_out["pos"] == [i0, i0 + 1, i0 + 2, j0, j0 + 1])
embd = np.concatenate(mm_out["embd"])
chk("embedding 顺序与占位对应", embd.shape == (5, 6144) and embd[0, 0] == 1.0 and embd[3, 0] == 2.0)
p = server.build_prompt({"messages": msgs})
chk("build_prompt 汇总 mm_pos/mm_embd", p["mm_pos"].tolist() == mm_out["pos"] and p["mm_embd"].shape == (5, 6144) and p["n_media"] == 2)
p = server.build_prompt({"messages": [{"role": "user", "content": "纯文本"}]})
chk("纯文本请求 mm 为空", p["mm_pos"] is None and p["n_media"] == 0)


def expect_400(tag, msgs2):
    try:
        server.build_tokens(server.convert_messages(msgs2), True, mm_out={})
        chk(tag, False)
    except server.BadRequest as e:
        print(f"   ({e})")
        chk(tag, True)


expect_400("system 带媒体 400", [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": b64}}]}, {"role": "user", "content": "x"}])
expect_400("assistant 带媒体 400", [{"role": "user", "content": "x"}, {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": b64}}], "reasoning_content": "r"}, {"role": "user", "content": "y"}])
expect_400("http 链接 400", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://a.com/x.png"}}]}])
expect_400("非法 base64 400", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}]}])
expect_400("带 fps 字段 400", [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": b64}, "fps": 2}]}])
expect_400("带 media_resolution 字段 400", [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": b64}, "media_resolution": "max"}]}])
expect_400("不支持的类型 400", [{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": b64}}]}])
server.G_mm = None
expect_400("关闭多模态后带媒体 400", msgs)

print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
