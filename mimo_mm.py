#!/usr/bin/env python3
# 多模态 (图片/视频/音频) 输入编码: 官方 modeling 的三个塔 (bf16, CUDA) + 自实现预处理
# 预处理口径与官方 serving processor (vLLM MiMoVLProcessor, SGLang 移植版) 一致: torch bilinear 缩放 + ImageNet 标准化,
# 自实现 mel (torchaudio MelSpectrogram 等价) 与重采样 (torchaudio sinc_interp_hann 等价); 解码用项目内静态 ffmpeg
# 上限按官方 API 文档 (与 HF 仓库 config 不一致处以 API 为准): fps=2 固定, 视频 ≤2048 帧 / 总 131072 token / 默认档单帧 ≤300 token
# 视频有音轨时一定带声音 (时间戳交错布局, interleave=0 即每个时序 grid 一组), 无音轨按纯视频
# 转换结果缓存到文件: <cache>/media/<原始字节 sha256>, 内容 = json 元数据 + token 序列 + bf16 embedding; 读取时改 mtime (最后使用时间)
import io
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
import hashlib
import numpy as np
import torch
from PIL import Image
import mimo_tok

PATCH, MERGE, T_PATCH = 16, 2, 2
FACTOR = PATCH * MERGE # 32
IMG_MIN_PX, IMG_MAX_PX = 8192, 8388608
VIDEO_FPS = 2.0 # 官方 API 默认且不可配置
MAX_FRAMES = 2048 # 官方 API (HF config 是 3600, 按 API)
TOTAL_MAX_TOKENS = 131072 # 单个视频的视觉 token 预算
FRAME_DEFAULT_MAX_PX = 300 * 1024 # media_resolution=default 档单帧上限 (300 token)
AUD_SR, AUD_NFFT, AUD_HOP, AUD_WIN, AUD_NMELS = 24000, 960, 240, 960, 128
AUD_SEG, AUD_CH, AUD_GROUP = 6000, 20, 4 # mel 分段 / RVQ 通道 / 每 LLM 位置的码数
AUD_TOK_PER_SEC = 25.0 / AUD_GROUP # 6.25
VS, VE = 151652, 151653 # <|vision_start|> <|vision_end|>
IMG_PAD, VID_PAD, AUD_PAD = 151655, 151656, 151669
VSTART, VEND = 151670, 151671 # <|mimo_video_start|> <|mimo_video_end|>
AS, AE = 151673, 151674 # <|mimo_audio_start|> <|mimo_audio_end|>
PAD_IDS = (IMG_PAD, VID_PAD, AUD_PAD)
PIXEL_MEAN = [123.675, 116.28, 103.53] # 官方 processor 常量 (= preprocessor_config 的 mean/std ×255)
PIXEL_STD = [58.395, 57.12, 57.375]
CACHE_VER = 1 # 预处理参数变化时递增 (版本不符视为未命中并覆盖)

G_dev = None
G_vis = None # MiMoVisionTransformer
G_aenc = None # MiMoAudioEncoder
G_semb = None # speech_embeddings (ModuleList)
G_atok = None # MiMoAudioTokenizer (只有 encoder)
G_mod = None # 官方 modeling 模块 (动态加载)
G_ffmpeg = None # (ffmpeg, ffprobe) 路径
G_cache_dir = None # 媒体缓存目录 (<cache>/media), None 不缓存
G_tmp_dir = None # 解码用临时文件目录 (ffmpeg 的 mp4 等格式需要可 seek 的输入)
G_lock = threading.Lock() # 塔前向串行 (单 GPU; 缓存命中不进锁)
G_mean = None
G_std = None
G_hann = None
G_melfb = None


class MediaError(Exception): # 媒体解码/处理失败 (对该请求报错, 进程不退出)
    pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def find_ffmpeg(): # 项目 tools/ 下的静态 ffmpeg (下载见 README), MIMO_FFMPEG_DIR 可覆盖, 最后找 PATH
    root = os.path.dirname(os.path.abspath(__file__))
    for d in (os.environ.get("MIMO_FFMPEG_DIR"), os.path.join(root, "tools")):
        if d and os.path.isfile(os.path.join(d, "ffmpeg")):
            return os.path.join(d, "ffmpeg"), os.path.join(d, "ffprobe")
    import shutil
    f, p = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if f and p:
        return f, p
    raise RuntimeError("❌ 找不到 ffmpeg/ffprobe: 放到仓库 tools/ 下 (静态版, 见 README) 或设 MIMO_FFMPEG_DIR")


def load(repo_dir, audio_tok_dir, gpu, cache_dir, tmp_dir):
    # 加载三个塔到 cuda:<gpu> (bf16, 官方精度); 显存不够时由 torch 报错, 调用方任其退出
    # cache_dir: 服务的缓存目录 (媒体缓存放 <cache_dir>/media), None 不缓存; tmp_dir: 解码临时文件目录
    global G_dev, G_vis, G_aenc, G_semb, G_atok, G_mod, G_ffmpeg, G_cache_dir, G_tmp_dir, G_mean, G_std, G_hann, G_melfb
    t0 = time.time()
    G_ffmpeg = find_ffmpeg()
    G_dev = f"cuda:{gpu}"
    if cache_dir is not None:
        G_cache_dir = os.path.join(cache_dir, "media")
        os.makedirs(G_cache_dir, exist_ok=True)
    G_tmp_dir = tmp_dir
    os.makedirs(G_tmp_dir, exist_ok=True)
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    Vis = get_class_from_dynamic_module("modeling_mimo_v2.MiMoVisionTransformer", repo_dir)
    G_mod = sys.modules[Vis.__module__]
    cfg = json.load(open(os.path.join(repo_dir, "config.json")))
    vis = Vis(G_mod._as_namespace(cfg["vision_config"]))
    vis.merger.ln_q = torch.nn.RMSNorm(cfg["vision_config"]["hidden_size"], eps=1e-6) # ckpt 只有 ln_q.weight 且 mlp 无 bias: 官方 serving (vLLM) 的 merger 是 RMSNorm + bias=False, HF modeling 文件里的 LayerNorm/带 bias Linear 与 ckpt 不符
    vis.merger.mlp[0].bias = None
    vis.merger.mlp[2].bias = None
    aenc = G_mod.MiMoAudioEncoder(G_mod._as_namespace(cfg["audio_config"]))
    aenc.input_local_transformer.embed_tokens = torch.nn.Embedding(1, 1) # 不用 (只走 inputs_embeds), 换成占位省显存 (ckpt 里也没有这份权重)
    semb = G_mod._build_speech_embeddings(G_mod._as_namespace(cfg["audio_config"]))
    idx = json.load(open(os.path.join(repo_dir, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    sds = {"visual.": (vis, {}), "audio_encoder.": (aenc, {}), "speech_embeddings.": (semb, {})} # 本仓库塔权重没有 model. 前缀 (modeling 的 _keys 映射做了同样处理)
    pref = {k: p for k in idx for p in sds if k.startswith(p)}
    for sh in sorted({idx[k] for k in pref}):
        with safe_open(os.path.join(repo_dir, sh), "pt") as f:
            for k in f.keys():
                if k in pref:
                    sds[pref[k]][1][k[len(pref[k]):]] = f.get_tensor(k)
    if len(pref) != sum(len(d) for _, d in sds.values()):
        raise RuntimeError(f"❌ 塔权重数不符: 期望 {len(pref)}, 实际读到 {sum(len(d) for _, d in sds.values())}")
    for p, (m, sd) in sds.items():
        missing, unexpected = m.load_state_dict(sd, strict=False, assign=True) # assign: 直接用 ckpt 的 bf16 张量
        bad = [k for k in missing if "embed_tokens" not in k] + list(unexpected)
        if bad:
            raise RuntimeError(f"❌ {p} 权重不匹配: {bad[:8]}")
        m.to(G_dev).eval().requires_grad_(False)
    G_vis, G_aenc, G_semb = vis, aenc, semb
    tc = G_mod.MiMoAudioTokenizerConfig(**json.load(open(os.path.join(audio_tok_dir, "config.json"))))
    atok = G_mod.MiMoAudioTokenizer(tc)
    from safetensors.torch import load_file
    sd = load_file(os.path.join(audio_tok_dir, "model.safetensors"), device="cpu")
    missing, unexpected = atok.load_state_dict(sd, strict=False, assign=True) # 文件里还有 decoder/vocoder (重建用), 本类只实例化 encoder
    if missing:
        raise RuntimeError(f"❌ 音频 tokenizer 缺权重: {missing[:8]}")
    G_atok = atok.to(G_dev, torch.bfloat16).eval()
    G_atok.requires_grad_(False)
    G_mean = torch.tensor(PIXEL_MEAN, device=G_dev).view(1, -1, 1, 1)
    G_std = torch.tensor(PIXEL_STD, device=G_dev).view(1, -1, 1, 1)
    G_hann = torch.hann_window(AUD_WIN) # periodic (与 torchaudio 默认一致)
    G_melfb = mel_fbank(AUD_NFFT // 2 + 1, AUD_NMELS, AUD_SR)
    n = sum(p.numel() for p in list(G_vis.parameters()) + list(G_aenc.parameters()) + list(G_semb.parameters()) + list(G_atok.parameters()))
    log(f"✅ 多模态塔加载完成 ({G_dev}, bf16, {n / 1e6:.0f}M 参数, {time.time() - t0:.1f}s), ffmpeg {G_ffmpeg[0]}")


# ---- 信号处理 (自实现, 与 torchaudio 等价; 环境里没有 torchaudio, 行为验证见 tests/test_mm_units.py) ----

def mel_fbank(n_freqs, n_mels, sr, fmin=0.0, fmax=None): # torchaudio melscale_fbanks (htk 刻度, norm=None) 等价: 三角滤波器组 (n_freqs, n_mels)
    fmax = fmax if fmax is not None else sr / 2
    all_freqs = torch.linspace(0, sr // 2, n_freqs, dtype=torch.float64)
    hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    m_pts = torch.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2, dtype=torch.float64)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1] # (n_mels+1,)
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1) # (n_freqs, n_mels+2)
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down, up), min=0.0).float()


def melspec(wave): # (T,) f32 cpu -> (帧数, 128) log-mel; torchaudio MelSpectrogram(power=1, center=True, pad_mode reflect) + log(clip 1e-7) 等价
    spec = torch.stft(wave, AUD_NFFT, AUD_HOP, AUD_WIN, G_hann, center=True, pad_mode="reflect", return_complex=True).abs() # (481, 帧数)
    mel = G_melfb.T @ spec # (128, 帧数)
    return torch.log(torch.clamp(mel, min=1e-7)).transpose(0, 1).contiguous() # (帧数, 128)


def resample(wave, orig, new): # torchaudio.functional.resample 等价 (sinc_interp_hann, lowpass_filter_width=6, rolloff=0.99); wave (T,) f32
    if orig == new:
        return wave
    g = math.gcd(orig, new)
    orig_f, new_f = orig // g, new // g
    LPW, ROLLOFF = 6, 0.99
    base = min(orig_f, new_f) * ROLLOFF
    width = int(math.ceil(LPW * orig_f / base))
    idx = torch.arange(-width, width + orig_f, dtype=torch.float64)[None, None] / orig_f # (1, 1, k)
    t = torch.arange(0, -new_f, -1, dtype=torch.float64)[:, None, None] / new_f + idx # (new_f, 1, k)
    t = (t * base).clamp_(-LPW, LPW)
    window = torch.cos(t * math.pi / LPW / 2) ** 2
    t = t * math.pi
    kernels = (torch.where(t == 0, torch.tensor(1.0, dtype=torch.float64), t.sin() / t) * window * (base / orig_f)).to(wave.dtype) # (new_f, 1, k)
    n = wave.shape[0]
    x = torch.nn.functional.pad(wave[None, None], (width, width + orig_f))
    out = torch.nn.functional.conv1d(x, kernels, stride=orig_f) # (1, new_f, T')
    out = out.transpose(1, 2).reshape(1, -1)[0]
    return out[: int(math.ceil(new * n / orig))]


# ---- ffmpeg 解码 (媒体字节 -> 帧 / 波形); mp4 等格式需要可 seek 输入, 先落临时文件 ----

def run_ff(args, input_bytes=None): # 返回 stdout bytes, 失败抛 MediaError (stderr 摘要)
    r = subprocess.run(args, input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise MediaError(f"ffmpeg/ffprobe 失败 (code {r.returncode}): {r.stderr.decode('utf-8', 'replace')[-400:]}")
    return r.stdout


class TmpMedia: # 媒体字节落临时文件 (用完即删)
    def __init__(self, data):
        self.path = os.path.join(G_tmp_dir, f"media_{os.getpid()}_{threading.get_ident()}_{time.time_ns()}")
        with open(self.path, "wb") as f:
            f.write(data)

    def __enter__(self):
        return self.path

    def __exit__(self, *a):
        os.unlink(self.path)


def probe(path): # 容器探测: {duration, streams: [{type, w, h, sample_rate, channels}]}
    out = run_ff([G_ffmpeg[1], "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    j = json.loads(out)
    dur = float(j.get("format", {}).get("duration", 0) or 0)
    vids = [s for s in j.get("streams", []) if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) != 1]
    auds = [s for s in j.get("streams", []) if s.get("codec_type") == "audio"]
    for s in vids + auds: # 单流自身的时长 (容器没有时长时兜底)
        if dur <= 0 and s.get("duration"):
            dur = float(s["duration"])
    return dur, vids, auds


def decode_audio(path, stream_idx=None): # -> (波形 (T,) f32 cpu @24k, 时长秒); 原生采样率解码 + 自实现重采样 (官方路径)
    _, _, auds = probe(path)
    if not auds:
        raise MediaError("没有音频流")
    a = auds[0] if stream_idx is None else next(s for s in auds if int(s["index"]) == stream_idx)
    sr, ch = int(a["sample_rate"]), int(a["channels"])
    args = [G_ffmpeg[0], "-v", "error", "-i", path, "-vn", "-map", f"0:{int(a['index'])}", "-f", "f32le", "-c:a", "pcm_f32le"]
    raw = run_ff(args + ["pipe:1"])
    w = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(-1, ch) # (T, ch)
    w = w.mean(dim=1) if ch > 1 else w[:, 0] # 多声道取平均 (官方 waveform.mean(dim=0))
    if w.numel() == 0:
        raise MediaError("音频解码结果为空")
    dur = w.shape[0] / sr
    return resample(w.contiguous(), sr, AUD_SR), dur


def smart_resize(h, w, min_px, max_px): # 官方 processor 的 _smart_resize
    if min(h, w) < FACTOR:
        if h < w:
            h, w = FACTOR, int(w * FACTOR / h)
        else:
            w, h = FACTOR, int(h * FACTOR / w)
    elif max(h, w) / min(h, w) > 200:
        raise MediaError(f"宽高比超过 200: {h}x{w}")
    h_bar = round(h / FACTOR) * FACTOR
    w_bar = round(w / FACTOR) * FACTOR
    if h_bar * w_bar > max_px:
        beta = math.sqrt((h * w) / max_px)
        h_bar = math.floor(h / beta / FACTOR) * FACTOR
        w_bar = math.floor(w / beta / FACTOR) * FACTOR
    elif h_bar * w_bar < min_px:
        beta = math.sqrt(min_px / (h * w))
        h_bar = math.ceil(h * beta / FACTOR) * FACTOR
        w_bar = math.ceil(w * beta / FACTOR) * FACTOR
    return int(h_bar), int(w_bar)


def transform_frames(frames_u8, min_px, max_px): # (N, H, W, 3) u8 cpu -> (N, 3, h_bar, w_bar) f32 cpu 已标准化 (GPU 上 bilinear, 与官方一致)
    n, h, w, _ = frames_u8.shape
    h_bar, w_bar = smart_resize(h, w, min_px, max_px)
    out = torch.empty(n, 3, h_bar, w_bar, dtype=torch.float32)
    B = max(1, (64 << 20) // (h * w * 12)) # 每批原图 f32 占用 ~64MB
    for i in range(0, n, B):
        x = frames_u8[i:i + B].to(G_dev).permute(0, 3, 1, 2).float() # (b, 3, H, W)
        x = torch.nn.functional.interpolate(x, (h_bar, w_bar), mode="bilinear", align_corners=False)
        out[i:i + B] = ((x - G_mean) / G_std).cpu()
    return out


def flatten_visual(frames, grid_t): # (t*T_PATCH, 3, h, w) f32 -> (patch 数, 1536) 官方 _flatten_visual 布局
    h, w = frames.shape[-2:]
    gh, gw = h // PATCH, w // PATCH
    p = frames.view(grid_t, T_PATCH, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous().view(grid_t * gh * gw, 3 * T_PATCH * PATCH * PATCH)
    return p, (grid_t, gh, gw)


# ---- 塔前向 (G_lock 内调用; OOM 转 MediaError, 清空 torch 缓存) ----

def run_vision(patches, grid): # patches (N, 1536) f32 cpu, grid (t, gh, gw) -> (token 数, 6144) bf16 cpu; 按时序 grid 分块控制激活显存
    t, gh, gw = grid
    per = gh * gw # 每 grid 的 patch 数
    CH = max(1, 65536 // per) # 每次 ≤64k patch
    outs = []
    for i in range(0, t, CH):
        tc = min(CH, t - i)
        pv = patches[i * per:(i + tc) * per].to(G_dev)
        g = torch.tensor([[tc, gh, gw]], dtype=torch.int32, device=G_dev)
        with torch.no_grad():
            outs.append(G_vis(pixel_values=pv, grid_thw=g).cpu())
    return torch.cat(outs) # (t*gh*gw/4, 6144)


def run_audio(wave): # (T,) f32 cpu @24k -> (token 数, 6144) bf16 cpu; 官方 get_audio_feature 全链 (mel -> codes -> 局部 transformer -> 投影)
    mel = melspec(wave).to(G_dev, torch.bfloat16) # (帧数, 128)
    with torch.no_grad():
        return G_aenc.get_audio_feature([mel], G_semb, G_atok.encoder).cpu()


def oom_guard(fn, *a): # 塔前向的显存不足只影响本请求
    try:
        return fn(*a)
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        raise MediaError(f"显存不足, 无法处理本次媒体输入: {e}")


# ---- 三种媒体 -> (token 序列, embedding (n, 6144) bf16, 元数据) ----

def conv_image(data):
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise MediaError(f"图片解码失败: {e}")
    w, h = img.size
    u8 = torch.from_numpy(np.array(img, dtype=np.uint8)).unsqueeze(0) # (1, H, W, 3)
    fr = transform_frames(u8, IMG_MIN_PX, IMG_MAX_PX) # (1, 3, h_bar, w_bar)
    fr = fr.repeat(T_PATCH, 1, 1, 1) # 静态图在时间维复制 (官方)
    patches, grid = flatten_visual(fr, 1)
    embd = run_vision(patches, grid)
    ids = [VS] + [IMG_PAD] * embd.shape[0] + [VE]
    return ids, embd, {"type": "image", "width": w, "height": h}


def conv_audio(data):
    with TmpMedia(data) as path:
        wave, dur = decode_audio(path)
    embd = run_audio(wave)
    ids = [AS] + [AUD_PAD] * embd.shape[0] + [AE]
    return ids, embd, {"type": "audio", "duration": round(dur, 3)}


def conv_video(data):
    with TmpMedia(data) as path:
        dur, vids, auds = probe(path)
        if not vids:
            raise MediaError("没有视频流")
        if dur <= 0:
            raise MediaError("无法获取视频时长")
        w0, h0 = int(vids[0]["width"]), int(vids[0]["height"])
        n = max(int(math.ceil(dur * VIDEO_FPS)), 1)
        fps = VIDEO_FPS if n <= MAX_FRAMES else MAX_FRAMES / dur # 超长视频均匀降采样到 2048 帧
        n = min(n, MAX_FRAMES)
        raw = run_ff([G_ffmpeg[0], "-v", "error", "-i", path, "-vf", f"fps={fps:.10g}", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        wave = None
        if auds:
            wave, _ = decode_audio(path, int(auds[0]["index"]))
    frame_b = w0 * h0 * 3
    n_dec = len(raw) // frame_b
    if n_dec == 0:
        raise MediaError("视频解码不出任何帧")
    frames = torch.frombuffer(bytearray(raw[:n_dec * frame_b]), dtype=torch.uint8).reshape(n_dec, h0, w0, 3)
    ts = [i / fps for i in range(n_dec)]
    if n_dec % T_PATCH: # 补到时序 patch 整数倍 (复制末帧, 官方)
        frames = torch.cat([frames, frames[-1:].expand(T_PATCH - n_dec % T_PATCH, -1, -1, -1)])
        ts += [ts[-1]] * (T_PATCH - n_dec % T_PATCH)
    # 单帧像素预算: 总预算摊到每帧, 再按 default 档的 300 token 上限钳 (官方 API 估算代码同款)
    max_px = (TOTAL_MAX_TOKENS * 1024) * T_PATCH // frames.shape[0]
    max_px = max(IMG_MIN_PX, min(max_px, FRAME_DEFAULT_MAX_PX, IMG_MAX_PX))
    fr = transform_frames(frames, IMG_MIN_PX, max_px)
    grid_t = frames.shape[0] // T_PATCH
    patches, grid = flatten_visual(fr, grid_t)
    vid_embd = run_vision(patches, grid)
    n_per_grid = grid[1] * grid[2] // (MERGE * MERGE)
    grid_ts = ts[::T_PATCH]
    ts_ids = [mimo_tok.encode(f"{int(x // 60):02d}:{int(x % 60):02d}") for x in grid_ts]
    meta = {"type": "video", "width": w0, "height": h0, "duration": round(dur, 3), "n_frames": frames.shape[0], "has_audio": wave is not None}
    if wave is None: # 纯视频 (无音轨)
        ids = [VSTART]
        for g in range(grid_t):
            ids += ts_ids[g] + [VS] + [VID_PAD] * n_per_grid + [VE]
        ids += [VEND]
        return ids, vid_embd, meta
    aud_embd = run_audio(wave)
    total_atok = aud_embd.shape[0]
    ids, embds = [VSTART], []
    end_t = ts[-1] + 1.0 / fps # segment_end_time (官方: 最后一帧时间 + 1/fps)
    for g in range(grid_t): # interleave=0: 每个 grid 一组 [时间戳 + 视觉段 + 音频段]
        a0 = int(grid_ts[g] * AUD_TOK_PER_SEC)
        a1 = int(grid_ts[g + 1] * AUD_TOK_PER_SEC) if g + 1 < grid_t else int(end_t * AUD_TOK_PER_SEC)
        seg = min(a1, total_atok) - a0
        if seg <= 0:
            raise MediaError(f"音轨比画面短, 第 {g} 段切不出音频 token (音频 {total_atok} tok, 段起点 {a0})")
        ids += ts_ids[g] + [VS] + [VID_PAD] * n_per_grid + [VE, AS] + [AUD_PAD] * seg + [AE]
        embds.append(vid_embd[g * n_per_grid:(g + 1) * n_per_grid])
        embds.append(aud_embd[a0:a0 + seg])
    ids += [VEND]
    return ids, torch.cat(embds), meta


# ---- 文件缓存: <cache>/media/<sha256>, 一个条目一个文件 = [8B json 长度][json 元数据][token 序列 int32][embedding bf16] ----

def cache_get(key): # 命中返回 (ids, embd bf16 tensor), 并把 mtime 改成现在 (最后使用时间); 未命中/版本不符返回 None
    if G_cache_dir is None:
        return None
    path = os.path.join(G_cache_dir, key)
    try:
        data = open(path, "rb").read()
    except FileNotFoundError:
        return None
    hl = struct.unpack("<Q", data[:8])[0]
    meta = json.loads(data[8:8 + hl])
    if meta.get("v") != CACHE_VER:
        return None
    n_ids, n_embd = meta["n_tokens"], meta["n_embd"]
    o = 8 + hl
    ids = np.frombuffer(data, dtype=np.int32, count=n_ids, offset=o).tolist()
    embd = torch.frombuffer(bytearray(data[o + n_ids * 4:o + n_ids * 4 + n_embd * 6144 * 2]), dtype=torch.uint16).view(n_embd, 6144).view(torch.bfloat16)
    os.utime(path, None)
    return ids, embd


def cache_put(key, ids, embd, meta):
    if G_cache_dir is None:
        return
    meta = {"v": CACHE_VER, **meta, "n_tokens": len(ids), "n_embd": embd.shape[0], "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    j = json.dumps(meta, ensure_ascii=False).encode()
    tmp = os.path.join(G_tmp_dir, f"media_put_{key[:16]}_{time.time_ns()}")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(j)) + j)
        f.write(np.asarray(ids, dtype=np.int32).tobytes())
        f.write(embd.view(torch.uint16).numpy().tobytes())
    os.replace(tmp, os.path.join(G_cache_dir, key)) # 原子替换 (写一半崩了只留 tmp, 启动时清)


def convert(kind, data): # 入口: kind in (image, video, audio), data = 原始字节; 返回 (token 序列 list, embedding f32 numpy (n, 6144), 原始字节 sha256)
    key = hashlib.sha256(data).hexdigest()
    hit = cache_get(key)
    if hit is not None:
        ids, embd = hit
        return ids, embd.float().numpy(), key
    t0 = time.time()
    with G_lock:
        ids, embd, meta = oom_guard({"image": conv_image, "video": conv_video, "audio": conv_audio}[kind], data)
    if sum(1 for t in ids if t in PAD_IDS) != embd.shape[0]:
        raise RuntimeError(f"❌ 占位数与 embedding 数不一致: {sum(1 for t in ids if t in PAD_IDS)} vs {embd.shape[0]}")
    meta["orig_bytes"] = len(data)
    cache_put(key, ids, embd, meta)
    log(f"ℹ️ 媒体转换 {meta} -> {len(ids)} tokens ({embd.shape[0]} 个 embedding), {time.time() - t0:.2f}s")
    return ids, embd.float().numpy(), key
