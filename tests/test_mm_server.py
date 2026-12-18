#!/usr/bin/env python3
# 多模态端到端测试 (需要先启动带多模态的 server.py): 红色圆形图片 (硬判据) + 合成音频/视频 (弱判据, 打印人工看) + usage 核对
import base64, io, json, math, os, subprocess, sys, time, argparse, urllib.request, urllib.error
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
G_base = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def post(body):
    req = urllib.request.Request(G_base + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def durl(mime, data):
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def main():
    global G_base
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ag = ap.parse_args()
    G_base = ag.base
    fails = 0
    # 红色圆形图
    im = Image.new("RGB", (512, 512), (255, 255, 255))
    ImageDraw.Draw(im).ellipse([96, 96, 416, 416], fill=(220, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    img_b = buf.getvalue()
    r = post({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": durl("image/png", img_b)}},
        {"type": "text", "text": "图里是什么形状? 什么颜色? 用一句话回答。"}]}], "temperature": 0})
    m = r["choices"][0]["message"]
    c = m["content"]
    ok = ("圆" in c or "circle" in c.lower()) and ("红" in c or "red" in c.lower())
    fails += not ok
    exp_img = (512 // 16) * (512 // 16) // 4
    log(f"{'✅' if ok else '❌'} [图片理解: 红色圆形] {c!r}")
    ok = r["usage"]["prompt_tokens"] > exp_img
    fails += not ok
    log(f"{'✅' if ok else '❌'} [图片 usage] prompt_tokens={r['usage']['prompt_tokens']} (应 > {exp_img})")
    # 多轮: 回传后追问 (历史里的图片走媒体缓存)
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl("image/png", img_b)}}, {"type": "text", "text": "图里是什么形状? 什么颜色? 用一句话回答。"}]},
            {"role": "assistant", "content": c, "reasoning_content": m.get("reasoning_content", "")},
            {"role": "user", "content": "它在图片的什么位置? 只说位置。"}]
    r2 = post({"messages": msgs, "temperature": 0})
    c2 = r2["choices"][0]["message"]["content"]
    ok = ("中" in c2 or "居中" in c2 or "center" in c2.lower()) # 圆在正中
    fails += not ok
    log(f"{'✅' if ok else '❌'} [多轮 (图片缓存还原)] {c2!r}")
    # 音频: 合成一段 523Hz (C5) 纯音
    FF = os.path.join(os.path.dirname(HERE), "tools", "ffmpeg")
    wav = os.path.join(HERE, "mm_media", "e2e_sine.wav")
    os.makedirs(os.path.dirname(wav), exist_ok=True)
    subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=523:duration=4:sample_rate=24000", wav], check=True)
    r3 = post({"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(open(wav, "rb").read()).decode(), "format": "wav"}},
        {"type": "text", "text": "这段音频里是什么声音? 用一句话回答。"}]}], "temperature": 0})
    c3 = r3["choices"][0]["message"]["content"]
    atok = math.ceil((((int(4 * 24000) // 240 + 1 - 1) // 2 + 1 + 1) // 2) / 4)
    ok = bool(c3) and r3["usage"]["prompt_tokens"] > atok
    fails += not ok
    log(f"{'✅' if ok else '❌'} [音频理解 (弱判据, 人工看)] {c3!r} usage={r3['usage']['prompt_tokens']}")
    # 视频 (testsrc 彩条测试画面 + 440Hz 音轨)
    mp4 = os.path.join(HERE, "mm_media", "e2e_av.mp4")
    subprocess.run([FF, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=6:size=640x360:rate=30", "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", mp4], check=True)
    r4 = post({"messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": durl("video/mp4", open(mp4, "rb").read())}},
        {"type": "text", "text": "描述一下这段视频的画面和声音, 两句话。"}]}], "temperature": 0})
    c4 = r4["choices"][0]["message"]["content"]
    ok = bool(c4) and r4["usage"]["prompt_tokens"] > 6 * 220 # 6 组 x ~220 视觉 token
    fails += not ok
    log(f"{'✅' if ok else '❌'} [视频理解 (弱判据, 人工看)] {c4!r} usage={r4['usage']['prompt_tokens']}")
    # 同图重发: 媒体缓存命中 (服务端日志应显示无 "媒体转换" 且响应正常)
    t0 = time.time()
    r5 = post({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": durl("image/png", img_b)}},
        {"type": "text", "text": "图里是什么形状? 什么颜色? 用一句话回答。"}]}], "temperature": 0})
    ok = r5["choices"][0]["message"]["content"] == c
    fails += not ok
    log(f"{'✅' if ok else '❌'} [同图重发 (媒体缓存) 结果一致] {time.time() - t0:.1f}s")
    log("✅ 全部通过" if not fails else f"❌ 失败 {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
