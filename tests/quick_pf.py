#!/usr/bin/env python3
# prefill kernel 改动的最小验证 (~4 分钟): ① 浅层 prefill + 贪心续写 (文本 sanity) ② 960k 深度单 chunk 计时
# 方向确认后才跑完整对拍/全深度 bench; 用法: MIMO_CTX=1048576 python -u quick_pf.py [--depth 983040]
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--depth", type=int, default=983040)
ag = ap.parse_args()

mimo_tok.load(f"{ag.repo}/tokenizer.json")
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_text.txt")).read()
ids = mimo_tok.encode(text * 20)[:4096]
mimo.init()
t0 = time.time()
lg = mimo.prefill(ids[:2048])
print(f"📊 浅层 prefill 2048: {time.time() - t0:.2f}s = {2048 / (time.time() - t0):.0f} tok/s", flush=True)
out = []
for _ in range(8):
    nxt = int(lg.argmax())
    out.append(nxt)
    lg = mimo.step(nxt)
print("   续写:", b"".join(mimo_tok.token_bytes(t) for t in out).decode("utf-8", errors="replace"))
mimo.setpos(ag.depth)
mimo.prefill(ids, want_logits=False) # 预热
mimo.setpos(ag.depth)
t0 = time.time()
mimo.prefill(ids, want_logits=False)
dt = time.time() - t0
print(f"📊 深度 {ag.depth} 单 chunk 4096: {dt:.2f}s = {4096 / dt:.0f} tok/s", flush=True)
os._exit(0)
