#!/usr/bin/env python3
# 深 ctx 速度测量: 用 setpos 跳到目标深度 (KV 零值, 访存/计算路径与真实相同), 在该深度测 prefill chunk 与 decode 的瞬时速度
# 用法: MIMO_CTX=1048576 python -u bench_deep.py [--depths 0,131072,524288,983040] [--pf-tokens 8192] [--dec-tokens 12]
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--depths", default="0,131072,262144,524288,983040")
ap.add_argument("--pf-tokens", type=int, default=8192)
ap.add_argument("--dec-tokens", type=int, default=12)
ag = ap.parse_args()

mimo_tok.load(f"{ag.repo}/tokenizer.json")
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_text.txt")).read()
ids = mimo_tok.encode(text * 40)[: ag.pf_tokens]
assert len(ids) == ag.pf_tokens
mimo.init()
for depth in [int(x) for x in ag.depths.split(",")]:
    mimo.setpos(depth)  # decode 在该深度本身测 (与 prefill 相互独立)
    lg = mimo.step(198)
    nxt = int(lg.argmax())
    for _ in range(3):
        lg = mimo.step(nxt)
        nxt = int(lg.argmax())
    t1 = time.time()
    for _ in range(ag.dec_tokens):
        lg = mimo.step(nxt)
        nxt = int(lg.argmax())
    d1 = (time.time() - t1) / ag.dec_tokens
    mimo.setpos(depth)
    t0 = time.time()
    mimo.prefill(ids, want_logits=False)
    dt = time.time() - t0
    print(f"📊 深度 {depth:>7}: prefill {ag.pf_tokens}/{dt:.2f}s = {ag.pf_tokens / dt:.0f} tok/s | decode {d1 * 1e3:.1f} ms/token = {1 / d1:.1f} tok/s", flush=True)
os._exit(0)
