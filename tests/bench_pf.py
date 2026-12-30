#!/usr/bin/env python3
# prefill 吞吐 bench: 分段 prefill 到目标 ctx, 每段报吞吐 (深 ctx 衰减曲线), 结尾贪心几步看连贯性
# 用法: MIMO_CTX=16384 python -u bench_pf.py [--total 8192] [--seg 2048]
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--total", type=int, default=8192)
ap.add_argument("--seg", type=int, default=2048)
ag = ap.parse_args()

mimo_tok.load(f"{ag.repo}/tokenizer.json")
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_text.txt")).read()
ids = mimo_tok.encode(text * 40)[: ag.total]
assert len(ids) == ag.total
mimo.init()
done = 0
while done < ag.total:
    seg = min(ag.seg, ag.total - done)
    t0 = time.time()
    mimo.prefill(ids[done : done + seg], want_logits=False)
    dt = time.time() - t0
    print(f"📊 ctx {done}..{done + seg}: {dt:.2f}s = {seg / dt:.0f} tok/s", flush=True)
    done += seg
t0 = time.time()
lg = mimo.step(ids[-1] if False else 198)  # 换行 token 续写
out = []
for _ in range(16):
    nxt = int(lg.argmax())
    out.append(nxt)
    lg = mimo.step(nxt)
print(f"📊 decode@{mimo.pos()}: {17 / (time.time() - t0):.1f} tok/s")
print("续写:", b"".join(mimo_tok.token_bytes(t) for t in out).decode("utf-8", errors="replace"))
os._exit(0)
