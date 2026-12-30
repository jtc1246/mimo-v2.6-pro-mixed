#!/usr/bin/env python3
# 命令行单次问答 (decode-only 引擎, prompt 也逐 token 喂): python -u mimo_chat.py "问题" [--max-tokens 200] [--temp 0] [--no-think] [--raw]
# 需要 source $CANN_HOME/set_env.sh (MIMO_NPU=0 回退纯 GPU 则不需要)
import argparse
import os
import sys
import time
import numpy as np
import mimo
import mimo_tok

IM_START, IM_END, THINK, THINK_END, EOT = 151644, 151645, 151667, 151668, 151643

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--max-tokens", type=int, default=200)
ap.add_argument("--temp", type=float, default=0.0, help="0 = 贪心")
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--no-think", action="store_true")
ap.add_argument("--raw", action="store_true", help="不加 chat 模板, 直接续写")
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ag = ap.parse_args()

mimo_tok.load(f"{ag.repo}/tokenizer.json")
if ag.raw:
    ids = mimo_tok.encode(ag.question)
else:
    ids = [IM_START] + mimo_tok.encode("user\n" + ag.question) + [IM_END, IM_START] + mimo_tok.encode("assistant\n")
    if ag.no_think:
        ids += [THINK, THINK_END]
mimo.init()
t0 = time.time()
for t in ids[:-1]:
    mimo.step(t, want_logits=False)
lg = mimo.step(ids[-1])
print(f"ℹ️ prompt {len(ids)} tokens ({time.time() - t0:.1f}s)", file=sys.stderr, flush=True)
rng = np.random.default_rng(1246)
out, buf, printed = [], b"", 0
t0 = time.time()
for i in range(ag.max_tokens):
    if ag.temp <= 0:
        nxt = int(lg.argmax())
    else:
        p = np.exp((lg - lg.max()) / ag.temp)
        p /= p.sum()
        order = np.argsort(-p)
        cum = np.cumsum(p[order])
        keep = order[: max(1, int(np.searchsorted(cum, ag.top_p) + 1))]
        pk = p[keep] / p[keep].sum()
        nxt = int(rng.choice(keep, p=pk))
    out.append(nxt)
    buf += mimo_tok.token_bytes(nxt)
    try:
        s = buf.decode("utf-8")
        ok = len(buf)
    except UnicodeDecodeError as e:
        s = buf[: e.start].decode("utf-8")
        ok = e.start
    if len(s) > printed:
        print(s[printed:], end="", flush=True)
        printed = len(s)
    if ok == len(buf) and printed == len(s):
        pass
    if nxt in (IM_END, EOT):
        break
    lg = mimo.step(nxt)
dt = time.time() - t0
print(f"\nℹ️ 输出 {len(out)} tokens, {len(out) / dt:.1f} tok/s", file=sys.stderr, flush=True)
