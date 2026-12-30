#!/usr/bin/env python3
# prefill 捞针: 长 filler 中部埋口令, prefill 吃进后贪心答题, 验证各位置 KV 功能上可用 (深层 KV RMS 漂移的功能性复核)
# 用法 (conda env local_llm 或 quant): MIMO_CTX=8192 python -u test_pf_needle.py [--n-ctx 1800] [--max-new 300]
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok

IM_START, IM_END, THINK = 151644, 151645, 151667

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--n-ctx", type=int, default=1800)
ap.add_argument("--max-new", type=int, default=300)
ag = ap.parse_args()

mimo_tok.load(f"{ag.repo}/tokenizer.json")
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_text.txt")).read()
filler = mimo_tok.encode(text * 8)
needle = mimo_tok.encode("\n特别备注: 本文档的秘密口令是蓝色独角兽42。请记住它。\n")
body = filler[: ag.n_ctx // 5] + needle + filler[ag.n_ctx // 5 : ag.n_ctx - len(needle)]
q = "上面文档里提到的秘密口令是什么? 直接回答口令本身。"
ids = [IM_START] + mimo_tok.encode("user\n") + body + mimo_tok.encode("\n" + q) + [IM_END, IM_START] + mimo_tok.encode("assistant\n")
print(f"ℹ️ prompt {len(ids)} tokens (针在 ~{ag.n_ctx // 5} 位置)")
mimo.init()
lg = mimo.prefill(ids)
out = []
for _ in range(ag.max_new):
    nxt = int(lg.argmax())
    out.append(nxt)
    lg = mimo.step(nxt)
ans = b"".join(mimo_tok.token_bytes(t) for t in out).decode("utf-8", errors="replace")
print("—— 回答 ——")
print(ans)
ok = "蓝色独角兽42" in ans or ("蓝色独角兽" in ans and "42" in ans)
print("✅ 捞针通过" if ok else "❌ 捞针失败")
os._exit(0 if ok else 1)
