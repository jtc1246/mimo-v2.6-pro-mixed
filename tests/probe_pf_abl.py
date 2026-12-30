#!/usr/bin/env python3
# prefill 注意力 kernel 相位分解 (MIMO_PF_ABL, 同进程扫多掩码): 固定深度, 每个掩码跑一个 chunk 计时
# 用法: MIMO_CTX=1048576 python -u probe_pf_abl.py [--depth 983040] [--chunk 4096]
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
ap.add_argument("--chunk", type=int, default=4096)
ag = ap.parse_args()

mimo_tok.load(f"{ag.repo}/tokenizer.json")
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_text.txt")).read()
ids = mimo_tok.encode(text * 20)[: ag.chunk]
mimo.init()
masks = [(0, "完整"), (32, "不发射注意力"), (4 | 16, "无 S/PV mma"), (1 | 2, "无 KV 反量化 GM 读"), (8, "无 softmax"), (16, "无 PV mma")]
for m, name in masks:
    os.environ["MIMO_PF_ABL"] = str(m)
    mimo.setpos(ag.depth)
    mimo.prefill(ids, want_logits=False) # 预热 (页缓存/时钟)
    mimo.setpos(ag.depth)
    t0 = time.time()
    mimo.prefill(ids, want_logits=False)
    dt = time.time() - t0
    print(f"📊 掩码 {m:>2} ({name}): {dt:.2f}s = {ag.chunk / dt:.0f} tok/s", flush=True)
os._exit(0)
