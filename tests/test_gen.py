#!/usr/bin/env python3
# 端到端贪心生成对照: 引擎 vs 量化管线 generate_final.py 的历史输出 (bf16 官方 modeling, 同一 checkpoint; 期望输出已内嵌下方 prompts, 原始 log 在本机未入库, 该脚本在 HF checkpoint 仓库的 quant_pipeline/ 下)
# 两实现精度路径不同, 贪心序列可能在某步分叉; 看前缀一致长度与文本质量
# 用法 (conda env quant, 需要 tokenizer): MIMO_CTX=4096 python -u test_gen.py [--max-new 60]
# ⚠️ 2027-01-02 embedding 运行口径改 bf16 (见 docs/impl.md) 后, 下方内嵌参考仍是旧口径 (embed q4_K/q5_K 的 generate_final 历史输出),
# 对照会整体偏低 (2bit 实测 83.3%/93.3%), 是口径漂移非回归; 参考待空闲时用新口径 generate_final 重生成
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--max-new", type=int, default=60)
ag = ap.parse_args()

tok = AutoTokenizer.from_pretrained(ag.repo, trust_remote_code=True)
prompts = [
    ("中文叙述", "人工智能的发展历史可以追溯到 20 世纪", " 50 年代，当时计算机科学家开始尝试让计算机模拟人类的思维和行为。以下是人工智能发展历史的一些重要里程碑：\n\n1. 1950 年：图灵提出了“图灵测试”，这是一种测试计算机是否具有智能的方法。\n2. 19"),
    ("英文", "The main difference between TCP and UDP is", " that TCP is a connection-oriented protocol, while UDP is a connectionless protocol. TCP guarantees the delivery of data in the correct order, while UDP does not. TCP is slower than UDP because it requires more overhead to establish and maintain a connection. UDP is faster than TCP because it does not require a"),
]
mimo.init()
allok = True
for name, text, expect in prompts:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    exp_ids = tok(expect, add_special_tokens=False)["input_ids"]
    # ① teacher-forced top1 一致率 (主判据: 贪心分叉只看单点, 教师强制看全程)
    mimo.reset()
    for t in ids[:-1]:
        mimo.step(t, want_logits=False)
    lg = mimo.step(ids[-1])
    agree = 0
    for t in exp_ids:
        agree += int(lg.argmax()) == t
        lg = mimo.step(t)
    # ② 自由贪心 (看流畅度, 允许与参考分叉)
    mimo.reset()
    for t in ids[:-1]:
        mimo.step(t, want_logits=False)
    lg = mimo.step(ids[-1])
    out = []
    for i in range(ag.max_new):
        nxt = int(lg.argmax())
        out.append(nxt)
        lg = mimo.step(nxt)
    pre = 0
    while pre < min(len(out), len(exp_ids)) and out[pre] == exp_ids[pre]:
        pre += 1
    rate = agree / len(exp_ids)
    print(f"📌 [{name}] teacher-forced top1 一致 {agree}/{len(exp_ids)} ({rate:.1%}), 自由贪心前缀一致 {pre}")
    print(f"   引擎: {tok.decode(out)!r}", flush=True)
    if rate < 0.85:
        print(f"   参考: {expect!r}", flush=True)
        allok = False
print("✅ 生成对照通过 (teacher-forced 一致率 >= 85%)" if allok else "❌ 生成对照失败", flush=True)
sys.exit(0 if allok else 1)
