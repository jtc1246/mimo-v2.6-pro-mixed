#!/usr/bin/env python3
# bits=4 端到端贪心对照: 引擎 vs 量化管线 generate_final.py --bits 4 的历史输出 (bf16 官方 modeling, 同一 4bit checkpoint)
# 两实现精度路径不同 (引擎 KV Q8_0), 贪心可能分叉; 主判据 = teacher-forced top1 一致率
# 用法 (conda env quant): MIMO_CTX=4096 MIMO_NPU=0 python -u test_gen_w4.py [--max-new 30]  (回退盘上流式, 慢; NPU 模式去掉 MIMO_NPU=0)
# ⚠️ 2027-01-02 embedding 运行口径改 bf16 (见 docs/impl.md) 后, 下方内嵌参考仍是旧口径 (embed q4_K/q5_K 的 generate_final 历史输出),
# 对照会整体偏低, 是口径漂移非回归; 参考待空闲时用新口径 generate_final 重生成
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--max-new", type=int, default=30)
ag = ap.parse_args()

tok = AutoTokenizer.from_pretrained(ag.repo, trust_remote_code=True)
prompts = [
    ("中文叙述", "人工智能的发展历史可以追溯到 20 世纪", " 50 年代，当时计算机科学家开始研究如何让计算机模拟人类的智能行为。在接下来的几十年里，人工智能经历了多次起伏，包括早期的符号主义、连接主义和行为主义"),
    ("英文", "The main difference between TCP and UDP is", " that TCP is a connection-oriented protocol, while UDP is a connectionless protocol. TCP provides reliable, ordered, and error-checked delivery of data, while UDP provides a faster, but less reliable, delivery of data."),
]
mimo.init(bits=4)
allok = True
for name, text, expect in prompts:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    exp_ids = tok(expect, add_special_tokens=False)["input_ids"]
    mimo.reset()
    for t in ids[:-1]:
        mimo.step(t, want_logits=False)
    lg = mimo.step(ids[-1])
    agree = 0
    for t in exp_ids: # ① teacher-forced top1 一致率
        agree += int(lg.argmax()) == t
        lg = mimo.step(t)
    mimo.reset()
    for t in ids[:-1]:
        mimo.step(t, want_logits=False)
    lg = mimo.step(ids[-1])
    out = []
    for i in range(ag.max_new): # ② 自由贪心 (看流畅度)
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
print("✅ W4 生成对照通过 (teacher-forced 一致率 >= 85%)" if allok else "❌ W4 生成对照失败", flush=True)
sys.exit(0 if allok else 1)
