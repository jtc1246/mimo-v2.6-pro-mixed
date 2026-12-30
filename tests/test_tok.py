#!/usr/bin/env python3
# mimo_tok vs 官方 HF tokenizer 对照: 常规/刁钻文本 + 随机 unicode 采样 (已知 unicodedata 与 HF 正则引擎的 Unicode 版本差异只影响生僻码位)
# 用法 (conda env quant): python -u test_tok.py [--nrand 2000]
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo_tok
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--nrand", type=int, default=2000)
ag = ap.parse_args()

hf = AutoTokenizer.from_pretrained(ag.repo, trust_remote_code=True)
mimo_tok.load(f"{ag.repo}/tokenizer.json")

cases = [
    "人工智能的发展历史可以追溯到 20 世纪",
    "Hello, world! It's a test. I'll say we've DONE'T weird'S cases.",
    "C++ 实现快速排序:\n```cpp\n#include <vector>\nint main() { return 0; }\n```\n",
    "  缩进  与\t制表符\r\n混合   换行\n\n\n结尾空格   ",
    "emoji 😀🎉🇨🇳 组合 é (e+́) ñ 한국어 日本語 ひらがな カタカナ عربى русский",
    "数字123混合abc456，全角１２３，分数½¾，罗马Ⅷ",
    "http://a.b/c?d=e&f=g #tag @user 50% $100 €200 ¥300",
    "'s 't 're 'LL 'D 'Ve 'M 单引号'在'中间",
    "​ 　 特殊空白   行分隔",
    "".join(chr(c) for c in range(0x20, 0x7f)),
    "多行\n\ncode:\n    indented\n        more\n\tTab\n",
]
fail = 0
for t in cases:
    a = mimo_tok.encode(t)
    b = hf(t, add_special_tokens=False)["input_ids"]
    if a != b:
        fail += 1
        print(f"❌ 不一致: {t[:50]!r}\n   自写 {a[:30]}\n   官方 {b[:30]}", flush=True)
    if mimo_tok.decode(b) != hf.decode(b):
        fail += 1
        print(f"❌ decode 不一致: {t[:50]!r}", flush=True)
print(f"ℹ️ 固定用例 {len(cases)} 条, 不一致 {fail}", flush=True)

random.seed(1246)
rfail = 0
pools = [(0x20, 0x2000), (0x2000, 0x3000), (0x3000, 0xD7FF), (0xF900, 0x10000), (0x10000, 0x2FFFF)]
for i in range(ag.nrand):
    lo, hi = pools[i % len(pools)]
    t = "".join(chr(random.randrange(lo, hi)) for _ in range(random.randrange(1, 30)))
    t = "".join(c for c in t if not (0xD800 <= ord(c) <= 0xDFFF))
    a = mimo_tok.encode(t)
    b = hf(t, add_special_tokens=False)["input_ids"]
    if a != b:
        rfail += 1
        if rfail <= 5:
            print(f"⚠️ 随机不一致 #{rfail}: {[hex(ord(c)) for c in t[:10]]}", flush=True)
print(f"ℹ️ 随机 unicode {ag.nrand} 条, 不一致 {rfail} ({rfail / ag.nrand:.2%}, 生僻码位的 Unicode 版本差异预期少量)", flush=True)

# chat 模板拼接对照 (mimo_chat.py 的拼法 vs 官方 apply_chat_template)
IM_START, IM_END, THINK, THINK_END = 151644, 151645, 151667, 151668
tfail = 0
for q, nothink in [("用一句话介绍一下北京", False), ("Hello!\nWhat's up?", False), ("1+1=?", True)]:
    mine = [IM_START] + mimo_tok.encode("user\n" + q) + [IM_END, IM_START] + mimo_tok.encode("assistant\n")
    if nothink:
        mine += [THINK, THINK_END]
    ref = hf.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True, enable_thinking=not nothink)
    ref = ref["input_ids"] if not isinstance(ref, list) else ref
    if mine != list(ref):
        tfail += 1
        print(f"❌ 模板不一致: {q!r}\n   自拼 {mine}\n   官方 {list(ref)}", flush=True)
print(f"ℹ️ chat 模板拼接 3 条, 不一致 {tfail}", flush=True)
ok = fail == 0 and rfail < ag.nrand * 0.02 and tfail == 0
print("✅ tokenizer 对照通过" if ok else "❌ tokenizer 对照失败", flush=True)
sys.exit(0 if ok else 1)
