#!/usr/bin/env python3
# prefill 批量路径 vs 逐 token decode 对拍: 同一 prompt 两种方式吃进, 比较末 token logits (top1/KL) + 贪心续写 + KV 行 RMS + 耗时
# 用法 (conda env quant): MIMO_CTX=8192 python -u test_prefill.py [--n-prompt 300] [--max-new 24]
import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--n-prompt", type=int, default=300)
ap.add_argument("--max-new", type=int, default=24)
ap.add_argument("--bits", type=int, default=2)
ag = ap.parse_args()

tok = AutoTokenizer.from_pretrained(ag.repo, trust_remote_code=True)
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_text.txt")).read()
ids = tok(text, add_special_tokens=False)["input_ids"]
while len(ids) < ag.n_prompt:
    ids = ids + ids # 文本不够就平铺
ids = ids[: ag.n_prompt]
print(f"ℹ️ prompt {len(ids)} tokens, 续写 {ag.max_new}")
mimo.init(bits=ag.bits)

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def greedy_cont(lg, n):
    out = []
    cur = int(lg.argmax())
    for _ in range(n):
        out.append(cur)
        lg = mimo.step(cur)
        cur = int(lg.argmax())
    return out, lg

def forced_cont(lg, toks): # teacher-forced: 喂定序列, 返回每步 top1
    tops = [int(lg.argmax())]
    for t in toks[:-1]:
        lg = mimo.step(t)
        tops.append(int(lg.argmax()))
    return tops

# ① 基线: 逐 token decode
mimo.reset()
t0 = time.time()
for t in ids[:-1]:
    mimo.step(t, want_logits=False)
lg_base = mimo.step(ids[-1])
t_base = time.time() - t0
cont_base, _ = greedy_cont(lg_base, ag.max_new)
kv_base = {}
for L in (0, 1, 7, 35, 55, 69):
    for p in (0, len(ids) // 2, len(ids) - 1):
        kv_base[(L, p)] = mimo.kvrow(L, p)
# ② prefill 路径: teacher-forced 喂基线的贪心序列 (主判据; 自由贪心前缀只作参考, ULP 级扰动就会在近平分点分叉)
mimo.reset()
t0 = time.time()
lg_pf = mimo.prefill(ids)
t_pf = time.time() - t0
tf_tops = forced_cont(lg_pf, cont_base)
tf_same = sum(1 for a, b in zip(tf_tops, cont_base) if a == b)
mimo.reset()
mimo.prefill(ids)
cont_pf, _ = greedy_cont(lg_pf, ag.max_new)
kv_err = 0.0 # 判线只看浅层; 深层漂移是 fp16/A8 两路径的路由边界翻转 + massive activation 放大, 属两实现真差异, 判定看 logits/贪心 (同 glm 先例)
for (L, p), ref in kv_base.items():
    got = mimo.kvrow(L, p)
    rms = float(np.sqrt(np.mean((got - ref) ** 2)) / (np.sqrt(np.mean(ref**2)) + 1e-20))
    print(f"   KV L{L} p{p}: 相对 RMS {rms:.3e}{'' if L <= 7 else ' (诊断)'}")
    if L <= 7:
        kv_err = max(kv_err, rms)
p_b, p_p = softmax(lg_base.astype(np.float64)), softmax(lg_pf.astype(np.float64))
kl = float(np.sum(p_b * (np.log(p_b + 1e-20) - np.log(p_p + 1e-20))))
top1_same = int(lg_base.argmax()) == int(lg_pf.argmax())
maxd = float(np.abs(lg_base - lg_pf).max())
npre = ag.max_new
for i in range(ag.max_new):
    if cont_base[i] != cont_pf[i]:
        npre = i
        break
print(f"📊 末 token: top1 {'一致' if top1_same else '❌ 不一致'} ({lg_base.argmax()} vs {lg_pf.argmax()}), KL {kl:.3e}, max|Δlogit| {maxd:.3f}")
print(f"📊 teacher-forced top1 一致 {tf_same}/{ag.max_new}, 自由贪心前缀一致 {npre}/{ag.max_new} (参考)")
print(f"📊 KV 行最大相对 RMS {kv_err:.3e}")
print(f"⏱️ 逐 token {t_base:.1f}s ({len(ids)/t_base:.1f} tok/s) vs prefill {t_pf:.2f}s ({len(ids)/t_pf:.1f} tok/s)")
print("   base:", tok.decode(cont_base))
print("   pf  :", tok.decode(cont_pf))
ok = top1_same and kl < 0.05 and kv_err < 0.05 and tf_same >= ag.max_new * 85 // 100 # teacher-forced >= 85% (同 test_gen 标准)
print("✅ prefill 对拍通过" if ok else "❌ prefill 对拍未过线")
os._exit(0 if ok else 1)
