#!/usr/bin/env python3
# 引擎运行间确定性 A/B: 同一进程内两次 reset+重放同一 token 序列, 对比每 token 每层路由与最终 logits 是否逐位一致
# 用法: MIMO_NPU=0 MIMO_CTX=4096 python -u test_determinism.py [ref_long.npz]  (NPU 模式去掉 MIMO_NPU=0)
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo

here = os.path.dirname(os.path.abspath(__file__))
ref_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "ref_long.npz")
tokens = np.load(ref_path)["tokens"].tolist()
T = len(tokens)
print(f"ℹ️ {T} tokens, 两遍重放", flush=True)
mimo.init()

def run_once():
    mimo.reset()
    ids = np.zeros((T, 69, 8), dtype=np.int32)
    w = np.zeros((T, 69, 8), dtype=np.float32)
    lg = None
    for t, tk in enumerate(tokens):
        lg = mimo.step(tk)  # 带 logits (与 test_layer 的 dbg 路径不同, 这里走正常 step)
        for m in range(69):
            ids[t, m], w[t, m] = mimo.route(m)
    return ids, w, lg

i1, w1, l1 = run_once()
i2, w2, l2 = run_once()
rmis = int((i1 != i2).any(axis=2).sum())
wmis = int((w1 != w2).sum())
lmis = int((l1 != l2).sum())
print(f"ℹ️ 路由不同 (token,层) 对数: {rmis} / {T * 69}; 权重逐位不同元素: {wmis}; 最终 logits 逐位不同: {lmis} / {len(l1)}", flush=True)
if rmis:
    d = np.argwhere((i1 != i2).any(axis=2))
    for t, m in d[:10]:
        print(f"  t{t} 层{m + 1}: {sorted(i1[t, m].tolist())} vs {sorted(i2[t, m].tolist())}", flush=True)
print("✅ 两遍逐位一致" if rmis == 0 and lmis == 0 else "❌ 存在运行间不确定性", flush=True)
sys.exit(0 if rmis == 0 and lmis == 0 else 1)
