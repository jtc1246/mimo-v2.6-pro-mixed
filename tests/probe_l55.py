#!/usr/bin/env python3
# 定位 token0 层级突跳: 引擎每层 attn_out / ffn_out vs 参考, 找首个偏差源 (注意力还是专家)
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo

here = os.path.dirname(os.path.abspath(__file__))
ref = np.load(os.path.join(here, "ref_dump.npz"))
tokens = ref["tokens"].tolist()
mimo.init()
nt = int(sys.argv[1]) if len(sys.argv) > 1 else 1  # 看前 nt 个 token
for t in range(nt):
    r, a, f = mimo.step_dbg2(tokens[t])
    print(f"== token {t} (id {tokens[t]}) ==", flush=True)
    for li in range(70):
        ar, fr = ref["attn"][li, t], ref["mlp"][li, t]
        ae = float(np.linalg.norm(a[li] - ar) / (np.linalg.norm(ar) + 1e-30))
        fe = float(np.linalg.norm(f[li] - fr) / (np.linalg.norm(fr) + 1e-30))
        re = float(np.linalg.norm(r[li + 1] - ref["resid"][li + 1, t]) / (np.linalg.norm(ref["resid"][li + 1, t]) + 1e-30))
        if ae > 1e-2 or fe > 2e-2 or re > 2e-2:
            print(f"  层{li:2d}: attn rel {ae:.5f} (RMS e{np.sqrt((a[li]**2).mean()):.4f}/r{np.sqrt((ar**2).mean()):.4f})  ffn rel {fe:.5f} (RMS e{np.sqrt((f[li]**2).mean()):.4f}/r{np.sqrt((fr**2).mean()):.4f})  resid rel {re:.5f}", flush=True)
