# 路由频率统计: 真实文本 teacher-forced 喂 N token, 统计 69 层 x 384 专家激活直方图,
# 算 "每层取最热 C 个专家放 CUDA" 的命中率 (= 整专家搬移方案的收益上限); C 按显存份额取 24/48/96
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"))
ap.add_argument("--n", type=int, default=1200)
ap.add_argument("--corpus", default="/root/local_llm/quant/qwen/imatrix_calib.txt")  # 默认是本人本机的语料文件 (仓库外); 任意真实长文本都可以, 用 --corpus 指定
ag = ap.parse_args()

mimo_tok.load(f"{ag.repo}/tokenizer.json")
text = open(ag.corpus).read()
ids = mimo_tok.encode(text)[: ag.n]
assert len(ids) == ag.n, f"语料只有 {len(ids)} token"
mimo.init()
hist = np.zeros((69, 384), dtype=np.int64)  # [moe层][专家] 激活次数
histA = np.zeros((69, 384), dtype=np.int64)  # 前半 (选择集)
histB = np.zeros((69, 384), dtype=np.int64)  # 后半 (评估集)
for i, t in enumerate(ids):
    mimo.step(t, want_logits=False)
    hh = histA if i < len(ids) // 2 else histB
    for m in range(69):
        eids, _ = mimo.route(m)
        hist[m, eids] += 1
        hh[m, eids] += 1
    if (i + 1) % 200 == 0:
        print(f"  {i + 1}/{len(ids)} tokens", flush=True)
tot = hist.sum(axis=1)  # 每层总激活 = n*8
srt = np.sort(hist, axis=1)[:, ::-1]  # 每层降序 (in-sample, 偏乐观)
print(f"📊 {len(ids)} tokens x 69 层, 每层样本 {tot[0]} 次激活 (均匀期望 = C/384)")
h1, h2 = histA, histB  # held-out: 前半选 top-C, 后半评命中
for C in [24, 48, 96, 192]:
    cap = srt[:, :C].sum(axis=1) / tot
    sel = np.argsort(h1, axis=1)[:, ::-1][:, :C]  # 前半每层 top-C
    cap2 = np.array([h2[m, sel[m]].sum() for m in range(69)]) / h2.sum(axis=1)
    print(f"  每层最热 {C:3d} 个 ({C / 384:5.1%} 显存): in-sample {cap.mean():6.2%}  held-out 均值 {cap2.mean():6.2%} 最小 {cap2.min():6.2%} 最大 {cap2.max():6.2%}  (均匀基线 {C / 384:.1%})")
g = hist.sum(axis=0)
g = np.sort(g)[::-1]
print(f"  全局跨层聚合: top10% 专家占 {g[:38].sum() / g.sum():.1%}, 最热/最冷 = {g[0]}/{g[-1]}, 最热/均值 = {g[0] / g.mean():.2f}x")
