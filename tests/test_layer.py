#!/usr/bin/env python3
# 引擎逐层对照: 读 ref_dump.npz (ref_dump.py 产出), 引擎逐 token teacher-forced, 对比每层残差 / KV 行 / 路由 / 最终 logits
# 同时导出引擎路由 engine_routes.npz, 供 ref_dump.py --force-route 做"同路由"受控对照 (隔离 top8 边界翻转)
# 用法 (conda env local_llm): MIMO_CTX=4096 python -u test_layer.py [ref_dump.npz] [--forced]
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo

here = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
forced = "--forced" in sys.argv  # 参考已用引擎路由重跑, 用严格阈值
ref_path = args[0] if args else os.path.join(here, "ref_dump.npz")
ref = np.load(ref_path)
tokens = ref["tokens"].tolist()
T = len(tokens)
resid_ref = ref["resid"]  # [71][T][6144]
# ⚠️ npz 成员每次下标访问都整体重读文件, 大数组必须先取出 (踩过: 循环里 ref["attn"][li,t] 每 token 重读 500GB)
attn_n = np.linalg.norm(ref["attn"], axis=2)  # [70][T] 范数 (抗相消分母)
mlp_n = np.linalg.norm(ref["mlp"], axis=2)
topk_ids_ref = ref["topk_ids"]  # [70][T][8]
klast_ref, vlast_ref = ref["klast"], ref["vlast"]
TH = 0.12 if forced else 5e-2  # 层 22/55 等 massive activation 相消层之后, 残差携带 bf16 参考自身量级的噪声, 层级阈值只能到 ~0.1 (判定主依据是 logits KL)
print(f"ℹ️ {T} tokens: {tokens} (阈值 {TH}, forced={forced})", flush=True)

mimo.init()
fail = 0
route_mismatch = 0
eng_ids = np.zeros((T, 69, 8), dtype=np.int32)
eng_w = np.zeros((T, 69, 8), dtype=np.float32)
for t, tk in enumerate(tokens):
    r = mimo.step_dbg(tk)  # [71][6144]
    rel_l = np.zeros(71)
    for li in range(71):
        a, b = r[li], resid_ref[li, t]
        den = np.linalg.norm(b)  # 抗相消: 分母取本层实际算过的量的最大范数 (massive activation 相消会放大朴素 rel)
        if li >= 1:
            den = max(den, attn_n[li - 1, t], mlp_n[li - 1, t])
        rel_l[li] = np.linalg.norm(a - b) / (den + 1e-30)
        if rel_l[li] > TH:
            fail += 1
    rmis = []
    for m in range(69):
        ids, w = mimo.route(m)
        eng_ids[t, m], eng_w[t, m] = ids, w
        if set(ids.tolist()) != set(topk_ids_ref[m + 1, t].tolist()):
            rmis.append(m + 1)
    route_mismatch += len(rmis)
    if t == 0:  # token 0 全层表 (定位首个偏差点)
        for li in range(71):
            tag = "embed" if li == 0 else f"层{li - 1:2d}"
            mark = " ❌" if rel_l[li] > TH else ""
            rt = " 路由翻转" if li >= 2 and (li - 1) in rmis else ""
            print(f"    {tag}: rel {rel_l[li]:.5f}{mark}{rt}", flush=True)
    print(f"  token {t} (id {tk}): 最差层 {int(rel_l.argmax()) - 1} rel {rel_l.max():.5f}, 路由翻转 {len(rmis)} 层 {rmis[:6]}", flush=True)
np.savez(os.path.join(here, "engine_routes.npz"), ids=eng_ids, w=eng_w)

kerr = verr = 0.0
for li in range(70):
    kv = mimo.kvrow(li, T - 1)
    k_ref = klast_ref[li].reshape(-1)
    v_ref = vlast_ref[li].reshape(-1)
    kerr = max(kerr, float(np.linalg.norm(kv[:1536] - k_ref) / (np.linalg.norm(k_ref) + 1e-30)))
    verr = max(verr, float(np.linalg.norm(kv[1536:] - v_ref) / (np.linalg.norm(v_ref) + 1e-30)))
print(f"ℹ️ KV 行最大相对差 (pos {T - 1}): K {kerr:.5f} V {verr:.5f}", flush=True)

mimo.reset()
for tk in tokens[:-1]:
    mimo.step(tk, want_logits=False)
lg = mimo.step(tokens[-1])
ref_lg = ref["logits"]
top1_e, top1_r = int(lg.argmax()), int(ref_lg.argmax())
e = np.exp(lg - lg.max()); p = e / e.sum()
er = np.exp(ref_lg - ref_lg.max()); pr = er / er.sum()
kl = float((pr * (np.log(pr + 1e-30) - np.log(p + 1e-30))).sum())
print(f"ℹ️ logits: 引擎 top1 {top1_e} (p={p[top1_e]:.4f}) vs 参考 top1 {top1_r} (p={pr[top1_r]:.4f}), KL {kl:.5f}, max|Δ| {np.abs(lg - ref_lg).max():.3f}", flush=True)
if forced:  # 严判硬门 = top1 / KL / KV / 路由逐位; 层级阈值只作诊断 (massive activation 相消层在长文本上偶发 >0.12, 不入判)
    ok = top1_e == top1_r and kl < 1e-3 and kerr < 3e-2 and verr < 3e-2 and route_mismatch == 0
    if fail: print(f"ℹ️ 层级超阈 {fail} 次 (诊断项, 不入判)", flush=True)
else:  # 非同路由: 路由边界翻转是预期的 (fp16 xh vs bf16 h2), 只看端到端 (NPU 模式含 A8 噪声, KL 上限放到 5e-3)
    ok = top1_e == top1_r and kl < 5e-3
print(("✅ 逐层对照通过" if ok else f"❌ 逐层对照失败 (超阈层次数 {fail}, 路由翻转 {route_mismatch})"), flush=True)
sys.exit(0 if ok else 1)
