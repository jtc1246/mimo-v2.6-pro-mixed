#!/usr/bin/env python3
# 采样测试 (直接 ctypes 调 libmimo.so 的 mimo_sample_spec, 不初始化引擎, 但加载 so 需要 CANN 环境):
# ① 快路径 (top-64 候选) vs 全量路径逐 seed 一致 (同一 double 求和顺序, 应 100% 一致, 允许排序并列的万分之一级差异)
# ② 语义: temp=0 贪心 = argmax; top_p 截断集合与 numpy 参考 (HF 语义) 一致; 思考状态的 spec 约束
import os, sys, ctypes, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL(f"{ROOT}/src/cmake_build/libmimo.so")
lib.mimo_seed.argtypes = [ctypes.c_uint64]
lib.mimo_sample_spec.restype = ctypes.c_int
lib.mimo_sample_spec.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
VOCAB = 152576
N_TEXT = 151643
THINK, THINK_END = 151667, 151668
EOS = (151643, 151645, 151672)
fails = 0
rng = np.random.default_rng(1246)
logits = (rng.standard_normal(VOCAB) * 4).astype(np.float32) # 连续随机, 无并列; 尖分布 (形态接近真实 logits, top_p 边界在前几十, 快路径应命中)
logits[rng.choice(N_TEXT, 50, replace=False)] += 12
flat = rng.standard_normal(VOCAB).astype(np.float32) # 平分布 (top-64 候选质量不够, 覆盖快路径回退到全量的分支)
flat[rng.choice(N_TEXT, 50, replace=False)] += 8


def sample(buf, seed, temp, spec, tk=0, tp=0.95, mp=0.0, pp=0.0, allow_text=1):
    lib.mimo_seed(seed)
    sp = (ctypes.c_int * len(spec))(*spec)
    return lib.mimo_sample_spec(buf.ctypes.data, temp, tk, tp, mp, pp, None, 0, sp, len(spec), allow_text)


def cmp_case(tag, temp, spec, n=3000, tk=0, tp=0.95, mp=0.0, buf=None):
    global fails
    if buf is None:
        buf = logits
    # presence_penalty=1e-30 且 hist 为空: 分布与 0 完全相同, 但强制走全量路径
    bad = sum(sample(buf, s, temp, spec, tk, tp, mp) != sample(buf, s, temp, spec, tk, tp, mp, pp=1e-30) for s in range(n))
    ok = bad <= n // 1000 # 浮点并列的排序差异允许极少数
    fails += not ok
    print(f"{'✅' if ok else '❌'} {tag}: 快 vs 全量 {n} 个 seed 不同 {bad}", flush=True)


cmp_case("正文 temp1.0 (eos spec)", 1.0, EOS)
cmp_case("思考中 temp1.0 (</think> spec)", 1.0, (THINK_END,))
cmp_case("temp=0.8", 0.8, EOS)
cmp_case("temp=1.3", 1.3, EOS)
cmp_case("top_k=20", 1.0, EOS, tk=20)
cmp_case("top_k=64", 1.0, EOS, tk=64)
cmp_case("min_p=0.05", 1.0, EOS, mp=0.05)
cmp_case("平分布 (候选不够, 快路径回退)", 1.0, EOS, n=500, buf=flat)

exp = int(np.argmax(logits[:N_TEXT])) # 可采样集合内 argmax (并列取 id 小的, 随机 f32 无并列)
for t in EOS:
    if logits[t] > logits[exp]:
        exp = t
g = sample(logits, 1, 0.0, EOS)
ok = g == exp
fails += not ok
print(f"{'✅' if ok else '❌'} 贪心 = 可采样集合内 argmax ({g} vs {exp})", flush=True)

ok = sample(logits, 7, 1.0, (THINK,), allow_text=0) == THINK and sample(logits, 8, 0.0, (THINK,), allow_text=0) == THINK
fails += not ok
print(f"{'✅' if ok else '❌'} 思考前只允许 <think> (allow_text=0 强制)", flush=True)

# 语义参考: numpy 按 HF 顺序 (temperature -> top_p) 算保留集合, C++ 采样 4000 个 seed 应全部落在集合内且覆盖全部高概率项 (平分布, 保留集大)
temp, tp = 1.0, 0.9
allowed = np.concatenate([flat[:N_TEXT], flat[list(EOS)]]).astype(np.float64)
aid = np.concatenate([np.arange(N_TEXT), np.array(EOS)])
p = np.exp((allowed - allowed.max()) / temp)  # (N_TEXT+3,)
p /= p.sum()
order = np.argsort(-p)
keep = order[:int(np.searchsorted(np.cumsum(p[order]), tp) + 1)] # 首次累计 >= top_p 的最小前缀 (越界那个保留)
keep_ids = set(aid[keep].tolist())
got = {sample(flat, s, temp, EOS, tp=tp) for s in range(4000)}
ok = got <= keep_ids
fails += not ok
print(f"{'✅' if ok else '❌'} top_p=0.9 采样集合 ⊆ numpy 参考保留集合 (保留 {len(keep_ids)}, 采到 {len(got)})", flush=True)
big = set(aid[order[:3]].tolist()) # 概率最大的 3 个一定会被采到
ok = big <= got
fails += not ok
print(f"{'✅' if ok else '❌'} 高概率项全部出现", flush=True)

for tag, temp2, tp2 in [("快路径 temp1", 1.0, 0.95), ("快路径 temp1.3", 1.3, 0.95), ("全量 top_p=1 (退化)", 1.0, 1.0)]:
    t0 = time.time()
    for s in range(100):
        sample(logits, s, temp2, EOS, tp=tp2)
    print(f"ℹ️ {tag}: {(time.time() - t0) / 100 * 1000:.3f} ms/次", flush=True)
t0 = time.time()
for s in range(50):
    sample(logits, s, 1.0, EOS, pp=1e-30)
print(f"ℹ️ 全量路径 (presence 强制): {(time.time() - t0) / 50 * 1000:.3f} ms/次", flush=True)
print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
