#!/usr/bin/env python3
# 采样 GPU 统计快路径测试 (需要引擎 + CANN): 引擎写出的 logits (指针与 itemp 匹配) 走 GPU 统计 (k_lstat*),
# 与全量路径逐 seed 对比 (GPU float 求和 vs host double, 允许极少数 top_p 边界差异); 指针不匹配时走 host 统计 (应与全量逐位一致)
# 用法: MIMO_CTX=4096 python -u test_sample_gpu.py
import ctypes, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok

REPO = os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd")
mimo_tok.load(f"{REPO}/tokenizer.json")
lib = mimo._lib
lib.mimo_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib.mimo_sample_spec.restype = ctypes.c_int
lib.mimo_sample_spec.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.mimo_seed.argtypes = [ctypes.c_uint64]
mimo.init()
VOCAB = mimo.VOCAB
EOS = mimo.EOS_IDS
logits = np.zeros(VOCAB, dtype=np.float32) # 引擎写出的缓冲 (指针匹配 + itemp=1.0 -> GPU 统计)
fails = 0


def sample(buf, seed, temp, spec, tk=0, tp=0.95, mp=0.0, pp=0.0):
    lib.mimo_seed(seed)
    sp = (ctypes.c_int * len(spec))(*spec)
    return lib.mimo_sample_spec(buf.ctypes.data, temp, tk, tp, mp, pp, None, 0, sp, len(spec), 1)


def cmp_case(tag, buf, temp, spec, n=3000, tol_frac=0.001, tk=0, tp=0.95, mp=0.0):
    global fails
    bad = sum(sample(buf, s, temp, spec, tk, tp, mp) != sample(buf, s, temp, spec, tk, tp, mp, pp=1e-30) for s in range(n))
    ok = bad <= int(n * tol_frac)
    fails += not ok
    print(f"{'✅' if ok else '❌'} {tag}: vs 全量 {n} 个 seed 不同 {bad}", flush=True)


ids = np.array(mimo_tok.encode("写一首关于秋天的诗。要求押韵, 每句七个字, 共四句。"), dtype=np.int32)
lib.mimo_prefill(ids.ctypes.data, len(ids), logits.ctypes.data)
cmp_case("prefill 后 GPU 统计 temp1.0", logits, 1.0, EOS)
cmp_case("GPU 统计 思考中 spec", logits, 1.0, (mimo.THINK_END,))
cmp_case("GPU 统计 top_k=20", logits, 1.0, EOS, tk=20)
cmp_case("GPU 统计 min_p=0.05", logits, 1.0, EOS, mp=0.05)
g_gpu = sample(logits, 1, 0.0, EOS)
g_full = sample(logits, 1, 0.0, EOS, pp=1e-30)
fails += g_gpu != g_full
print(f"{'✅' if g_gpu == g_full else '❌'} 贪心一致 ({g_gpu})", flush=True)
for i in range(4): # 往前走几步到更典型的位置再测
    t = sample(logits, 7 + i, 1.0, EOS)
    lib.mimo_step(t, logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
cmp_case("decode 几步后 GPU 统计 temp1.0", logits, 1.0, EOS)
cp = logits.copy() # 指针不匹配 -> host 统计, 应与全量逐位一致
cmp_case("host 统计 (副本) temp1.0", cp, 1.0, EOS, tol_frac=0)
cmp_case("host 统计 temp0.8 (itemp 不匹配, 真实 logits)", logits, 0.8, EOS, tol_frac=0)
for tag, buf, pp in [("GPU 统计路径", logits, 0.0), ("host 统计路径 (副本)", cp, 0.0), ("全量路径", logits, 1e-30)]:
    t0 = time.time()
    for s in range(200):
        sample(buf, s, 1.0, EOS, pp=pp)
    print(f"ℹ️ {tag}: {(time.time() - t0) / 200 * 1000:.3f} ms/次", flush=True)
print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
