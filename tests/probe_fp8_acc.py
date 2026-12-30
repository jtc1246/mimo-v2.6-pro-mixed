#!/usr/bin/env python3
# 注意力低精度 mma 路径的精度模拟 (真实数据): 引擎真实 q (rope 后) + 真实 Q8_0 KV 缓存,
# 对比 f16(现状)/int8/fp8/int8QK+fp8PV 四条路径 vs f64 参考 (参考含 Q8_0 KV 量化, 即只测 mma 操作数精度)
# 用法 (conda env quant, 要 torch 的 float8): MIMO_CTX=8192 python -u probe_fp8_acc.py
import ctypes
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
from transformers import AutoTokenizer

REPO = os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd")
SCALE = 0.07216878364870322
FULL_LAYERS = [0, 7, 15, 23, 31, 39, 47, 55, 62, 69]
N_CTX = 2048

tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long_text.txt")).read()
ids = tok(text * 6, add_special_tokens=False)["input_ids"][: N_CTX + 16]
assert len(ids) == N_CTX + 16
mimo.init()
mimo._lib.mimo_dbg_qlayer.argtypes = [ctypes.c_int]
mimo._lib.mimo_dbg_q.argtypes = [ctypes.POINTER(ctypes.c_float)]
mimo._lib.mimo_dbg_kvraw.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16)]

mimo.prefill(ids[:N_CTX], want_logits=False)
qs = {}  # L -> (q [128,192] f32, pos)
for i, L in enumerate(FULL_LAYERS):  # 每步捕获一层, teacher-forced 真实 token
    mimo._lib.mimo_dbg_qlayer(L)
    mimo.step(ids[N_CTX + i], want_logits=False)
    q = np.zeros(128 * 192, dtype=np.float32)
    mimo._lib.mimo_dbg_q(q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    qs[L] = (q.reshape(128, 192).astype(np.float64), N_CTX + i)
print("✅ q 捕获完成", flush=True)

def kv_raw(L, n):  # 返回 kq [n,8,192] i8, ksc [n,8,6] f64, vq [n,8,128] i8, vsc [n,8,4] f64
    kq = np.zeros((n, 8, 192), dtype=np.int8)
    vq = np.zeros((n, 8, 128), dtype=np.int8)
    ksc = np.zeros((n, 8, 6), dtype=np.float64)
    vsc = np.zeros((n, 8, 4), dtype=np.float64)
    qb = np.zeros(8 * 192 + 8 * 128, dtype=np.uint8)
    sb = np.zeros(48 + 32, dtype=np.uint16)
    for p in range(n):
        mimo._lib.mimo_dbg_kvraw(L, p, qb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), sb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
        kq[p] = qb[: 8 * 192].view(np.int8).reshape(8, 192)
        vq[p] = qb[8 * 192 :].view(np.int8).reshape(8, 128)
        sc = sb.view(np.float16).astype(np.float64)
        ksc[p] = sc[:48].reshape(8, 6)
        vsc[p] = sc[48:].reshape(8, 4)
    return kq, ksc, vq, vsc

def f16(x):  # f16 RNE 舍入 (模拟 f16 操作数进 tensor core)
    return x.astype(np.float16).astype(np.float64)

def e4m3(x, amax=None):  # fp8 e4m3 舍入, amax 缩放到满量程 (448)
    t = torch.from_numpy(np.ascontiguousarray(x))
    if amax is None:
        return t.to(torch.float8_e4m3fn).to(torch.float64).numpy()
    s = np.maximum(amax, 1e-30) / 448.0
    q8 = (t / torch.from_numpy(s)).to(torch.float8_e4m3fn).to(torch.float64).numpy()
    return q8 * s

def rel_rms(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()) / (np.sqrt((b ** 2).mean()) + 1e-30))

def softmax_rows(S):  # f64 在线等价 softmax
    m = S.max(axis=-1, keepdims=True)
    P = np.exp(S - m)
    return P / P.sum(axis=-1, keepdims=True), P  # (归一化 P, 未归一化 P<=1)

def attn_paths(q128, kq, ksc, vq, vsc, n):
    # 形状: q128 [128,192]; K int8 [n,8,192] + 块 scale [n,8,6]; V int8 [n,8,128] + [n,8,4]
    Kd = kq.astype(np.float64) * np.repeat(ksc, 32, axis=2)  # [n,8,192] 反量化 f64 (精确)
    Vd = vq.astype(np.float64) * np.repeat(vsc, 32, axis=2)  # [n,8,128]
    out = {}
    O_ref = np.zeros((128, 128))
    O_paths = {k: np.zeros((128, 128)) for k in ["f16", "int8", "fp8", "i8qk_fp8pv", "i8qk_f16pv"]}
    S_err = {"f16": [], "int8": [], "fp8": []}
    for h in range(128):
        kvh = h // 16
        qv = q128[h]  # [192]
        K = Kd[:, kvh, :]  # [n,192]
        V = Vd[:, kvh, :]  # [n,128]
        # 参考 (操作数全精度)
        S = (K @ qv) * SCALE  # [n]
        Pn, Pu = softmax_rows(S[None, :])
        O_ref[h] = Pn[0] @ V
        # f16 现状: q/K f16 操作数, P/V f16 操作数
        S2 = (f16(K) @ f16(qv)) * SCALE
        Pn2, Pu2 = softmax_rows(S2[None, :])
        O_paths["f16"][h] = (f16(Pu2[0]) @ f16(V)) / Pu2[0].sum()
        # int8: q 每头行 amax/127; K 原生 int8 + 每 32 块 scale 精确折叠 (mma k32 恰好一块)
        sq = np.abs(qv).max() / 127.0
        qi = np.clip(np.round(qv / sq), -127, 127)
        Si = ((kq[:, kvh, :].reshape(n, 6, 32).astype(np.float64) * qi.reshape(6, 32)[None]).sum(axis=2) * ksc[:, kvh, :]).sum(axis=1) * sq * SCALE
        Pn3, Pu3 = softmax_rows(Si[None, :])
        pi = np.clip(np.round(Pu3[0] * 127.0), 0, 127)  # P<=1, 静态 scale 127
        Oi = ((pi[:, None] * vq[:, kvh, :].astype(np.float64)) * np.repeat(vsc[:, kvh, :], 32, axis=1)).sum(axis=0) / 127.0
        O_paths["int8"][h] = Oi / Pu3[0].sum()  # 分母 = f32 的 L (kernel softmax 侧累加, 不量化)
        # fp8: q 每头行 amax→448, K/V 每 32 块 amax→448, P 静态满量程 (x448)
        qf = e4m3(qv[None, :], np.abs(qv).max(keepdims=True)[None, :])[0]
        Kb = Kd[:, kvh, :].reshape(n, 6, 32)
        Kf = e4m3(Kb, np.abs(Kb).max(axis=2, keepdims=True)).reshape(n, 192)
        S4 = (Kf @ qf) * SCALE
        Pn4, Pu4 = softmax_rows(S4[None, :])
        pf = e4m3(Pu4[0][None, :], np.ones((1, 1)))[0]
        Vb = Vd[:, kvh, :].reshape(n, 4, 32)
        Vf = e4m3(Vb, np.abs(Vb).max(axis=2, keepdims=True)).reshape(n, 128)
        O_paths["fp8"][h] = (pf @ Vf) / Pu4[0].sum()
        # SageAttn2 风格: int8 QK + fp8 PV
        pf2 = e4m3(Pu3[0][None, :], np.ones((1, 1)))[0]
        O_paths["i8qk_fp8pv"][h] = (pf2 @ Vf) / Pu3[0].sum()
        # int8 QK + f16 PV (PV 不动, 只提速 QK)
        O_paths["i8qk_f16pv"][h] = (f16(Pu3[0]) @ f16(V)) / Pu3[0].sum()
        S_err["f16"].append(rel_rms(S2, S)); S_err["int8"].append(rel_rms(Si, S)); S_err["fp8"].append(rel_rms(S4, S))
    for k, O in O_paths.items():
        num = np.sqrt(((O - O_ref) ** 2).mean(axis=1))  # 每头 RMS 误差
        den = np.sqrt((O_ref ** 2).mean(axis=1)) + 1e-30
        rel = num / den
        out[k] = (rel.mean(), rel.max())
    out["S"] = {k: np.mean(v) for k, v in S_err.items()}
    return out

COLS = ["f16", "int8", "fp8", "i8qk_fp8pv", "i8qk_f16pv"]
print(f"{'层':>4} | " + " | ".join(f"{k:>18}" for k in ["f16 现状", "int8", "fp8", "int8QK+fp8PV", "int8QK+f16PV"]))
agg = {k: [] for k in COLS}
sagg = {"f16": [], "int8": [], "fp8": []}
for L in FULL_LAYERS:
    q128, pos = qs[L]
    n = min(pos + 1, N_CTX)  # 用前 n 个 key (全部已在缓存)
    kq, ksc, vq, vsc = kv_raw(L, n)
    r = attn_paths(q128, kq, ksc, vq, vsc, n)
    for k in agg:
        agg[k].append(r[k][0])
    for k in sagg:
        sagg[k].append(r["S"][k])
    print(f"{L:>4} | " + " | ".join(f"均 {r[k][0]:.5f} 峰 {r[k][1]:.5f}" for k in COLS), flush=True)
print("O平均 | " + " | ".join(f"{np.mean(agg[k]):.5f}" for k in COLS))
print("S误差 (logits 前): " + " | ".join(f"{k} {np.mean(sagg[k]):.5f}" for k in sagg))
os._exit(0)
