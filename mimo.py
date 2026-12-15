# libmimo.so 的 ctypes 包装 (里程碑1: decode + dbg 导出)
import ctypes
import os
import numpy as np

N_LAYER = 70
D = 6144
VOCAB = 152576
TOPK = 8

_dir = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(_dir, "src/cmake_build/libmimo.so"))
_lib.mimo_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
_lib.mimo_step.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_lib.mimo_step_dbg.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_lib.mimo_dbg_kvrow.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_lib.mimo_dbg_route.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)]
_lib.mimo_pos.restype = ctypes.c_int

def init(path=None, gpu=0):
    path = path or os.environ.get("MIMO_MODELS", "/mnt/tmp/mimo_int2_final")
    _lib.mimo_init(path.encode(), gpu)

def reset():
    _lib.mimo_reset()

def pos():
    return _lib.mimo_pos()

def step(token, want_logits=True):
    if not want_logits:
        _lib.mimo_step(token, None)
        return None
    out = np.empty(VOCAB, dtype=np.float32)
    _lib.mimo_step(token, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out

def step_dbg(token):  # 返回 [71][6144] f32: 0=embed, 1+L=层 L 之后的残差
    out = np.empty((N_LAYER + 1, D), dtype=np.float32)
    _lib.mimo_step_dbg(token, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out

def step_dbg2(token):  # (resid [71][D], aout [70][D], fout [70][D])
    _lib.mimo_step_dbg2.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_float)] * 3
    r = np.empty((N_LAYER + 1, D), dtype=np.float32)
    a = np.empty((N_LAYER, D), dtype=np.float32)
    f = np.empty((N_LAYER, D), dtype=np.float32)
    fp = ctypes.POINTER(ctypes.c_float)
    _lib.mimo_step_dbg2(token, r.ctypes.data_as(fp), a.ctypes.data_as(fp), f.ctypes.data_as(fp))
    return r, a, f

def setpos(p):  # dbg: 深 ctx 速度测量 (直接跳 pos, KV 为零值)
    _lib.mimo_dbg_setpos.argtypes = [ctypes.c_int]
    _lib.mimo_dbg_setpos(p)

def prefill(tokens, want_logits=True):  # 批量吃进 prompt (chunk<=4096), 返回最后一个 token 的 logits
    _lib.mimo_prefill.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    arr = (ctypes.c_int * len(tokens))(*tokens)
    if not want_logits:
        _lib.mimo_prefill(arr, len(tokens), None)
        return None
    out = np.empty(VOCAB, dtype=np.float32)
    _lib.mimo_prefill(arr, len(tokens), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out

def kvrow(layer, p):  # [2560] f32: K 8头x192 + V 8头x128
    out = np.empty(2560, dtype=np.float32)
    _lib.mimo_dbg_kvrow(layer, p, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out

def route(m):  # 最近 token 层 m+1 的路由: (ids[8], w[8])
    ids = np.empty(TOPK, dtype=np.int32)
    w = np.empty(TOPK, dtype=np.float32)
    _lib.mimo_dbg_route(m, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return ids, w
