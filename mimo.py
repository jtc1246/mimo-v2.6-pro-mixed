# libmimo.so 的 ctypes 包装: dbg 导出 + 生成引擎 (mimo_generate: prefill + decode + 采样在 C++ 后台线程,
# token 写进队列, python 只用 mimo_next 阻塞批量取, 每 token 没有 python 调用; 提前 close (客户端断开) 时 mimo_cancel 取消)
import ctypes
import hashlib
import os
import sys
import time
from array import array
from bisect import bisect_left
import numpy as np

N_LAYER = 70
D = 6144
VOCAB = 152576
TOPK = 8
EOS_IDS = (151643, 151645, 151672) # 官方 generation_config eos: <|endoftext|> <|im_end|> <|mimo_audio_eod|>
THINK, THINK_END = 151667, 151668 # <think> </think>
IM_END = 151645 # <|im_end|> (消息边界 = 缓存点)

_dir = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(_dir, "src/cmake_build/libmimo.so"))
_lib.mimo_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
_lib.mimo_step.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_lib.mimo_step_dbg.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_lib.mimo_dbg_kvrow.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_lib.mimo_dbg_route.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)]
_lib.mimo_pos.restype = ctypes.c_int
_lib.mimo_ctx.restype = ctypes.c_int
_lib.mimo_generate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                               ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64]
_lib.mimo_next.restype = ctypes.c_int
_lib.mimo_next.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.mimo_gen_error.restype = ctypes.c_char_p
_lib.mimo_wasm_out.argtypes = [ctypes.c_int, ctypes.c_void_p]
_lib.mimo_wasm_out.restype = ctypes.c_int64
_lib.mimo_cache_init.argtypes = [ctypes.c_char_p]

CACHE_DIR_VER = "2" # 缓存目录格式版本 (<dir>/version 文件): 2 = SWA 窗口块独立 state.bin; 1 (无 version 文件) = 旧的 kvcache.bin 头部预留区格式。以后每次改动盘上布局必须递增

def init(path=None, gpu=0, cache_dir=None, bits=2):
    # cache_dir: 磁盘前缀缓存目录 (调用方已检查并加锁), None 不启用
    if cache_dir is not None: # 加载权重之前先校验目录格式版本: 不一致直接退出 (新旧格式混用会把旧条目按错误偏移加载成垃圾 KV); 全新目录自动写入版本文件
        vf = os.path.join(cache_dir, "version")
        if os.path.isfile(vf):
            v = open(vf).read().strip()
            if v != CACHE_DIR_VER:
                print(f"❌ 缓存目录 {cache_dir} 格式版本 {v!r} 与当前引擎 {CACHE_DIR_VER!r} 不一致, 不可混用, 请删掉该目录或换一个目录", file=sys.stderr, flush=True)
                os._exit(1)
        elif any(len(x) == 2 and os.path.isdir(os.path.join(cache_dir, x)) and all(c in "0123456789abcdef" for c in x) for x in os.listdir(cache_dir)):
            print(f"❌ 缓存目录 {cache_dir} 已有缓存条目但没有 version 文件 (引入版本号之前的旧格式), 不可混用, 请删掉该目录或换一个目录", file=sys.stderr, flush=True)
            os._exit(1)
        else:
            open(vf, "w").write(CACHE_DIR_VER + "\n")
    path = path or os.environ.get("MIMO_MODELS", "/mnt/tmp/models/v3_mimo_sccn50_final")
    _lib.mimo_init(path.encode(), gpu, bits)
    if cache_dir is not None:
        _lib.mimo_cache_init(cache_dir.encode())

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

def ctx():
    return _lib.mimo_ctx()

def cache_plan(ids, medias=(), skips=()):
    # 磁盘前缀缓存的缓存点: 每个 <|im_end|> 之前 (消息边界; 输出缓存点不含结束 token, 与下一轮 prompt 里的 <|im_end|> 位置正好对齐)
    # 第 i 段 = token [pos[i-1], pos[i]), hash[i] = sha256(段的序列化), key[i] = sha256(hash[0] || ... || hash[i]); 输出点的 key 由 C++ 接上输出 token 算
    # 序列化: token 按 int32 小端; 每个媒体块换成 int32 [-1, token 数] + 内容 sha256 (32 字节) — 占位 token 的 embedding 由媒体内容决定, 同样的 token 序列不同内容必须区分
    # medias: 按出现顺序 [(块起始位置, 块 token 数, 原始字节 sha256 hex)], 块 = 整个媒体块 (结构 + 时间戳 + 占位); 媒体没有自己的缓存点, 与所在的 user 消息同一段
    # skips: 不作为缓存点的 <|im_end|> 位置 (同一轮函数调用的多个 tool 结果块是一个缓存段, 中间的 <|im_end|> 不是点)
    skips = set(skips)
    pos = [j for j in range(len(ids)) if ids[j] == IM_END and j not in skips]
    prev = 0
    for a, k, _ in medias: # 媒体块必须升序不重叠、不跨缓存点 (块内不可能有 <|im_end|>, 这里只是防御校验)
        if a < prev or a + k > len(ids):
            raise ValueError(f"❌ 媒体块区间 [{a}, {a + k}) 不合法")
        if bisect_left(pos, a + k) != bisect_left(pos, a + 1):
            raise ValueError(f"❌ 媒体块区间 [{a}, {a + k}) 跨缓存点")
        prev = a + k
    def ser(s, e):
        out, p = [], s
        for a, k, sha in medias:
            if a >= s and a + k <= e:
                out += [array("i", ids[p:a]).tobytes(), array("i", [-1, k]).tobytes() + bytes.fromhex(sha)]
                p = a + k
        out.append(array("i", ids[p:e]).tobytes())
        return b"".join(out)
    hs, ks, acc, s = [], [], hashlib.sha256(), 0
    for e in pos:
        h = hashlib.sha256(ser(s, e)).digest()
        acc.update(h)
        hs.append(h)
        ks.append(acc.copy().digest())
        s = e
    return (pos, b"".join(hs), b"".join(ks))

def cache_stats(): # 生成结束之后: (命中 token, 输入写入 KV token, 输入写入 state 数, 输出写入 state 数 0或1); 未启用时全 0 (与 qwen 同口径)
    out = (ctypes.c_int * 4)()
    _lib.mimo_cache_stats(out)
    return tuple(out)

def wasm_out(idx, buf): # 自定义采样第 idx 次调用 (0 是 sampler_init, i+1 是第 i 个 token) 的输出 (bytes); buf: 至少 4MB 的 ctypes 缓冲; 该次调用的 token 已经从生成器拿到时一定可用
    n = _lib.mimo_wasm_out(idx, buf)
    return bytes(buf[:n]) if n >= 0 else None

def gen_error(): # 生成结束之后: 自定义采样出错时返回原因字符串, 正常返回 None
    e = _lib.mimo_gen_error()
    return e.decode() if e else None

def generate(prompt_tokens, max_new_tokens, *, think, seed, tools=False, temperature=1.0, top_k=0, top_p=0.95, min_p=0.0, presence_penalty=0.0, mm_pos=None, mm_embd=None, cache=None, wasm=None, wasm_data=None):
    # 生成器: 逐个返回新 token id; 每次调用都是全新对话 (C++ 内部重置, 命中的缓存前缀从盘加载)
    # 采样默认值是 MiMo 官方推荐 (temperature 1.0, top_p 0.95), 其余中性关闭
    # think: 0 正文模式 (不思考 / 正文续写), 1 思考模式从头 (第一个 token 固定 <think>), 2 思考中续写; 结束 token / 思考规则和采样都在 C++ 里
    # tools: 允许函数调用 (思考结束后可采样 <tool_call>, 边界 token 按状态机约束; 块内 XML 是普通文本, 解析在调用方)
    # mm_pos/mm_embd: 媒体占位 token 的绝对位置 (int32 升序) 与 f32 embedding (n, 6144), prefill 时覆盖 embed 查表; C++ 不拷贝, 本生成器持有引用到结束
    # cache: cache_plan 的返回值 (启用磁盘前缀缓存时), None 不用缓存
    # wasm: 自定义采样模块 (wasm_sampler.compile 的结果), None 表示用内置采样 (有 wasm 时采样参数和 seed 都不起作用); wasm_data: 交给 sampler_init 的 custom_data (bytes)
    # 自定义采样出错时生成提前结束, 生成器正常耗尽后用 gen_error() 查原因
    t0 = time.time()
    ids = np.asarray(prompt_tokens, dtype=np.int32)
    mm_n = 0 if mm_pos is None else len(mm_pos)
    if mm_n:
        mm_pos = np.ascontiguousarray(mm_pos, dtype=np.int32)
        mm_embd = np.ascontiguousarray(mm_embd, dtype=np.float32)
        assert mm_embd.shape == (mm_n, D)
    pos, hs, ks = cache if cache is not None and cache[0] else ([], b"", b"")
    cpos = np.asarray(pos, dtype=np.int32) if pos else None
    _lib.mimo_generate(ids.ctypes.data, len(ids), temperature, top_k, top_p, min_p, presence_penalty, seed, think, int(tools), max_new_tokens,
                       mm_pos.ctypes.data if mm_n else None, mm_embd.ctypes.data if mm_n else None, mm_n,
                       len(pos), cpos.ctypes.data if cpos is not None else None, hs, ks,
                       wasm, len(wasm) if wasm else 0, wasm_data, len(wasm_data) if wasm_data else 0)
    buf = (ctypes.c_int * 256)()
    n, t1 = 0, None
    try:
        while True:
            k = _lib.mimo_next(buf, 256)
            if not k:
                break
            if t1 is None:
                t1 = time.time()
                print(f"ℹ️ prefill {len(ids)} tokens + 第一个 token, {t1 - t0:.2f}s", file=sys.stderr, flush=True)
            n += k
            yield from buf[:k]
    finally:
        _lib.mimo_cancel()  # 正常结束时无效果 (标志在下一次 mimo_generate 重置)
        while _lib.mimo_next(buf, 256):  # 排空队列, 之后才能开始下一次生成
            pass
        if t1 is not None:
            print(f"ℹ️ decode {n} tokens, {time.time() - t1:.2f}s, {n / max(time.time() - t1, 1e-9):.2f} tok/s", file=sys.stderr, flush=True)
