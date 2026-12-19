#!/usr/bin/env python3
# OpenAI 兼容 chat completions 服务: 支持 system / 多轮、temperature、seed、enable_thinking、续写 (最后一条是 assistant)、
# 多模态输入 (图片 image_url / 视频 video_url / 音频 input_audio, 只支持 base64 data URL, 只能在 user 消息里; --no-multimodal 整体关闭), 其余参数忽略
# 缓存目录放 输出 token 缓存 + 媒体转换缓存 + 磁盘前缀缓存 (KV 落盘, src/cache.h), 目录规则与 glm/qwen 相同; 不支持: 函数调用 (tools)、自定义采样
# 推理引擎是单序列全局状态 (NPU+CUDA 混合), 请求用全局锁串行处理, 并发请求在 python 排队等待而不报错
# 分词全部用自己的 mimo_tok: 控制 token 只按 id 插入, 正文只按文本分词 (不可能产生控制 token)
import os, sys, json, time, uuid, base64, codecs, fcntl, shlex, random, shutil, sqlite3, hashlib, argparse, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
import mimo
import mimo_tok

SAMPLING = dict(temperature=1.0, top_k=0, top_p=0.95, min_p=0.0, presence_penalty=0.0) # MiMo 官方推荐 (generation_config / README), 客户端只能覆盖 temperature
MM_PADS = (151655, 151656, 151669) # <|image_pad|> <|video_pad|> <|audio_pad|> (媒体块内的占位 token)

G_args = None
G_mm = None # mimo_mm 模块 (开多模态时加载), None 表示 --no-multimodal
G_lock = threading.Lock() # 整个推理串行
G_queue_lock = threading.Lock()
G_waiting = 0
G_cache_dir = None # 缓存目录 (--cache-dir), None 表示不启用
G_cache_lock = None # 缓存目录锁文件的 fd, 进程生命周期内一直持有
G_tokdb = None # 输出 token 缓存 (sqlite3, 在缓存目录里): 文本的 sha256 -> 生成时的 token 序列; 进程内只打开一次, 所有线程共用
G_tokdb_lock = threading.Lock()


class BadRequest(Exception):
    pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def open_tokdb(d): # 输出 token 缓存: 表里每行是 (文本 utf-8 的 sha256, token 序列每个 3 字节小端), 不存类型 (思考和正文各存一行)
    global G_tokdb
    G_tokdb = sqlite3.connect(os.path.join(d, "output_tokens.sqlite3"), check_same_thread=False, isolation_level=None) # autocommit, 各线程用 G_tokdb_lock 串行
    G_tokdb.execute("CREATE TABLE IF NOT EXISTS output_tokens (key BLOB PRIMARY KEY, tokens BLOB NOT NULL) WITHOUT ROWID")


def tokdb_get(text): # 查到返回 token 列表, 否则 None; 没启用缓存时总是 None
    if G_tokdb is None:
        return None
    with G_tokdb_lock:
        r = G_tokdb.execute("SELECT tokens FROM output_tokens WHERE key = ?", (hashlib.sha256(text.encode("utf-8")).digest(),)).fetchone()
    return None if r is None else [int.from_bytes(r[0][i:i + 3], "little") for i in range(0, len(r[0]), 3)]


def tokdb_put(text, ids): # 已有同样的文本就覆盖
    with G_tokdb_lock:
        G_tokdb.execute("INSERT OR REPLACE INTO output_tokens (key, tokens) VALUES (?, ?)", (hashlib.sha256(text.encode("utf-8")).digest(), b"".join(t.to_bytes(3, "little") for t in ids)))


def save_output(dec, p): # 生成结束 (含客户端断开) 时把这次的输出存进输出 token 缓存: 开 thinking 时思考和正文各一行, 否则只有正文
    # 续写时被续的字段存 已提交部分 + 生成部分 拼接的整体 (key 是拼接后的文本, token 是 prompt 里续写段用的 + 生成的), 将来回传完整内容可以逐 token 还原
    if G_tokdb is None:
        return
    r_text, r_ids = dec.reasoning, dec.ids["reasoning_content"]
    c_text, c_ids = dec.content, dec.ids["content"]
    if p["cont"] == "reasoning":
        r_text, r_ids = p["cont_text"] + r_text, p["cont_ids"] + r_ids
    elif p["cont"] == "content":
        c_text, c_ids = p["cont_text"] + c_text, p["cont_ids"] + c_ids
    if dec.thinking:
        tokdb_put(r_text, r_ids)
    tokdb_put(c_text, c_ids)


def media_bytes(s, what): # data URL / 纯 base64 -> 原始字节; 只支持 base64, 不支持 http 链接
    if not isinstance(s, str):
        raise BadRequest(f"{what} 必须是字符串")
    if s.startswith(("http://", "https://")):
        raise BadRequest(f"{what} 只支持 base64 (data URL), 不支持 http 链接")
    b64 = s
    if s.startswith("data:"):
        head, sep, b64 = s.partition(",")
        if not sep or not head.endswith(";base64"):
            raise BadRequest(f"{what} 的 data URL 必须是 data:<类型>;base64,<数据> 形式")
    try:
        return base64.b64decode(b64, validate=True) # 严格解码: 有非 base64 字符直接报错
    except ValueError as e:
        raise BadRequest(f"{what} 的 base64 不合法: {e}")


def media_part(it): # 媒体分段 -> ("m", 块 token 序列, embedding f32 (n, 6144)); 无可配置项 (fps 固定 2, 分辨率档固定 default, 视频有音轨一定带声音)
    ty = it["type"]
    if G_mm is None:
        raise BadRequest(f"本服务已关闭多模态 (--no-multimodal), 不接受 {ty}")
    for k in ("fps", "media_resolution"):
        if k in it:
            raise BadRequest(f"不支持配置 {k} (固定 fps=2 / media_resolution=default)")
    if ty == "image_url":
        u = it.get("image_url")
        kind, s = "image", u.get("url") if isinstance(u, dict) else u
    elif ty == "video_url":
        u = it.get("video_url")
        kind, s = "video", u.get("url") if isinstance(u, dict) else u
    else: # input_audio: data 只支持 base64 / data URL (format 字段忽略, 按内容探测)
        u = it.get("input_audio")
        kind, s = "audio", u.get("data") if isinstance(u, dict) else u
    data = media_bytes(s, ty)
    try:
        ids, embd, key = G_mm.convert(kind, data)
    except G_mm.MediaError as e:
        raise BadRequest(f"{ty} 处理失败: {e}")
    return ("m", ids, embd, key)


def render_content(content, media_ok=False): # 返回片段列表: ("u", 字符串) 正文, ("m", 块 token, embedding) 媒体 (只允许出现在 user 消息)
    if isinstance(content, str):
        return [("u", content)]
    if content is None:
        return []
    if isinstance(content, list):
        parts = []
        for it in content:
            if it.get("type") == "text":
                if not isinstance(it.get("text"), str):
                    raise BadRequest("text 分段必须有字符串 text 字段")
                parts.append(("u", it["text"]))
            elif it.get("type") in ("image_url", "video_url", "input_audio"):
                if not media_ok:
                    raise BadRequest(f"{it['type']} 只能出现在 user 消息里")
                parts.append(media_part(it))
            else:
                raise BadRequest(f"不支持的 content 类型: {it.get('type')} (支持 text / image_url / video_url / input_audio)")
        return parts
    raise BadRequest("Unexpected content type.")


def build_tokens(msgs, enable_thinking, cont=None, cont_out=None, mm_out=None): # 按官方 chat_template.jinja 的结构直接拼 token, 但 assistant 历史按 生成提示 + 模型原样生成的内容 还原 (模板本身也不 strip)
    # 正文只用 mimo_tok.encode 按文本分词 (不可能产生控制 token), 控制 token 由这里按 id 插入; 每段正文先查输出 token 缓存, 查到就直接用生成时的 token 序列
    # cont: 续写 ("content" / "reasoning", build_prompt 算好): 结尾的 assistant 轮不闭合、不加生成提示, 模型从提交的内容往后继续
    # cont_out: 续写时传入 dict, 返回被续字段的文本 (text) 和它在 prompt 里的 token (ids), 结束后与生成部分拼接存回输出 token 缓存
    # mm_out: 传入 dict 时收集媒体注入信息: pos = 各占位 token 在 prompt 里的绝对位置 (升序), embd = 各媒体块的 embedding 列表 (与 pos 顺序对应),
    #         blocks = 各媒体块的 (起始位置, token 数, 内容 sha256 hex) (前缀缓存 cache_plan 用)
    if cont_out is None:
        cont_out = {}
    if mm_out is None:
        mm_out = {}
    mm_out.update(pos=[], embd=[], blocks=[])
    C = mimo_tok.CTL
    IM_S, IM_E, T, TE = C["<|im_start|>"], C["<|im_end|>"], C["<think>"], C["</think>"]
    seq = [] # str: 结构文本, ("u", str): 正文, ("c", str): 续写段, ("m", 块 token, embd): 媒体块, int: 控制 token
    for i, m in enumerate(msgs):
        c = render_content(m["content"], media_ok=m["role"] == "user")
        if m["role"] in ("system", "user"):
            seq += [IM_S, m["role"] + "\n"] + c + [IM_E]
        elif m["role"] == "assistant": # 模板: <|im_start|>assistant\n<think> + reasoning (非字符串按空串) + </think> + content + <|im_end|>
            rc = m.get("reasoning_content")
            if cont is not None and i == len(msgs) - 1: # 续写: 本轮不闭合, 从提交的内容往后继续生成; 被续的字段合并成一个续写段 ("c")
                if cont == "content":
                    cont_out["text"] = "".join(x[1] for x in c) # render_content 已保证全是文本
                    seq += [IM_S, "assistant\n", T, ("u", rc if isinstance(rc, str) else ""), TE, ("c", cont_out["text"])]
                else:
                    cont_out["text"] = rc
                    seq += [IM_S, "assistant\n", T, ("c", rc)]
            else:
                seq += [IM_S, "assistant\n", T, ("u", rc if isinstance(rc, str) else ""), TE] + c + [IM_E]
        else:
            raise BadRequest(f"不支持的消息 role: {m['role']!r} (支持 system / developer / user / assistant; 本服务不支持函数调用, 没有 tool 消息)")
    if cont is None:
        seq += [IM_S, "assistant\n"] + ([] if enable_thinking else [T, TE]) # 生成提示 (与模板一致): 开 thinking 时 <think> 由模型自己生成 (采样状态机保证是第一个 token)
    ids, buf = [], []
    for x in seq + [None]:
        if isinstance(x, str):
            buf.append(x)
            continue
        if isinstance(x, tuple): # 正文: 输出 token 缓存里有就用存下的 token 序列 (之前的文本先单独分词); 没有就和两边的结构文本一起整段分词
            if x[0] == "m": # 媒体块: 预先转换好的整块 token (结构 + 时间戳 + 占位), 占位位置记进 mm_out
                ids += mimo_tok.encode("".join(buf))
                buf = []
                base = len(ids)
                mm_out["pos"] += [base + k for k, t in enumerate(x[1]) if t in MM_PADS]
                mm_out["embd"].append(x[2])
                mm_out["blocks"].append((base, len(x[1]), x[3]))
                ids += x[1]
                continue
            hit = tokdb_get(x[1])
            if x[0] == "c": # 续写段: 一定在开头切开单独分词 (与生成时的边界一致, 缓存里有就用生成时的 token), 记进 cont_out
                cont_out["ids"] = hit if hit is not None else mimo_tok.encode(x[1])
                ids += mimo_tok.encode("".join(buf)) + cont_out["ids"]
                buf = []
                continue
            if hit is None:
                buf.append(x[1])
                continue
            ids += mimo_tok.encode("".join(buf)) + hit
            buf = []
            continue
        ids += mimo_tok.encode("".join(buf)) # 两个控制 token 之间的文本整段分词 (与官方在 added token 处切开后各段分词相同)
        buf = []
        if x is None:
            break
        ids.append(x)
    return ids


def convert_messages(messages): # OpenAI 格式 -> 模板格式; 函数调用不支持 (tool_calls / tool 消息直接报 400)
    out = []
    for m in messages:
        if m.get("tool_calls"):
            raise BadRequest("本服务不支持函数调用 (消息里有 tool_calls)")
        role = "system" if m.get("role") == "developer" else m.get("role")
        msg = {"role": role, "content": m.get("content")}
        if isinstance(m.get("reasoning_content"), str):
            msg["reasoning_content"] = m["reasoning_content"]
        out.append(msg)
    return out


def lock_holder(path): # 从 /proc/locks 按 inode 找持有 flock 的进程, 返回 "pid N, 命令 ..." 或找不到的说明
    st = os.stat(path)
    dev = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    pids = [l.split()[4] for l in open("/proc/locks") if " FLOCK " in l and l.split()[5] == dev] # 格式: 序号: FLOCK ADVISORY WRITE pid 主:次:inode 起 止
    if not pids:
        return "在 /proc/locks 里找不到持有者"
    out = []
    for pid in pids:
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            out.append(f"pid {pid}, 命令 {shlex.join(x.decode(errors='replace') for x in cmd if x)}")
        except OSError:
            out.append(f"pid {pid} (找不到该进程, 可能在其他 pid 命名空间)")
    return "; ".join(out)


def open_cache_dir(d): # 缓存目录: 必须是 (不存在且上级存在) / 空目录 / 有 cache.lock (空文件, 只用来 flock) 的目录之一, 否则退出; 加文件锁, 已被占用时打印占用者并退出
    global G_cache_lock
    d = os.path.abspath(d)
    lock = os.path.join(d, "cache.lock")
    if not os.path.exists(d):
        if not os.path.isdir(os.path.dirname(d)):
            log(f"❌ 缓存目录 {d} 的上级目录不存在")
            os._exit(1)
        os.mkdir(d)
    elif not os.path.isdir(d) or (os.listdir(d) and not os.path.isfile(lock)):
        log(f"❌ 缓存目录 {d} 不是空目录, 也没有 cache.lock, 不是本程序的缓存目录, 拒绝使用")
        os._exit(1)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"❌ 缓存目录 {d} 已被其他进程占用: {lock_holder(lock)}")
        os._exit(1)
    G_cache_lock = fd
    shutil.rmtree(os.path.join(d, "tmp"), ignore_errors=True) # 上次进程没写完的临时文件
    os.mkdir(os.path.join(d, "tmp"))
    return d


def thinking_options(body): # 返回 enable_thinking; MiMo 没有 reasoning_effort, 只接受 none / minimal (当作关闭思考)
    ctk = body.get("chat_template_kwargs") or {}
    enable = body.get("enable_thinking", ctk.get("enable_thinking", True))
    effort = body.get("reasoning_effort", ctk.get("reasoning_effort"))
    if effort in ("none", "minimal"):
        enable = False
    elif effort is not None:
        raise BadRequest(f"本模型没有 reasoning_effort: {effort!r} (只接受 none / minimal 表示关闭思考, 开关用 enable_thinking)")
    if not isinstance(enable, bool):
        raise BadRequest("enable_thinking 必须是 true / false")
    return enable


def build_prompt(body): # 锁外执行: 解析消息、拼 token (build_tokens)
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages 不能为空")
    if body.get("tools"):
        raise BadRequest("本服务不支持函数调用 (tools)")
    if body.get("sampler_cpp") is not None or body.get("sample_options") is not None:
        raise BadRequest("本服务不支持自定义采样 (sampler_cpp / sample_options)")
    msgs = convert_messages(messages)
    enable_thinking = thinking_options(body)
    cont = None # 续写: 最后一条是 assistant 就一定是续写, 有 content (含空串) 从正文继续, 否则有 reasoning_content (含空串) 在思考内继续; 此时 enable_thinking 被忽略 (全貌由提交内容确定)
    if msgs[-1]["role"] == "assistant":
        if msgs[-1]["content"] is not None:
            cont = "content"
        elif "reasoning_content" in msgs[-1]:
            cont = "reasoning"
        else:
            raise BadRequest("最后一条 assistant 消息没有 content 也没有 reasoning_content, 无法续写")
        enable_thinking = cont == "reasoning" # is_thinking: 正文续写已过思考, 思考内续写从思考中继续
    cont_out, mm_out = {}, {}
    ids = build_tokens(msgs, enable_thinking, cont, cont_out, mm_out)
    temp = body.get("temperature")
    sp = dict(SAMPLING)
    if temp is not None:
        if not isinstance(temp, (int, float)) or temp < 0:
            raise BadRequest("temperature 必须是非负数")
        sp["temperature"] = float(temp)
    seed = body.get("seed")
    if seed is not None and not isinstance(seed, int):
        raise BadRequest("seed 必须是整数")
    so = body.get("stream_options")
    think = 2 if cont == "reasoning" else (1 if cont is None and enable_thinking else 0) # C++ 的思考状态机初值
    mm_pos, mm_embd = None, None
    if mm_out["pos"]:
        mm_pos = np.asarray(mm_out["pos"], dtype=np.int32)
        mm_embd = np.concatenate(mm_out["embd"]).astype(np.float32, copy=False) # (占位数, 6144), 与 pos 一一对应
    cache = mimo.cache_plan(ids, mm_out["blocks"]) if G_cache_dir is not None else None # 磁盘前缀缓存的缓存点 (消息边界, 媒体块用内容 sha256)
    return {"ids": ids, "thinking": enable_thinking, "think": think, "cont": cont, "cont_text": cont_out.get("text", ""), "cont_ids": cont_out.get("ids", []),
            "mm_pos": mm_pos, "mm_embd": mm_embd, "n_media": len(mm_out["embd"]), "cache": cache,
            "sampling": sp, "seed": seed, "include_usage": bool(isinstance(so, dict) and so.get("include_usage"))}


def make_usage(p, n_out): # OpenAI 格式的 usage (生成结束后调用); cached_tokens 用 OpenAI 的名字, 其余是前缀缓存统计
    hit, w_in, w_out = mimo.cache_stats() if p["cache"] is not None else (0, 0, 0)
    n_in = len(p["ids"])
    return {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out,
            "prompt_tokens_details": {"cached_tokens": hit, "uncached_tokens": n_in - hit, "cache_written_tokens": w_in},
            "completion_tokens_details": {"cache_written_tokens": w_out}}


def generate_tokens(p): # 生成器, 逐个返回 token id; 锁内执行; 生成在 C++ 后台线程, 客户端断开时经 generator close 取消
    if len(p["ids"]) >= mimo.ctx():
        raise BadRequest(f"prompt 长度 {len(p['ids'])} 超出上下文 {mimo.ctx()}")
    g = mimo.generate(p["ids"], mimo.ctx() - len(p["ids"]), think=p["think"], seed=(p["seed"] if p["seed"] is not None else random.getrandbits(63)),
                      mm_pos=p["mm_pos"], mm_embd=p["mm_embd"], cache=p["cache"], **p["sampling"])
    try:
        yield from g
    finally:
        g.close() # 取消并排空, 返回时生成已完全结束


class Decoder: # 增量解码 (按字节, 标准库 utf-8 增量解码器), 遇到 </think> 切换到正文; 文本原样, 不去掉任何字符
    def __init__(self, thinking):
        self.thinking = thinking
        self.in_reasoning = thinking
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace") # 多字节字符不完整时暂缓, 非法字节换成 U+FFFD (与 HF 解码相同)
        self.reasoning = ""
        self.content = ""
        self.ids = {"reasoning_content": [], "content": []} # 每个字段生成的 token (不含 <think> / </think> 和停止 token), 存进输出 token 缓存

    def add(self, field, new):
        if field == "reasoning_content":
            self.reasoning += new
        else:
            self.content += new
        return field, new

    def push(self, tok): # 返回 (字段名, 新增文本): 每个 token 都返回一次, 没有新增文本 (<think>、</think>、停止 token、字符还不完整) 时是空串
        field = "reasoning_content" if self.in_reasoning else "content"
        if tok == mimo.THINK: # 思考模式第一个 token (采样状态机保证), 结构 token 不进文本
            return field, ""
        if tok in mimo.EOS_IDS or (self.in_reasoning and tok == mimo.THINK_END): # 停止 token / </think> 本身不进文本, 之前还不完整的字节吐出来 (U+FFFD), 不丢
            new = self.dec.decode(b"", final=True)
            self.dec.reset()
            self.in_reasoning = self.in_reasoning and tok != mimo.THINK_END
            return self.add(field, new)
        self.ids[field].append(tok)
        return self.add(field, self.dec.decode(mimo_tok.token_bytes(tok)))

    def finish(self): # 输出没有以停止 token 结束 (长度上限) 时, 剩下不完整的字节; 返回 (字段名, 文本)
        return self.add("reasoning_content" if self.in_reasoning else "content", self.dec.decode(b"", final=True))


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True # 流式每 token 一个小包; 预防远程访问时 Nagle 与延迟 ACK 互锁

    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, code, msg):
        self.send_json(code, {"error": {"message": msg, "type": "invalid_request_error" if code == 400 else "server_error"}})

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self.send_json(200, {"object": "list", "data": [{"id": G_args.model_name, "object": "model", "created": int(time.time()), "owned_by": "local"}]})
            return
        if self.path.rstrip("/") == "/health":
            self.send_json(200, {"status": "ok"})
            return
        self.send_error_json(404, f"未知路径 {self.path}")

    def do_POST(self):
        global G_waiting
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self.send_error_json(404, f"未知路径 {self.path}")
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            p = build_prompt(body)
        except (BadRequest, json.JSONDecodeError) as e:
            self.send_error_json(400, str(e))
            return
        except Exception as e:
            log(f"❌ 预处理失败: {e!r}")
            self.send_error_json(400, f"请求处理失败: {e}")
            return
        stream = bool(body.get("stream"))
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        with G_queue_lock:
            G_waiting += 1
            ahead = G_waiting - 1
        if ahead > 0:
            log(f"⏳ {rid[-8:]} 排队等待, 前面 {ahead} 个请求")
        if stream: # 先回响应头, 客户端排队期间也不会超时报错
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
        try:
            with G_lock:
                log(f"ℹ️ {rid[-8:]} 开始: prompt {len(p['ids'])} tokens, thinking={p['thinking']}{', 续写 ' + p['cont'] if p['cont'] else ''}{f', 媒体 {p['n_media']} 个 ({len(p['mm_pos'])} 占位)' if p['n_media'] else ''}, {p['sampling']}, seed={p['seed']}")
                if stream:
                    self.handle_stream(p, rid)
                else:
                    self.handle_normal(p, rid)
        except BadRequest as e:
            if stream:
                self.write_sse({"error": {"message": str(e), "type": "invalid_request_error"}})
            else:
                self.send_error_json(400, str(e))
        except (BrokenPipeError, ConnectionResetError):
            log(f"⚠️ {rid[-8:]} 客户端断开, 停止生成")
        except Exception as e:
            log(f"❌ {rid[-8:]} 推理失败: {e!r}")
            if not stream:
                self.send_error_json(500, f"推理失败: {e}")
        finally:
            with G_queue_lock:
                G_waiting -= 1

    def write_sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()

    def handle_normal(self, p, rid):
        dec = Decoder(p["thinking"])
        n_out, last = 0, None
        for tok in generate_tokens(p):
            n_out += 1
            last = tok
            dec.push(tok)
        dec.finish()
        save_output(dec, p)
        msg = {"role": "assistant", "content": dec.content}
        if p["thinking"]:
            msg["reasoning_content"] = dec.reasoning
        self.send_json(200, {
            "id": rid, "object": "chat.completion", "created": int(time.time()), "model": G_args.model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop" if last in mimo.EOS_IDS else "length"}],
            "usage": make_usage(p, n_out),
        })

    def handle_stream(self, p, rid):
        base = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": G_args.model_name}
        self.write_sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        dec = Decoder(p["thinking"])
        last, n_out = None, 0
        gen = generate_tokens(p)
        try:
            for tok in gen: # 每个输出 token (含停止 token) 发一次, 没有新增文本时发空串
                last = tok
                n_out += 1
                field, new = dec.push(tok)
                self.write_sse({**base, "choices": [{"index": 0, "delta": {field: new}, "finish_reason": None}]})
        finally:
            gen.close() # 客户端断开时也会走到这里, 结束生成并释放锁
            field, rest = dec.finish()
            save_output(dec, p) # 客户端断开时也存 (客户端可能保留了已收到的部分)
        fin = {**base, "choices": [{"index": 0, "delta": {field: rest}, "finish_reason": "stop" if last in mimo.EOS_IDS else "length"}]} # rest: 截断时剩下的不完整字节 (U+FFFD), 一般为空串
        if p["include_usage"]: # OpenAI: stream_options.include_usage 时在 [DONE] 前单独发一个 choices 为空、带 usage 的 chunk
            self.write_sse(fin)
            self.write_sse({**base, "choices": [], "usage": make_usage(p, n_out)})
        else: # 没要求时附在最后一个 chunk 上 (不会让只读 choices[0] 的客户端出错)
            self.write_sse({**fin, "usage": make_usage(p, n_out)})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    global G_args, G_cache_dir, G_mm
    p = argparse.ArgumentParser(description="MiMo V2.6 Pro OpenAI 兼容服务 (NPU+CUDA 混合推理引擎)")
    p.add_argument("--model-dir", default=os.environ.get("MIMO_MODELS", "/mnt/tmp/mimo_int2_final"), help="引擎权重目录 (mimo_int2_aff_v1 checkpoint)")
    p.add_argument("--hf-dir", default=os.environ.get("MIMO_DIR", "/mnt/tmp/mimo_v26_pro_mopd"), help="官方 HF 仓库目录 (tokenizer + modeling + 多模态塔权重)")
    p.add_argument("--tokenizer", default=None, help="tokenizer.json 路径, 默认 <hf-dir>/tokenizer.json")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000, help="0 表示由系统自动分配, 实际端口见启动完成的日志")
    p.add_argument("--gpu", type=int, default=0, help="CUDA GPU 编号 (引擎与多模态塔同卡)")
    p.add_argument("--ctx", type=int, default=None, help="最大上下文 (prompt + 输出), 默认用引擎默认值 (MIMO_CTX 环境变量, 1048576)")
    p.add_argument("--model-name", default="mimo-v2.6-pro", help="对外返回的模型名; 请求里的 model 不校验")
    p.add_argument("--cache-dir", default=None, help="缓存目录, 不指定则不启用: 输出 token 缓存 (sqlite) + 媒体转换缓存 (media/) + 磁盘前缀缓存 (KV 落盘)")
    p.add_argument("--no-multimodal", action="store_true", help="整体关闭多模态 (图片/视频/音频): 塔权重不加载, 请求带媒体直接 400")
    G_args = p.parse_args()
    if G_args.tokenizer is None:
        G_args.tokenizer = os.path.join(G_args.hf_dir, "tokenizer.json")
    if G_args.ctx is not None:
        os.environ["MIMO_CTX"] = str(G_args.ctx)
    t0 = time.time()
    if G_args.cache_dir is not None:
        G_cache_dir = open_cache_dir(G_args.cache_dir)
        open_tokdb(G_cache_dir)
        log(f"ℹ️ 缓存目录 {G_cache_dir} (输出 token 缓存 + 媒体转换缓存 + 磁盘前缀缓存)")
    mimo_tok.load(G_args.tokenizer)
    mimo.init(G_args.model_dir, G_args.gpu, cache_dir=G_cache_dir)
    if not G_args.no_multimodal: # 引擎之后加载 (引擎显存固定分配; 这里加载塔权重显存不够就让 torch 报错退出)
        import mimo_mm
        tmp = os.path.join(G_cache_dir, "tmp") if G_cache_dir else "/dev/shm/mimo_media_tmp" # 解码临时文件 (用完即删)
        mimo_mm.load(G_args.hf_dir, os.path.join(G_args.hf_dir, "audio_tokenizer"), G_args.gpu, G_cache_dir, tmp)
        G_mm = mimo_mm
    server = ThreadingHTTPServer((G_args.host, G_args.port), Handler)
    server.daemon_threads = True
    log(f"✅ 全部加载完成 ({time.time() - t0:.1f}s), 模型 {G_args.model_name}, 上下文 {mimo.ctx()}, 服务已启动 http://{G_args.host}:{server.server_address[1]}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("⚠️ 收到中断, 退出")
        os._exit(0)


if __name__ == "__main__":
    main()
