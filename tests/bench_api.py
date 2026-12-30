#!/usr/bin/env python3
# 真实 API 路径压测 (只用标准库, 不改服务端代码), 与 glm5.3-mixed/tests/bench_api.py 同一套方法:
# 1) prefill: 一个请求 — 消息链每条 user 消息块恰好 1024 token (<|im_start|> + "user\n"+正文 1022 + <|im_end|>), 缓存点在每个 <|im_end|> 处,
#    即每个缓存点间隔恰好 1024 (位置 1023 + 1024k, 无固定前缀); 监视线程高频扫缓存目录, 记录每个点目录 / metadata.txt 出现时刻 (引擎每过一个 chunk 对 8192 token 交出已算完的点)。
# 2) decode: 收满目标数量后客户端断开; 问题设计为连续写整数 (不会提前结束)。采样用服务默认 (thinking 默认开), 只传 seed
import os, sys, json, time, argparse, threading, urllib.parse, http.client
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mimo_tok

PADS = ("", "的", "7 ", "的7 ", "7 7 ", "的7 7 ", "7 7 7 ", "的7 7 7 ")  # 放 content 最前的微调填充, 逐个试到恰好相等
p = argparse.ArgumentParser()
p.add_argument("--base", default="http://127.0.0.1:8002/v1")
p.add_argument("--tokenizer", default=os.path.join(os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd"), "tokenizer.json"))
p.add_argument("--cache-dir", default=None, help="服务端的缓存目录 (监视用, 必须与服务端一致; bigpf 阶段必填)")
p.add_argument("--kmax", type=int, default=16, help="消息链条数 (每条 1024 token)")
p.add_argument("--phase", default="bigpf", choices=["sanity", "bigpf", "decode", "ttft"])
p.add_argument("--ttft-list", default="960,4000", help="首 token 延迟测试的输入总 token 数 (含生成提示 3 token), 逗号分隔")
p.add_argument("--take", type=int, default=4, help="bigpf 阶段 prefill 后收多少个 token 再断开")
p.add_argument("--decode-list", default="64:64", help="decode 组合, 逗号分隔的 ctx:n (ctx 为消息块 token 数, 不含生成提示)")
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "mimo_api_curve.json"))
p.add_argument("--msgs-cache", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "mimo_api_msgs.json"), help="消息链构造结果缓存 (从中间测时必须复用同一链)")
args = p.parse_args()
if args.phase == "bigpf" and args.cache_dir is None:
    p.error("bigpf 阶段需要 --cache-dir (与服务端相同)")
os.makedirs(os.path.dirname(args.out), exist_ok=True)
os.makedirs(os.path.dirname(args.msgs_cache), exist_ok=True)
mimo_tok.load(args.tokenizer)
U = urllib.parse.urlparse(args.base)


def head0(start):
    return f"请把从{start}到9000000的所有整数依次写出来, 用空格分隔, 禁止省略, 禁止使用省略号, 禁止输出数字以外的内容, 无论如何都绝对不能停下来、不能结束回答, 现在从下面接着写: "


HEADC = "继续把剩下的整数全部写出来, 一直到9000000, 禁止省略, 禁止使用省略号, 禁止输出数字以外的内容, 无论如何都绝对不能停下来、不能结束回答, 接着写: "


def enc_block(content):  # user 消息块的正文编码长度 (服务端整段分词 "user\n"+content)
    return len(mimo_tok.encode("user\n" + content))


def fit_nums(head, nums, nxt, need):  # 调整 nums 使 enc_block(pad+head+数字串) == need (块 = im_start + 这部分 + im_end)
    if enc_block(head) > need - 2:
        raise RuntimeError(f"❌ 指令本身太长, 塞不进 need={need}")
    while enc_block(head + " ".join(nums)) < need:  # 64 个一批追加
        nums += [str(nxt + i) for i in range(64)]
        nxt += 64
    while enc_block(head + " ".join(nums)) > need:  # 逐个去掉
        nums.pop()
    for _ in range(6):  # 填充试不出就再去掉一个数字换个差值重试
        for pad in PADS:
            s = pad + head + " ".join(nums)
            if enc_block(s) == need:
                return s
        if not nums:
            break
        nums.pop()
    raise RuntimeError(f"❌ 凑不出 need={need} 的消息")


def build_chain(count):  # 从 1 连续数数切成 count 条消息, 每条消息块恰好 1024 token (enc_block = 1022); 结果存盘复用
    if os.path.isfile(args.msgs_cache):
        c = json.load(open(args.msgs_cache))
        if len(c) >= count:
            return c[:count]
    msgs, num = [], 1
    for k in range(count):
        s = fit_nums(head0(1) if k == 0 else HEADC, [], num, 1022)
        num = int(s.rsplit(" ", 1)[1]) + 1
        msgs.append(s)
        if (k + 1) % 80 == 0:
            print(f"ℹ️ 消息链构造 {k + 1}/{count} (数到 {num})", file=sys.stderr, flush=True)
    json.dump(msgs, open(args.msgs_cache, "w"), ensure_ascii=False)
    return msgs


def watcher(stop_evt, events):  # 高频扫缓存目录, 记录每个缓存点目录 / metadata.txt 出现的时刻
    seen_d, seen_m = set(), set()
    while not stop_evt.is_set():
        try:
            for a in os.scandir(args.cache_dir):
                if not a.is_dir() or a.name in ("tmp", "wasm", "media"):
                    continue
                for b in os.scandir(a.path):
                    if not b.is_dir():
                        continue
                    for c in os.scandir(b.path):
                        rel = f"{a.name}/{b.name}/{c.name}"
                        if rel not in seen_d:
                            seen_d.add(rel)
                            events.append([time.perf_counter(), "dir", rel])
                        if rel not in seen_m and os.path.isfile(os.path.join(c.path, "metadata.txt")):
                            seen_m.add(rel)
                            events.append([time.perf_counter(), "meta", rel])
        except FileNotFoundError:
            pass
        time.sleep(0.002)


def stream_request(contents, n_take, seed=0):  # 发流式请求, 收 n_take 个 token 后断开; 返回计时字典
    body = {"messages": [{"role": "user", "content": c} for c in contents], "stream": True, "seed": seed}
    r = {"t_start": time.perf_counter(), "times": [], "early_stop": False}
    conn = http.client.HTTPConnection(U.hostname, U.port, timeout=14400)  # 超长 prefill 期间 role chunk 之后长时间无数据, 超时要放大
    conn.request("POST", U.path + "/chat/completions", json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    r["t_hdr"] = time.perf_counter()
    if resp.status != 200:
        raise RuntimeError(f"❌ HTTP {resp.status}: {resp.read()[:300]}")
    first = True
    while len(r["times"]) < n_take:
        line = resp.readline()
        if not line:
            raise RuntimeError("❌ 连接在收满之前被服务端关闭")
        if not line.startswith(b"data: "):
            continue
        if line[6:].startswith(b"[DONE]"):
            r["early_stop"] = True
            break
        obj = json.loads(line[6:])
        if not obj.get("choices"):
            continue
        if first:  # 第一个 data 事件是 role chunk
            first, r["t_role"] = False, time.perf_counter()
            continue
        if obj["choices"][0].get("finish_reason") is not None:
            r["early_stop"] = True
            break
        r["times"].append(time.perf_counter())
    conn.close()
    return r


def ttft_request(contents, seed=0, hold=0.3):  # 请求体大头先发, 留最后 1 字节; 发出最后 1 字节时开始计时, 到收到第一个输出 token
    body = json.dumps({"messages": [{"role": "user", "content": c} for c in contents], "stream": True, "seed": seed}, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection(U.hostname, U.port, timeout=14400)
    conn.putrequest("POST", U.path + "/chat/completions")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(len(body)))
    conn.endheaders()
    conn.send(body[:-1])
    time.sleep(hold)  # 等大头稳定到达服务端缓冲
    t0 = time.perf_counter()
    conn.send(body[-1:])
    resp = conn.getresponse()
    r = {"t_hdr": time.perf_counter() - t0, "t_role": None, "t_first": None}
    first = True
    while r["t_first"] is None:
        line = resp.readline()
        if not line or line.startswith(b"data: [DONE]"):
            break
        if not line.startswith(b"data: "):
            continue
        obj = json.loads(line[6:])
        if not obj.get("choices"):
            continue
        if first:
            first, r["t_role"] = False, time.perf_counter() - t0
            continue
        r["t_first"] = time.perf_counter() - t0
    conn.close()
    return r


def show(tag, r, n_out):
    got = len(r["times"])
    sp = (got - 1) / (r["times"][-1] - r["times"][0]) if got > 1 else 0.0
    print(f"{'⚠️' if r['early_stop'] else 'ℹ️'} {tag}: 目标 {n_out} 实收 {got}{' (提前结束)' if r['early_stop'] else ''}, role→首token {r['times'][0] - r['t_role']:.3f}s, decode {sp:.2f} tok/s", file=sys.stderr, flush=True)


res = {"chunk": 1024, "kmax": args.kmax, "watch": [], "decode": []}
if args.phase == "sanity":
    r = stream_request([fit_nums("把从1往后的整数一个一个全部写出来, 禁止省略, 绝对不要停下来: ", [], 1, 80)], 8)
    show("sanity", r, 8)
    sys.exit(0)
if args.phase == "bigpf":
    chain = build_chain(args.kmax)
    stop_evt = threading.Event()
    th = threading.Thread(target=watcher, args=(stop_evt, res["watch"]), daemon=True)
    th.start()
    r = stream_request(chain, args.take)
    res["decode"].append({"ctx_msgs": args.kmax * 1024, "n": args.take, "got": len(r["times"]), **r})
    show(f"大请求 prefill {args.kmax}x1024", r, args.take)
    time.sleep(1.0)  # 等取消后的输出点落盘也记进来
    stop_evt.set()
    th.join()
    print(f"ℹ️ 缓存点文件事件 {len(res['watch'])} 条", file=sys.stderr, flush=True)
def run_until_full(tag, ctx, n_out, make_contents):  # 提前结束就换 seed 重试 (最多 4 次), 全部尝试都存 JSON
    for att in range(4):
        r = stream_request(make_contents(att), n_out, seed=att)
        res["decode"].append({"ctx_tokens": ctx, "n": n_out, "got": len(r["times"]), "attempt": att, "seed": att, **r})
        show(f"{tag} (尝试 {att}, seed={att})", r, n_out)
        if not r["early_stop"]:
            return
    print(f"❌ {tag}: 4 个 seed 都提前结束", file=sys.stderr, flush=True)


if args.phase == "decode":
    chain = build_chain(args.kmax)  # >=1024 且对齐的 ctx 用链前缀 (靠磁盘缓存命中还原上下文), 其余用独立小消息现场 prefill
    for item in args.decode_list.split(","):
        ctx, n = (int(x) for x in item.split(":"))
        if ctx >= 1024 and ctx % 1024 == 0:
            run_until_full(f"decode @ctx {ctx}", ctx, n, lambda att, j=ctx // 1024: chain[:j])
        else:
            def mk(att, c=ctx):  # 小 ctx 用短指令, 每次尝试换起始数字
                s = 2000000 + c + att * 37
                return [fit_nums(f"把从{s}往后的整数一个一个全部写出来, 禁止省略, 无论如何绝对不要停下来: ", [], s, c - 2)]
            run_until_full(f"decode @ctx {ctx}", ctx, n, mk)
if args.phase == "ttft":
    for item in args.ttft_list.split(","):
        total = int(item)
        for rep in range(3):
            s = 3000000 + total * 10 + rep  # 每次换起始数字, 不命中缓存
            c = fit_nums(head0(s), [], s, total - 5)  # 总数 = 块 (2 + enc) + 生成提示 3
            r = ttft_request([c])
            res.setdefault("ttft", []).append({"total": total, "rep": rep, **r})
            print(f"ℹ️ 首token延迟 @输入 {total} (第{rep}次): 头 {r['t_hdr']:.3f}s, role {r['t_role']:.3f}s, 首token {r['t_first']:.3f}s", file=sys.stderr, flush=True)
json.dump(res, open(args.out, "w"), ensure_ascii=False)
print(f"✅ 原始计时已写入 {args.out}", file=sys.stderr, flush=True)
