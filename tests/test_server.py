#!/usr/bin/env python3
# OpenAI 兼容服务的端到端测试 (标准库 urllib), 需要先启动 server.py
import sys, json, time, argparse, threading, urllib.request, urllib.error

G_base = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def post(body, stream=False):
    req = urllib.request.Request(G_base + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=3600)
    if not stream:
        return json.load(resp)
    reasoning, content, finish, usage, calls = "", "", None, None, None
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ch = json.loads(line[6:])
        usage = ch.get("usage") or usage
        if ch.get("choices"):
            reasoning += ch["choices"][0]["delta"].get("reasoning_content", "")
            content += ch["choices"][0]["delta"].get("content", "")
            calls = ch["choices"][0]["delta"].get("tool_calls") or calls
            finish = ch["choices"][0].get("finish_reason") or finish
    return {"reasoning": reasoning, "content": content, "finish": finish, "usage": usage, "tool_calls": calls}


def main():
    global G_base
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8000/v1")
    args = p.parse_args()
    G_base = args.base
    fails = 0
    log(f"ℹ️ models: {json.load(urllib.request.urlopen(G_base + '/models'))}")
    r = post({"messages": [{"role": "system", "content": "你是一个只用一句话回答的助手。"}, {"role": "user", "content": "1+1等于几?"}], "temperature": 0})
    m = r["choices"][0]["message"]
    ok = "reasoning_content" in m and r["choices"][0]["finish_reason"] == "stop" and m["content"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [system + 思考 + 非流式] reasoning={m.get('reasoning_content', '')[:60]!r} content={m['content'][:80]!r} finish={r['choices'][0]['finish_reason']} usage={r['usage']}")
    r = post({"messages": [{"role": "user", "content": "2+3等于几? 只回答数字。"}], "stream": True, "stream_options": {"include_usage": True}}, stream=True)
    ok = r["finish"] == "stop" and r["usage"] is not None and r["content"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [思考 + 流式 + usage] reasoning={r['reasoning'][:60]!r} content={r['content'][:80]!r} finish={r['finish']} usage={r['usage']}")
    r = post({"messages": [{"role": "user", "content": "只说一个词: 苹果的英文。"}], "enable_thinking": False, "temperature": 0})
    m = r["choices"][0]["message"]
    ok = "reasoning_content" not in m and m["content"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [关闭思考] {m['content']!r}")
    body = {"messages": [{"role": "user", "content": "随便说一个水果的名字, 只说名字。"}], "enable_thinking": False, "temperature": 1.3, "seed": 1234}
    a, b = post(body), post(body)
    ok = a["choices"][0]["message"] == b["choices"][0]["message"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [seed 一致性] {a['choices'][0]['message']['content']!r} vs {b['choices'][0]['message']['content']!r}")
    body = {"messages": [{"role": "user", "content": "我心里想了一个数字 37, 记住它。只回答好的。"}], "temperature": 0}
    m1 = post(body)["choices"][0]["message"]
    msgs = [body["messages"][0],
            {"role": "assistant", "content": m1["content"], "reasoning_content": m1.get("reasoning_content", "")},
            {"role": "user", "content": "我刚才想的数字是多少? 只回答数字。"}]
    r2 = post({"messages": msgs, "temperature": 0})
    c = r2["choices"][0]["message"]["content"]
    ok = "37" in c
    fails += not ok
    log(f"{'✅' if ok else '❌'} [多轮还原 (tokdb)] {c!r} usage={r2['usage']}")
    # 续写: 正文开头给定, 模型接着写
    r3 = post({"messages": [{"role": "user", "content": "用一句话介绍太阳。"}, {"role": "assistant", "reasoning_content": "", "content": "太阳是"}], "temperature": 0})
    m3 = r3["choices"][0]["message"]
    ok = "reasoning_content" not in m3 and m3["content"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [正文续写] 续='太阳是' -> {m3['content'][:80]!r}")
    # 思考内续写
    r4 = post({"messages": [{"role": "user", "content": "9 的平方是多少? 只回答数字。"}, {"role": "assistant", "reasoning_content": "用户问 9 的平方, "}], "temperature": 0})
    m4 = r4["choices"][0]["message"]
    ok = "reasoning_content" in m4 and m4["content"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [思考内续写] reasoning+={m4.get('reasoning_content', '')[:60]!r} content={m4['content'][:40]!r}")
    # 函数调用端到端: 发起调用 -> 回传结果 -> 第二轮用结果回答; 多轮原样回传 (raw_token_ids 层精确重建)
    WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "查询一个城市当前的天气", "parameters": {
        "type": "object", "properties": {"city": {"type": "string", "description": "城市名"}}, "required": ["city"]}}}
    uq = {"role": "user", "content": "北京现在天气怎么样? 请用工具查。"}
    r5 = post({"messages": [uq], "tools": [WEATHER], "temperature": 0})
    m5 = r5["choices"][0]["message"]
    calls = m5.get("tool_calls") or []
    args5 = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    ok = r5["choices"][0]["finish_reason"] == "tool_calls" and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "北京" in str(args5.get("city", "")) and "parse_error" not in calls[0]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [发起调用] finish={r5['choices'][0]['finish_reason']} calls={[(c['function']['name'], c['function']['arguments']) for c in calls]}")
    msgs5 = [uq, m5, {"role": "tool", "tool_call_id": calls[0]["id"] if calls else "x", "content": "晴, 气温 3 度, 西北风"}] # m5 原样回传 (raw_token_ids 层逐 token 还原)
    r6 = post({"messages": msgs5, "tools": [WEATHER], "temperature": 0})
    m6 = r6["choices"][0]["message"]
    ok = r6["choices"][0]["finish_reason"] == "stop" and not m6.get("tool_calls") and ("3" in m6["content"] or "晴" in m6["content"])
    fails += not ok
    log(f"{'✅' if ok else '❌'} [结果回传后回答] {m6['content'][:80]!r}")
    r7 = post({"messages": [uq], "tools": [WEATHER], "temperature": 0, "stream": True}, stream=True)
    ok = r7["finish"] == "tool_calls" and r7["tool_calls"] and r7["tool_calls"][0]["function"]["name"] == "get_weather"
    fails += not ok
    log(f"{'✅' if ok else '❌'} [流式调用: 一次性 tool_calls delta] finish={r7['finish']}")
    for tag, body in [("tools 空列表", {"messages": [{"role": "user", "content": "hi"}], "tools": []}),
                      ("图片", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "data:image/png;base64,xx"}]}]}),
                      ("effort medium", {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium"}),
                      ("自定义采样", {"messages": [{"role": "user", "content": "hi"}], "sampler_cpp": "int x;"})]:
        try:
            post(body)
            fails += 1
            log(f"❌ [{tag} -> 400] 没有返回 400")
        except urllib.error.HTTPError as e:
            log(f"✅ [{tag} -> 400] {json.load(e)['error']['message']}")
    res = [None, None]
    def worker(i):
        res[i] = post({"messages": [{"role": "user", "content": f"用一句话介绍数字 {i + 7}。"}], "enable_thinking": False, "temperature": 0})
    t0 = time.time()
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for i in range(2):
        ok = res[i] and res[i]["choices"][0]["message"]["content"]
        fails += not ok
        log(f"{'✅' if ok else '❌'} [并发 {i}] {res[i]['choices'][0]['message']['content'][:60]!r}")
    log(f"ℹ️ 2 个并发请求总耗时 {time.time() - t0:.1f}s")
    log("✅ 全部通过" if not fails else f"❌ 失败 {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
