#!/usr/bin/env python3
# 函数调用的 token 级单元测试 (不需要推理引擎, 但加载 so 需要 CANN 环境; 渲染与官方模板的对拍在 test_template.py):
# 1. tool_call_seq 的三层重建 (raw_token_ids > raw_output (本协议 raw_xml 单字符串 / glm 的 one_name_then_paired...) > name/arguments) 与格式校验
# 2. parse_xml_call / parse_tool_calls 的 best-effort 解析 (紧凑 XML, 值 verbatim 不摘换行; 类型按 schema, 失败不报错), raw_* 往返
# 3. 请求级校验 (check_tool_flow) 与 Decoder 分流; 4. 连续 tool 结果块的缓存点合并 (skip_out + cache_plan skips)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok
import server

HF_DIR = os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd")
mimo_tok.load(f"{HF_DIR}/tokenizer.json")
C = mimo_tok.CTL
enc = mimo_tok.encode
TC, TCE, IM_END = C["<tool_call>"], C["</tool_call>"], C["<|im_end|>"]
fails = 0


def chk(tag, ok):
    global fails
    print(f"{'✅' if ok else '❌'} {tag}", flush=True)
    fails += not ok


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "查询天气 <城市>", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "城市名"}, "days": {"type": "integer"}, "detail": {"type": "boolean"}, "tags": {"type": "array"}},
    "required": ["city"]}}}
U = {"role": "user", "content": "北京天气怎么样"}

# tool_call_seq 三层重建 (紧凑格式: 调用间无分隔, raw_output 是块内原文单字符串)
inner = "<function=get_weather><parameter=city>北京</parameter></function>"
span = [TC] + enc(inner) + [TCE]
raw = {"function": {"name": "别的", "arguments": "{}"}, "raw_output": inner, "template_level_protocol": server.TPL_VER,
       "raw_token_ids": server.ids_b64(span), "tokenizer_match_version": server.TOK_VER}
chk("raw_token_ids 整段原 token (含外壳)", server.tool_call_seq(raw) == [("t", span)])
fake = {**raw, "raw_token_ids": server.ids_b64([999001, 999002])}
chk("raw_token_ids 原样拼接 (不重新分词)", server.tool_call_seq(fake) == [("t", [999001, 999002])])
raw2 = {**raw, "tokenizer_match_version": "other.v9"} # tokenizer 版本不同 -> raw_output (raw_xml)
chk("raw_output (raw_xml 单字符串): 原文", server.tool_call_seq(raw2) == [TC, inner, TCE])
glm_raw = {"template_level_protocol": server.TPL_GLM, "raw_output": ["get_weather", "city", "北京"]}
chk("raw_output (glm 协议): 还原成本模板紧凑 XML", server.tool_call_seq(glm_raw) == [TC, inner, TCE])
na = {"function": {"name": "get_weather", "arguments": {"city": "北京"}}}
chk("name/arguments 重建", server.tool_call_seq(na) == [TC, inner, TCE])
chk("name/arguments 重建 (arguments 为 JSON 字符串)", server.tool_call_seq({"function": {"name": "get_weather", "arguments": '{"city": "北京"}'}}) == [TC, inner, TCE])
chk("非 string 参数值按 tojson", server.tool_call_seq({"function": {"name": "f", "arguments": {"n": 3, "l": ["a", 1]}}}) == [TC, '<function=f><parameter=n>3</parameter><parameter=l>["a", 1]</parameter></function>', TCE])
qwen_raw = {"function": {"name": "get_weather", "arguments": {"city": "北京"}}, "raw_output": ["\n<function=get_weather>\n...", False], "template_level_protocol": "jtc.raw_xml.qwen35.v1_0"}
chk("qwen 的 raw_xml 协议不认 (换行语义不同), 落到 name/arguments", server.tool_call_seq(qwen_raw) == [TC, inner, TCE])
for bad, tag in [({**raw2, "raw_output": ["x"]}, "raw_xml 非字符串报错"),
                 ({"template_level_protocol": server.TPL_GLM, "raw_output": ["f", "k"]}, "glm 协议偶数段报错"),
                 ({**raw, "raw_token_ids": "@@@"}, "raw_token_ids 非法 base64 报错"),
                 ({"function": {"arguments": {}}}, "缺 name 报错"),
                 ({"function": {"name": "f", "arguments": "{bad"}}, "arguments 非法 JSON 报错")]:
    try:
        server.tool_call_seq(bad)
        chk(tag, False)
    except server.BadRequest:
        chk(tag, True)

# 解析: best effort, 永不报错; 值 verbatim (不摘任何换行)
props = server.tool_props([WEATHER])
chk("tool_props", props == {"get_weather": {"city": "string", "days": "integer", "detail": "boolean", "tags": "array"}})
name, args, err = server.parse_xml_call('<function=get_weather><parameter=city>123</parameter><parameter=days>3</parameter><parameter=detail>true</parameter><parameter=tags>["x", 1]</parameter></function>', props)
chk("类型解析: string 原样 (哪怕像数字), 其它按 JSON", (name, args, err) == ("get_weather", {"city": "123", "days": 3, "detail": True, "tags": ["x", 1]}, None))
name, args, err = server.parse_xml_call("<function=get_weather><parameter=days>不是数字</parameter><parameter=未知>42</parameter></function>", props)
chk("解析失败 / 未声明参数保持字符串", args == {"days": "不是数字", "未知": "42"} and err is None)
name, args, err = server.parse_xml_call("<function=f><parameter=a>\n第一行\n第二行\n</parameter></function>", props)
chk("参数值 verbatim (换行一个不摘)", args == {"a": "\n第一行\n第二行\n"})
name, args, err = server.parse_xml_call("<function=f><parameter=a>值里有</parameter>这几个字</parameter><parameter=b>1</parameter></function>", props)
chk("值内 </parameter> 不截断 (带前瞻)", args == {"a": "值里有</parameter>这几个字", "b": "1"})
name, args, err = server.parse_xml_call("<function=f><parameter=k>A</parameter><parameter=k>B</parameter></function>", props)
chk("重复参数名后者覆盖", args == {"k": "B"})
name, args, err = server.parse_xml_call("这里什么格式都没有", props)
chk("解析不出: 固定函数名 + 错误字段, 不报错", name == "__unparsed__" and args == {} and err is not None)

# parse_tool_calls: token 级 + raw 往返 (调用背靠背无分隔)
span1 = [TC] + enc("<function=calc><parameter=expr>1+1</parameter></function>") + [TCE]
span2 = [TC] + enc("<function=calc><parameter=expr>2*3</parameter></function>") + [TCE]
calls = server.parse_tool_calls(span1 + span2, {})
chk("并行调用解析 (背靠背)", len(calls) == 2 and calls[0]["raw_output"] == "<function=calc><parameter=expr>1+1</parameter></function>")
chk("raw_token_ids 往返一致", server.b64_ids(calls[0]["raw_token_ids"]) == span1 and server.b64_ids(calls[1]["raw_token_ids"]) == span2)
chk("arguments 解析", json.loads(calls[1]["function"]["arguments"]) == {"expr": "2*3"} and "parse_error" not in calls[1])
chk("协议标识", calls[0]["template_level_protocol"] == server.TPL_VER and calls[0]["tokenizer_match_version"] == server.TOK_VER)
part = span1 + [TC] + enc("<function=calc>") # 第二个没结束 (长度截断)
chk("未完成的调用丢弃", len(server.parse_tool_calls(part, {})) == 1)
calls = server.parse_tool_calls([TC] + enc("乱七八糟") + [TCE], {})
chk("块内乱码: __unparsed__ + parse_error + raw 完整", calls[0]["function"]["name"] == "__unparsed__" and calls[0]["parse_error"] and calls[0]["raw_output"] == "乱七八糟")

# 请求级校验
def bp(body):
    try:
        server.build_prompt(body)
        return None
    except server.BadRequest as e:
        return str(e)
AC = {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "calc", "arguments": {}}}, {"id": "b", "function": {"name": "calc", "arguments": {}}}]}
TA, TB = {"role": "tool", "tool_call_id": "a", "content": "1"}, {"role": "tool", "tool_call_id": "b", "content": "2"}
chk("tools 空列表 400", bp({"messages": [U], "tools": []}) is not None)
chk("带 tool_calls 的 assistant 不跟结果 400", bp({"messages": [U, AC, U]}) is not None)
chk("结果数量不足 400", bp({"messages": [U, AC, TA, U]}) is not None)
chk("结果顺序不符 400", bp({"messages": [U, AC, TB, TA, U]}) is not None)
chk("结尾是带 tool_calls 的 assistant 400", bp({"messages": [U, AC]}) is not None)
chk("数量顺序正确通过", bp({"messages": [U, AC, TA, TB, U]}) is None)
chk("关闭函数调用时历史里的调用照常渲染", server.build_prompt({"messages": [U, AC, TA, TB, U]})["tools"] is False)
p = server.build_prompt({"messages": [U], "tools": [WEATHER], "tool_choice": "none"})
chk("tools 是唯一开关 (tool_choice 忽略)", p["tools"] is True)

# 连续 tool 结果块的缓存点合并: 中间块的 <|im_end|> 进 skip_out, cache_plan 不把它当点
msgs = server.convert_messages([U, AC, TA, TB, {"role": "user", "content": "谢谢"}])
skip_out = []
ids = server.build_tokens(msgs, True, None, None, None, None, skip_out)
all_ends = [j for j in range(len(ids)) if ids[j] == IM_END]
chk("skip_out 收集中间 tool 块的 im_end", len(skip_out) == 1 and ids[skip_out[0]] == IM_END and skip_out[0] in all_ends)
pos = mimo.cache_plan(ids, skips=skip_out)[0]
chk("cache_plan 跳过中间点 (两条结果一个缓存段, 末条的 im_end 仍是点)", pos == [j for j in all_ends if j != skip_out[0]] and len(pos) == len(all_ends) - 1)

# Decoder: 函数调用段分流
dec = server.Decoder(True)
stream = enc("想。") + [mimo.THINK_END] + enc("好的") + span1 + span2 + [151645]
outs = [dec.push(t) for t in stream]
chk("Decoder: 正文不含调用段", dec.reasoning == "想。" and dec.content == "好的" and dec.ids["content"] == enc("好的"))
chk("Decoder: tool_toks 完整且不含停止 token", dec.tool_toks == span1 + span2)
chk("Decoder: 调用段每个 token 返回空串", all(t == "" for _, t in outs[len(enc('想。')) + 1 + len(enc('好的')):]))

print(f"{'✅ 全部通过' if not fails else f'❌ 失败 {fails}'}", flush=True)
sys.exit(1 if fails else 0)
