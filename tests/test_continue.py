#!/usr/bin/env python3
# 续写 (最后一条是 assistant) 的 token 级验证, 不需要推理引擎 (但 import mimo 需要 CANN 环境: source $CANN_HOME/set_env.sh):
# 有 content (含空串) 从正文继续 (rc 没提交按空串); 只有 reasoning_content (含空串) 在思考内继续; 两个都没有报 BadRequest; enable_thinking 被忽略
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok
import server

REPO = os.environ.get("MIMO_DIR", "/mnt/tmp/mimo_v26_pro_mopd")
mimo_tok.load(f"{REPO}/tokenizer.json")
C = mimo_tok.CTL
enc = mimo_tok.encode
S, E, T, TE = C["<|im_start|>"], C["<|im_end|>"], C["<think>"], C["</think>"]
AH = [S] + enc("assistant\n") # 生成提示 <|im_start|>assistant\n
fails = 0


def chk(tag, ok):
    global fails
    print(f"{'✅' if ok else '❌'} {tag}", flush=True)
    fails += not ok


U = {"role": "user", "content": "你好, 帮我写一段快速排序"}
base = server.build_tokens([U], True)
assert base[-len(AH):] == AH, "生成提示应以 <|im_start|>assistant\\n 结尾"
HEAD = base[:-len(AH)] # 到 user 消息结束 (含) 的公共前缀

got = server.build_tokens([U, {"role": "assistant", "reasoning_content": "想一想。\n", "content": "\n\n答案是"}], True, "content")
chk("正文续写 (rc + content)", got == HEAD + AH + [T] + enc("想一想。\n") + [TE] + enc("\n\n答案是"))
got = server.build_tokens([U, {"role": "assistant", "content": "部分正文"}], True, "content")
chk("正文续写 (无 rc, 按空串 = <think></think>)", got == HEAD + AH + [T, TE] + enc("部分正文"))
got2 = server.build_tokens([U, {"role": "assistant", "reasoning_content": "", "content": "部分正文"}], True, "content")
chk("正文续写 (rc 空串 与无 rc 相同)", got2 == got)
got = server.build_tokens([U, {"role": "assistant", "content": ""}], True, "content")
chk("正文续写 (content 空串, 刚过思考)", got == HEAD + AH + [T, TE])
got = server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": "想到一半"}], True, "reasoning")
chk("思考内续写", got == HEAD + AH + [T] + enc("想到一半"))
got = server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": ""}], True, "reasoning")
chk("思考内续写 (rc 空串, 刚出 <think>)", got == HEAD + AH + [T])
chk("续写时 enable_thinking 不影响 token", server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": "r"}], False, "reasoning") == HEAD + AH + [T] + enc("r"))

# 续写 prompt 必须是闭合多轮 prompt 的严格前缀 (KV 对齐; 思考轮生成的第一个 token 是 <think>, 续写 prompt 里的 <think> 与它逐 token 对应)
AF = {"role": "assistant", "reasoning_content": "想。\n", "content": "答案是 42。"}
full = server.build_tokens([U, AF, {"role": "user", "content": "继续"}], True)
cont = server.build_tokens([U, AF], True, "content")
chk("闭合多轮的严格前缀", full[:len(cont)] == cont and full[len(cont)] == E)

# build_prompt 层: cont 检测 / thinking 标志与 C++ think 模式 / 报错
p = server.build_prompt({"messages": [U, {"role": "assistant", "reasoning_content": "r", "content": "x"}], "enable_thinking": True})
chk("build_prompt 正文续写: cont=content, thinking=False, think=0", p["cont"] == "content" and p["thinking"] is False and p["think"] == 0)
p = server.build_prompt({"messages": [U, {"role": "assistant", "reasoning_content": "r"}], "enable_thinking": False})
chk("build_prompt 思考内续写: cont=reasoning, thinking=True, think=2 (忽略 enable_thinking)", p["cont"] == "reasoning" and p["thinking"] is True and p["think"] == 2)
p = server.build_prompt({"messages": [U]})
chk("build_prompt 正常思考: think=1", p["cont"] is None and p["thinking"] is True and p["think"] == 1)
p = server.build_prompt({"messages": [U], "enable_thinking": False})
chk("build_prompt 关思考: think=0", p["thinking"] is False and p["think"] == 0)
p = server.build_prompt({"messages": [U], "reasoning_effort": "none"})
chk("reasoning_effort none = 关思考", p["thinking"] is False and p["think"] == 0)
p = server.build_prompt({"messages": [U, {"role": "assistant", "content": None, "reasoning_content": "r"}]})
chk("content 显式 null 等于没有 (思考内续写)", p["cont"] == "reasoning")
try:
    server.build_prompt({"messages": [U, {"role": "assistant"}]})
    chk("两个 key 都没有报 BadRequest", False)
except server.BadRequest:
    chk("两个 key 都没有报 BadRequest", True)
try:
    server.build_prompt({"messages": [U], "reasoning_effort": "medium"})
    chk("非 none/minimal 的 reasoning_effort 报 BadRequest", False)
except server.BadRequest:
    chk("非 none/minimal 的 reasoning_effort 报 BadRequest", True)
p = server.build_prompt({"messages": [U, AF, {"role": "user", "content": "继续"}]})
chk("最后一条不是 assistant 不是续写", p["cont"] is None and p["thinking"] is True)

# cont_out: 被续字段的文本和它在 prompt 里的 token (没开缓存时 = 单独分词)
co = {}
server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": "想到一半"}], True, "reasoning", co)
chk("cont_out 思考段", co == {"text": "想到一半", "ids": enc("想到一半")})
co = {}
ids_a = server.build_tokens([U, {"role": "assistant", "content": [{"type": "text", "text": "部分"}, {"type": "text", "text": "正文"}]}], True, "content", co)
chk("cont_out 正文段 (分段列表拼成一个续写段)", co == {"text": "部分正文", "ids": enc("部分正文")} and ids_a == server.build_tokens([U, {"role": "assistant", "content": "部分正文"}], True, "content"))

# 输出 token 缓存: 续写段照常查库 (查到用生成时的 token); 结束后 已提交+生成 拼成整体存回
TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokdb_cont_tmp")
os.makedirs(TMP, exist_ok=True)
server.open_tokdb(TMP)
custom = [11, 22, 33] # 故意与分词结果不同, 模拟生成时存下的 token 序列
server.tokdb_put("想到一半", custom)
co = {}
got = server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": "想到一半"}], True, "reasoning", co)
chk("续写段命中输出 token 缓存 (用生成时的 token)", co["ids"] == custom and got == HEAD + AH + [T] + custom)
dec = server.Decoder(True)
for t in enc("继续想。\n") + [mimo.THINK_END] + enc("\n\n好。") + [151645]: # </think> 与 <|im_end|>
    dec.push(t)
dec.finish()
server.save_output(dec, {"cont": "reasoning", "cont_text": "想到一半", "cont_ids": custom})
chk("思考续写结束后整体存回 (已提交+生成)", server.tokdb_get("想到一半" + dec.reasoning) == custom + dec.ids["reasoning_content"] and server.tokdb_get(dec.content) == dec.ids["content"])
dec = server.Decoder(False)
for t in enc("后半段。") + [151645]:
    dec.push(t)
dec.finish()
server.save_output(dec, {"cont": "content", "cont_text": "前半段,", "cont_ids": [44]})
chk("正文续写结束后整体存回", server.tokdb_get("前半段," + dec.content) == [44] + dec.ids["content"])

print(f"{'✅ 全部通过' if not fails else f'❌ 失败 {fails}'}", flush=True)
sys.exit(1 if fails else 0)
