#!/usr/bin/env python3
# as-is 验证 (不需要引擎, 但 import mimo 需要 CANN 环境): 模型输出和用户输入全部原样, 无 strip / 无补换行 / 不丢字节
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok
import server

REPO = os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd")
mimo_tok.load(f"{REPO}/tokenizer.json")
C = mimo_tok.CTL
enc = mimo_tok.encode
S, E, T, TE = C["<|im_start|>"], C["<|im_end|>"], C["<think>"], C["</think>"]
AH = [S] + enc("assistant\n")
fails = 0


def chk(name, ok):
    global fails
    fails += not ok
    print(f"{'✅' if ok else '❌'} {name}", flush=True)


# 1. Decoder: <think> / </think> / 停止 token 本身不进文本, 思考与正文的换行/空白全部保留
reasoning_text = "\n想一下。\n\n"
content_text = "\n\n  答案。 \n"
toks = [mimo.THINK] + enc(reasoning_text) + [mimo.THINK_END] + enc(content_text) + [151645] # <|im_end|> 结束
dec = server.Decoder(True)
for t in toks:
    dec.push(t)
dec.finish()
chk(f"Decoder 思考原样 {dec.reasoning!r}", dec.reasoning == reasoning_text)
chk(f"Decoder 正文原样 {dec.content!r}", dec.content == content_text)
chk("Decoder ids 不含 <think>/</think>/停止 token", mimo.THINK not in dec.ids["reasoning_content"] and mimo.THINK_END not in dec.ids["reasoning_content"] and 151645 not in dec.ids["content"])

# 2. Decoder: 多字节字符被 </think> 截断时, 不完整字节以 U+FFFD 吐出且不丢后续
b = "汉".encode() # 3 字节, 用逐字节 token 模拟卡在半个字符
byte_tok = lambda x: mimo_tok.G_vocab[mimo_tok.G_b2u[x]]
dec = server.Decoder(True)
dec.push(mimo.THINK)
dec.push(byte_tok(b[0]))
dec.push(mimo.THINK_END) # 思考在半个字符处结束
dec.push(byte_tok(ord("A")))
dec.push(151643)
dec.finish()
chk(f"截断字节不丢 (U+FFFD) {dec.reasoning!r}/{dec.content!r}", dec.reasoning == "�" and dec.content == "A")

# 3. build_tokens: 用户输入 / assistant 历史 (思考与正文) 首尾空白原样, 不补任何换行
u = " \n 用户输入, 首尾有空白\t\n"
r = "\n思考\n\n"
a = "\n\n 回答 \n"
msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": a, "reasoning_content": r}, {"role": "user", "content": "x"}]
ids = server.build_tokens(msgs, True)
want = [S] + enc("user\n" + u) + [E, S] + enc("assistant\n") + [T] + enc(r) + [TE] + enc(a) + [E, S] + enc("user\nx") + [E] + AH
chk("build_tokens 首尾空白原样且无补换行", ids == want)

# 4. 非思考轮: 生成提示 <think></think> 之后无任何补字符, 历史同理
ids = server.build_tokens([{"role": "user", "content": "x"}, {"role": "assistant", "content": a}, {"role": "user", "content": "y"}], False)
want = [S] + enc("user\nx") + [E, S] + enc("assistant\n") + [T, TE] + enc(a) + [E, S] + enc("user\ny") + [E] + AH + [T, TE]
chk("非思考轮 <think></think> 前后无补字符", ids == want)

# 5. 空串也原样: 空 reasoning / 空 content 不触发任何特殊分支
ids0 = server.build_tokens([{"role": "user", "content": ""}, {"role": "assistant", "content": "", "reasoning_content": ""}, {"role": "user", "content": ""}], True)
want = [S] + enc("user\n") + [E, S] + enc("assistant\n") + [T, TE, E, S] + enc("user\n") + [E] + AH
chk("空串消息无特殊处理", ids0 == want)

print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
