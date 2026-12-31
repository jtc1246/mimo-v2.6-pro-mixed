#!/usr/bin/env python3
# 磁盘前缀缓存端到端 (需要引擎, source CANN env): KV 字节盘上往返精确; 首次写入与不缓存逐 token 一致 (写盘不改计算)
# 命中后的生成与从头重算有差异、贪心可分叉 (实测远超 ULP: 输出点复用 decode 路径写的 KV + 任何路径差异经 KV 链级联放大, 见 docs/server.md 一致性; 用户接受),
# 所以命中路径的判定是**两次命中之间逐 token 一致** (同路径确定性), 不与首次比
# 窗口块稀疏规则 (qwen state 规则同款, 阈值 1024/256): 命中 = 链有效前缀内最后一个有窗口块的点, 之后的 KV 段重算
# 覆盖: cache_plan 媒体序列化 (纯逻辑) / 全未命中写入 / 命中 / 多轮链 (输出点无窗口时回退) / 部分命中 / 短消息链 (回退到首点重算) /
#       输入点完整窗口跨段 / 输出点跨块写窗口+窗口跨进 prompt / 环形 wrap 边界 (16384 贴边 + 跨 wrap, 恰满 8192 子段) / 大段切子段 / 长输出追加 / 统计数字
import os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
import mimo_tok
import server

HF_DIR = os.environ.get("MIMO_DIR", "/mnt/tmp/models/mimo_v26_pro_mopd")
CACHE = "/root/local_llm/test_kv_caches/mimo_prefix_cache_tmp" # 测试专用缓存目录, 每次清空重建
IM_START, IM_END = 151644, 151645
fails = 0


def chk(name, ok, extra=""):
    global fails
    fails += not ok
    print(f"{'✅' if ok else '❌'} {name} {extra}", flush=True)


def win_plan(pos): # 模拟 C++ 的窗口块写入规则 (全新写入场景): 1024 块内第一个点写; 最后一个点距上个有窗口的点 >= 256 也写; 返回 (各点是否写, 最后有窗位置)
    w, last = [], 0
    for i, p in enumerate(pos):
        x = i == 0 or (pos[i - 1] - 1) // 1024 != (p - 1) // 1024 or (i == len(pos) - 1 and p - last >= 256)
        if x:
            last = p
        w.append(x)
    return w, last


def out_win(pos, p): # 输出点 (end=p) 是否写窗口块
    w, last = win_plan(pos)
    return (pos[-1] - 1) // 1024 != (p - 1) // 1024 or p - last >= 256


def expect_hit(pos, outs=()): # 期望命中位置: 输入点 + 已写过的输出点 (位置列表) 组成的链里最后一个有窗口的
    w, last = win_plan(pos)
    hit = max((p for p, x in zip(pos, w) if x), default=0)
    for p in outs:
        if out_win([q for q in pos if q < p], p):
            hit = max(hit, p)
    return hit


# ---- cache_plan 的媒体序列化 (纯 python, 不需要引擎) ----
pad = 151655 # <|image_pad|>
ids_m = [IM_START, 100, IM_END, IM_START, 200, pad, pad, pad, 300, IM_END] # 两段, 媒体块 [5, 8)
sha_a, sha_b = "aa" * 32, "bb" * 32
p1 = mimo.cache_plan(ids_m, [(5, 3, sha_a)])
p2 = mimo.cache_plan(ids_m, [(5, 3, sha_b)])
p3 = mimo.cache_plan(ids_m, [(5, 3, sha_a)])
chk("plan: 媒体内容不同 key 不同", p1[0] == p2[0] == [2, 9] and p1[2] != p2[2] and p1[1][:32] == p2[1][:32])
chk("plan: 媒体内容相同 key 相同", p3 == p1)
try:
    mimo.cache_plan([IM_START, 100, pad, IM_END, pad, 300, IM_END], [(2, 3, sha_a)]) # 块 [2, 5) 跨了位置 3 的缓存点
    chk("plan: 媒体块跨缓存点报错", False)
except ValueError:
    chk("plan: 媒体块跨缓存点报错", True)

shutil.rmtree(CACHE, ignore_errors=True)
os.makedirs(CACHE)
mimo_tok.load(f"{HF_DIR}/tokenizer.json")
mimo.init(cache_dir=CACHE)


def gen(ids, use_cache=True, max_new=64):
    plan = mimo.cache_plan(ids) if use_cache else None
    out = list(mimo.generate(ids, max_new, think=1, seed=7, cache=plan, temperature=0.0))
    ev = out[:-1] if out and out[-1] in mimo.EOS_IDS else out # 算进 KV 的输出 (不含结束 token)
    return out, ev, (mimo.cache_stats() if use_cache else (0, 0, 0, 0)), plan


def n_points():
    n = 0
    for root, dirs, files in os.walk(CACHE):
        n += "metadata.txt" in files
    return n


def next_user(ids, ev, q): # 上一轮输出原样拼回 (模拟输出 token 缓存还原) + 新 user 消息 + 生成提示
    return ids + ev + [IM_END, IM_START] + mimo_tok.encode("user\n" + q) + [IM_END, IM_START] + mimo_tok.encode("assistant\n")


ids1 = server.build_tokens([{"role": "user", "content": "请背诵静夜思的前两句。"}], True)
out_nc, ev_nc, _, _ = gen(ids1, use_cache=False) # 基准 (不用缓存)
out1, ev1, st1, plan1 = gen(ids1) # 第一次: 全未命中, 写入
chk("首次与不缓存输出一致", out1 == out_nc, f"{len(out1)} tokens")
chk("首次统计", st1[0] == 0 and st1[1] == plan1[0][-1] and st1[2] == sum(win_plan(plan1[0])[0]) and st1[3] == out_win(plan1[0], len(ids1) + len(ev1)), f"stats={st1} 点数={n_points()}")
out2, ev2, st2, _ = gen(ids1) # 第二次: 命中最后一个有窗口的点 (短 prompt = 第一个点), 之后重算
out2b, _, st2b, _ = gen(ids1) # 第三次: 与第二次同路径, 必须逐 token 一致
hit1 = expect_hit(plan1[0])
chk("命中输出确定 (两次命中一致)", out2b == out2)
chk("命中统计 (命中=最后窗口点)", st2[0] == st2b[0] == hit1 and st2[1] == st2b[1] == 0, f"stats={st2} -> {st2b}, 期望命中 {hit1}")

# 多轮: 上一轮输出原样拼回; 短输出的输出点无窗口 (同块且距离 <256), 命中回退到上一个有窗口的点并重算
ids2 = next_user(ids1, ev1, "后两句是什么?")
out3, ev3, st3, plan3 = gen(ids2)
out3b, _, st3b, _ = gen(ids2)
hit2 = expect_hit(plan1[0], [len(ids1) + len(ev1)])
chk("多轮命中位置符合窗口规则", st3[0] == hit2 and st3[1] == plan3[0][-1] - (len(ids1) + len(ev1)), f"stats={st3}, 期望命中 {hit2}, prompt {len(ids2)}")
chk("多轮命中输出确定且内容正确", out3b == out3 and "思故乡" in mimo_tok.decode(out3), repr(mimo_tok.decode(out3)[-60:]))

# 部分命中: 改最后一条 user 内容, 已存在的点 (含无窗口的输出点) 不重写, 只写新点的 KV
ids2b = next_user(ids1, ev1, "换一首诗背诵。")
out4, ev4, st4, plan4 = gen(ids2b)
chk("部分命中 (已存在点不重写)", st4[0] == hit2 and st4[1] == plan4[0][-1] - (len(ids1) + len(ev1)), f"stats={st4}")

# 多条短消息 (总长 <256, 只有第一个点有窗口): 命中回退到首点, 重算其余后输出仍与首次一致
msgs = [{"role": "system", "content": "回答都要简短。"}]
for q, a in [("一加一等于几?", "等于二。"), ("天空是什么颜色?", "蓝色。"), ("水的化学式?", "H2O。")]:
    msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
msgs.append({"role": "user", "content": "刚才第一个问题是什么?"})
ids6 = server.build_tokens(msgs, True)
out9, ev9, st9, plan9 = gen(ids6)
out10, ev10, st10, _ = gen(ids6)
out10b, _, st10b, _ = gen(ids6)
hit6 = expect_hit(plan9[0])
chk("短消息链回退命中后输出确定", out10b == out10 and st10[0] == st10b[0] == hit6 and st10[1] == 0, f"点数 {len(plan9[0])}, 期望命中 {hit6}, stats={st10}")

# 输入点完整窗口跨段: 第二条短消息刚跨过 1024 块边界 (写窗口, 段 <128, 窗口大部分行来自前一段), 全命中到它
filler = mimo_tok.encode("填充内容, 测试用的句子, 不断重复。") * 200
u = mimo_tok.encode("user\n")
m1 = [IM_START] + u + filler[: 1015 - len(u)] + [IM_END]
m2 = [IM_START] + u + filler[:10] + [IM_END]
ids7 = m1 + m2 + [IM_START] + mimo_tok.encode("assistant\n")
pos7 = [j for j in range(len(ids7)) if ids7[j] == IM_END]
assert pos7[0] <= 1024 < pos7[1] - 1 and pos7[1] - pos7[0] < 128, pos7 # 构造前提: 点 2 在新块且段短
out11, ev11, st11, plan11 = gen(ids7, max_new=24)
out12, ev12, st12, _ = gen(ids7, max_new=24)
out12b, _, st12b, _ = gen(ids7, max_new=24)
chk("跨段窗口点命中输出确定", out12b == out12 and st12[0] == st12b[0] == pos7[1] == expect_hit(pos7), f"pos={pos7}, stats {st11} -> {st12}")

# 环形 wrap 边界: 点1 恰好 pos=16384 (窗口 [16256,16384) 贴环底不 wrap; 段长恰为两个满 8192 子段, 无补齐余);
# 点2 在 16384 后 128 内 (段 <128: 完整窗口既跨段又跨环形边界, gather/scatter 走 wrap 拆两段路径)
big_filler = filler * 12
m1w = [IM_START] + u + big_filler[: 16383 - len(u)] + [IM_END]
m2w = [IM_START] + u + big_filler[:10] + [IM_END]
ids10 = m1w + m2w + [IM_START] + mimo_tok.encode("assistant\n")
pos10 = [j for j in range(len(ids10)) if ids10[j] == IM_END]
assert pos10[0] == 16384 and 16384 < pos10[1] < 16384 + 128 and pos10[1] - pos10[0] < 128, pos10 # 构造前提
out15, ev15, st15, plan15 = gen(ids10, max_new=16)
out16, ev16, st16, _ = gen(ids10, max_new=16)
out17, ev17, st17, _ = gen(ids10, max_new=16)
chk("环形边界 (贴边窗口 + 跨 wrap 跨段窗口) 命中输出确定", out17 == out16 and st16[0] == st17[0] == pos10[1] == expect_hit(pos10), f"pos={pos10}, stats {st15} -> {st16}")

# state.bin 被外部删掉省盘的情况: 该点不能再当命中终点, 回退到前一个有 state 的点; 回退请求重算该段时只补写 state.bin (KV/metadata 不动), 下一次命中就恢复
key_w2 = plan15[2][32:64].hex()
sp_w2 = os.path.join(CACHE, key_w2[:2], key_w2[2:4], key_w2, "state.bin")
mt_w2 = os.path.getmtime(os.path.join(CACHE, key_w2[:2], key_w2[2:4], key_w2, "kvcache.bin"))
os.remove(sp_w2)
out18, ev18, st18, _ = gen(ids10, max_new=16)
chk("终点 state.bin 被删: 回退到前一个窗口点", st18[0] == pos10[0] and st18[1] == 0 and st18[2] == 1, f"stats={st18}") # st[2]=1: 补写了该点的 state
out18b, _, st18b, _ = gen(ids10, max_new=16)
chk("回退请求补写了 state (kvcache 未动), 再次命中恢复", st18b[0] == pos10[1] and os.path.exists(sp_w2) and os.path.getmtime(os.path.join(CACHE, key_w2[:2], key_w2[2:4], key_w2, "kvcache.bin")) == mt_w2, f"stats={st18b}")

# 输出点跨 1024 块时写窗口 (长度上限结束也写), 窗口跨进 prompt 段; 下一轮命中到输出点
m3 = [IM_START] + u + filler[: 992 - len(u)] + [IM_END]
ids8 = m3 + [IM_START] + mimo_tok.encode("assistant\n")
out13, ev13, st13, plan13 = gen(ids8, max_new=60) # 长度上限截断, ev=60
p13 = len(ids8) + len(ev13)
assert len(ev13) == 60 and (plan13[0][-1] - 1) // 1024 != (p13 - 1) // 1024, (len(ev13), plan13[0], p13) # 构造前提: 输出点跨进新块
ids9 = next_user(ids8, ev13, "继续。")
out14, ev14, st14, _ = gen(ids9, max_new=16)
chk("输出点跨块写窗口并被命中", st14[0] == p13, f"输出点 {p13}, stats={st14}")

# 大输入段 (超过 SUB_TOK=8192, 切多个子段): 命中到第一个点 (第二个点同块无窗口), 重算尾部
big = "测试句子, 用来充长度。" * 1600
ids3 = server.build_tokens([{"role": "system", "content": big}, {"role": "user", "content": "上面重复了多少遍? 不用数, 随便说个数字。"}], True)
out5, ev5, st5, plan5 = gen(ids3, max_new=24)
out6, ev6, st6, _ = gen(ids3, max_new=24)
out6b, _, st6b, _ = gen(ids3, max_new=24)
hit3 = expect_hit(plan5[0])
chk("大段写入后命中输出确定", st6[0] == st6b[0] == hit3 and out6b == out6, f"prompt {len(ids3)}, pos={plan5[0]}, 期望命中 {hit3}, stats {st5} -> {st6}")

# 长输出 (超过 FLUSH_OUT=1024, 输出点多子段追加): 输出点距上个窗口 >=256 必写窗口, 再命中
ids4 = server.build_tokens([{"role": "user", "content": "从 1 数到 300, 用逗号隔开, 不要换行, 不要省略。"}], True)
out7, ev7, st7, _ = gen(ids4, max_new=2000)
ids5 = next_user(ids4, ev7, "好的, 谢谢。")
out8, ev8, st8, _ = gen(ids5, max_new=16)
chk("长输出 (>1024) 输出点命中", len(ev7) > 1024 and st8[0] == len(ids4) + len(ev7), f"输出 {len(ev7)} tokens, stats={st8}")

# 链上唯一窗口点的 state 也被删的极端: 命中 0, 从头重算并补写 state, 再请求命中恢复 (放最后, 点 13 被前面多个用例依赖)
key_1 = plan1[2][:32].hex()
os.remove(os.path.join(CACHE, key_1[:2], key_1[2:4], key_1, "state.bin"))
out19, ev19, st19, _ = gen(ids1)
out19b, _, st19b, _ = gen(ids1)
chk("唯一窗口点的 state 被删: 命中 0 全重算, 补写后恢复", st19[0] == 0 and st19[1] == 0 and st19b[0] == 13 and len(out19) > 0, f"stats={st19} -> {st19b}")

print(f"ℹ️ 缓存点总数 {n_points()}", flush=True)
print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
os._exit(1 if fails else 0) # 引擎有常驻线程 (生成/写盘), 正常退出路径会挂住, 直接退
