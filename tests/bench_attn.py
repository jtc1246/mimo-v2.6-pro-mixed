# 注意力分摊 decode 速度: 预热 + 计时 (浅 ctx; MIMO_DEEP_POS 设置则先 setpos 测深 ctx)
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
mimo.init()
deep = int(os.environ.get("MIMO_DEEP_POS", "0"))
if deep: mimo.setpos(deep)
for i in range(10):
    mimo.step(9707, want_logits=False)
n = int(os.environ.get("BENCH_N", "100"))
t0 = time.time()
for i in range(n):
    mimo.step(9707, want_logits=False)
mimo.step(9707)  # 带 logits 同步尾
dt = (time.time() - t0) / (n + 1)
print(f"⏱️ decode {'深' + str(deep) if deep else '浅'} ctx: {dt*1e3:.2f} ms/token = {1/dt:.1f} tok/s", flush=True)
