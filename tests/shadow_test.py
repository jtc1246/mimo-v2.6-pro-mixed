# 注意力分摊影子对拍: 几个 step, 看 stderr 的逐层 shadow 误差
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
mimo.init()
for t in [9707, 11, 220]:
    mimo.step(t, want_logits=False)
print("✅ shadow steps 完成", flush=True)
