import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
mimo.init()
mimo.prefill(list(range(100)), want_logits=False)  # T0=64, 应报错退出
print("❌ 不应到达这里", flush=True)
