# split-KV 边界用例: init + 浅 4 步 + (可选 KV_EDGE_DEEP) setpos 深 2 步, 验证分配与执行
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mimo
mimo.init()
for t in [9707, 11, 220, 715]:
    mimo.step(t, want_logits=False)
deep = int(os.environ.get("KV_EDGE_DEEP", "0"))
if deep:
    mimo.setpos(deep)
    mimo.step(9707, want_logits=False)
    mimo.step(11, want_logits=False)
print("✅ kv_edge 完成", flush=True)
