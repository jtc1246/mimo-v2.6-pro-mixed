# 引擎实现 (当前版: decode)

2026-12-14 (同日第二版: NPU 片上严格 2.625 bpw + KV Q8_0 + SWA 环形上 1M)。只覆盖已实现的 decode 路径; prefill/服务未做。磁盘权重只读, 全部格式转换在加载期。

## 1. 总览

- 单一 `libmimo.so` (src/compile.sh): mimo.cpp (host) 静态链接 Ascend C kernel 库, CUDA kernel 以 fatbin 嵌入 driver API 加载; python ctypes 直调
- 设备分工: GPU = 注意力全链 + KV (fp16 全层全长) + dense 层0 + embed/lm_head + 路由 gemv; 8x NPU = 全部 384 路由专家 W2A8 affine 纯 TP (每芯 gate/up 256 行 + down 256 列切片, 无 GPU 驻留专家, 无共享专家)
- 同步原语照搬 glm5.3-mixed: doorbell (BAR MMIO 敲铃 + GM 完成槽 memcpy 轮询), 每芯 1 个常驻自旋 worker 整 token 预下发, 全程零锁

## 2. 权重加载

- shared: embed q4_K 原样常驻 (527MB, k_embed_q4k 按 token 行现场反量化); lm_head q6_K -> GPU 反量化 fp16 -> ggml Q8_0 + 272B 组重排 (1.0GB)
- 每层: qkv/o q4_K 原样 (10.7GB), norm/sink bf16->f32, 路由 bf16->f32 (651MB), bias f32 host
- NPU: 逐层读 layer safetensors 的专家区 (O_DIRECT, 双缓冲预取) -> 32 线程 pack 成 8 芯 kernel 布局 (repack_w2.h, 严格 2.625 bpw = 每芯 41.0GB) -> h2d 三段流水; 318GB 共 40-85s (视 page cache)
- KV: Q8_0 四平面 (K 值 [行][8x192] u8 + 块 scale [行][48] fp16; V 同构 1024/32); 全注意力层 (10 个) 全长 MIMO_CTX 行 (默认 1048576), SWA 层 (60 个) 2048 槽环形 (行 = pos & 2047, 窗口 128); 1M 共 28.9GB

## 3. decode 路径 (逐 token)

GPU 链 (每层): add_norm (折上一层 pending/NPU 归约) → qkv 合并 gemv (q4_K, n=27136) → k_rope_qkv (partial rope 前 64/192 维, 半折对 (i,i+32), theta SWA 1e4 / 全注意力 1e7; v×0.612; K/V 按 Q8_0 量化入缓存槽 pos&rsm) → k_attn_dec (flash-decoding: grid (8 kv头, 16 段), 每块一个 kv 头的 16 个 q 头, 128-token tile 在线 softmax, K/V Q8_0 反量化 f16(d)*q; SWA 层窗口 [pos-127, pos] 环形寻址) → k_attn_mrg (段合并, SWA 层 sink 只进分母: L += exp(sink−M)) → o_proj split-k gemv (k=16384) → add_norm (xh f32 镜像直写映射 pinned 给 CPU qx8) → 路由 gemv f32 直写映射 pinned + 尾字

CPU (藏在 GPU/NPU 后面): 自旋分数 → sigmoid+bias top8 + norm_topk (官方 MiMoV2MoEGate 语义, n_group=1) → qx8_avx512 (per-128 u8 + 5 平面 aux: sx | sx·Sxj per-32 子段和; xrep 末尾 512B 全 1 槽静态) → 发布 NPU → 等 8 芯 partial → AVX 归约进 G_red (pinned, 下一层 add_norm 零拷贝折入)

NPU 每芯链 (worker 整 token 预下发, 门铃挂首 kernel): `k_gemm_w2gu2` (每核独吞一专家: gate 块0 + up 块1 各 256 行, 4 组/sp And 四平面 0x03/0x0C/0x30/0xC0, 每组一条 **m=2 mmad**: A 行0=xu / 行1=全1 → C 行0=C0 行1=C1=Σu·4^j; drain = (C0−128·C1)·(s·sx/4^j) + Σ B_j·(sx·Sxj); m=2 A fractal = [16m][32k] 行主序 (npu_m2probe 实测), 2048B/组超 L0A → k 两半、半在外层/双 acc 常驻只装 2 次, x 紧凑上传片上散射; 尾部融合 silu·路由权 + qx8(h) + hrep 4 个 1024B 槽行0 + haux 5 平面) → `k_gemm_w2sp` (down: 每核 768 行条带 × 8 专家 k 切片, 每切片 2 组 × 2 个 64k 半组 m=2 mmad, A = hrep 槽 (行1 全 1 host 初始化), L0C 8 槽) → done。单芯链 125.8µs/层 = gu 69.8 + down 53.4 (300 Gw/s; 存 W2 版 119, 严格 2.625 的净代价 ~6%)。

末尾: 最终 norm → lm_head Q8_0 gemv → 同步 d2h logits。

W2 affine 语义 (checkpoint w = u·s + b, u∈0..3): 零点全由 b 吸收; Σu 片上现算 (C0−128·C1 = Σ u·4^j·(xu−128) 整数 |<4M| f32 精确, 无 w4a8 式相消问题也无 W2 存储); s/b fp16 次正规钳 0 (设备向量 flush, host 钳死保一致)。

## 4. 数值与一致性保障

- NPU kernel 单测 (tests/npu_w2moe, 单芯真实几何): gu/down vs f64 参考相对 <1e-6 (6.4e-7 / 5.5e-7); 片上 qx8 的 hrep 与 host 复算逐字节一致; haux 1e-7 级
- 逐层对照 (tests/ref_dump.py + test_layer.py, vs 官方 bf16 modeling + 同一 checkpoint): --force-route 隔离 top8 边界翻转 (fp16 xh vs bf16 h2 使 ~20% 层翻转, 是真差异非 bug) 后层 0-55 rel ≤0.008; 层 22/55 的 massive activation (FFN 输出 RMS~32) 与残差相消会把 0.9% 实现差放大到 ~0.1, bf16 参考自身舍入同量级 → 判定主依据 = 最终 logits: GPU 模式 top1 一致/KL 9e-5/max|Δ| 0.235 (< 参考自身 selfcheck 抖动 0.33); NPU 模式 (A8 增量) top1 一致/KL 1.4e-3
- tokenizer (mimo_tok.py, 自 qwen_tok 改造: 预分词是 Qwen2 原版正则, M 类并入 O): 固定用例全对 + chat 模板拼接与官方逐 id 一致; 生僻码位 ~0.05% 差异 (unicodedata 与 HF 引擎 Unicode 版本差, 差异表方案留到服务里程碑)

## 5. 环境变量

| 变量 | 作用 |
|---|---|
| MIMO_MODELS | checkpoint 目录 (默认 /mnt/tmp/mimo_int2_final) |
| MIMO_CTX | 全注意力层 KV 容量 tokens (默认 1048576 = 模型原生上限) |
| MIMO_NPU=0 | 回退纯 GPU + 专家盘上流式 (~1.2s/token, A/B 用) |
| MIMO_NPU_NOBAR=1 | doorbell 全走 memcpy |
| MIMO_PROF=1 | decode 相位分解 (逐相位同步, 本身拖慢) |
| MIMO_NPU_QKV | decode 注意力 qkv 行切分摊给 NPU 的尾部行数 (1024 倍数或 27136 全 NPU, 默认 0; 详见 notes/npu_split_kv.md §9) |
| MIMO_NPU_O | decode o 投影列切分摊给 NPU 的尾部输入列数 (1024 倍数 ≤16384, 默认 0) |
| MIMO_ATTN_SHADOW=1 | 注意力分摊影子对拍 (GPU 全量 + NPU 并行只比较不回填, 调试) |
| MIMO_NPU_DIAG=1 | 芯 0 qkv 回合相位计时 |
| MIMO_NPU_BARPOLL=1 | 注意力回合 done 走 BAR 直读 (已证伪更慢, 仅对照) |

## 6. 当前性能 (2026-12-14)

decode 浅 ctx ~27 ms/token (37 tok/s); 相位 (MIMO_PROF): GPU 注意力链 11.1 + 等 NPU 12.3 (178µs/层 = kernel 126 + 上传/轮询/回读 ~52) + 路由 2.1 + 归约 0.4。NPU 加载 40-85s。prefill 未实现 (prompt 逐 token 喂)。
