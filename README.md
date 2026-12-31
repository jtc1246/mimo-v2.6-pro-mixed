# mimo_v2.6_pro_mixed

MiMo-V2.6-Pro-MOPD (1.02T MoE, 70 层) 的本地混合推理: 1x RTX 6000D (注意力/KV/dense/embed/lm_head) + Atlas 300I Duo x 310P3 (全部 384 个路由专家张量并行)。两种位宽二选一 (服务/测试的 `--bits` 参数): **2bit = W2A8 affine, 4 卡 8 芯 (默认)**; **4bit = W4A8 对称, 6 卡 12 芯** (64 粒度切分, 每专家 8 芯x192 + 4 芯x128 轻芯按专家号轮转, 设计见 [notes/w4_12chip.md](notes/w4_12chip.md))。自研引擎, 不依赖推理框架, 架构移植自 [glm5.3-mixed](https://github.com/jtc1246/glm5.3-mixed)。

权重 = 自包含量化 checkpoint (纯二进制无文件头固定布局, 2bit/4bit 合并包, 逐比特格式定义见 checkpoint 内的 quant_format.md): 2bit 用 `mimo_int2_aff_v3` (npu_experts_2bit/, 318GB, 专家 2.625 bpw = 2bit 码 + s fp16@g128 + b fp16@g32, embed q4_K), 4bit 用 `mimo_int4_g128_v3` (npu_experts_4bit/, 521GB, 专家 u4 对称 + gate/up s fp16@g128 + down s fp16@g64, embed q5_K); 注意力/dense q4_K 与 lm_head q6_K 两种位宽共享。HF 仓库 [jtc1246/mimo_v2.6_pro_mixed_huawei_2bit_cuda_q4](https://huggingface.co/jtc1246/mimo_v2.6_pro_mixed_huawei_2bit_cuda_q4) 目前为 v1 布局 (safetensors 容器, 张量字节与 v3 逐字节相同, 本引擎不直接加载), 量化管线代码与 sha256 校验清单在该仓库。磁盘文件只读, 全部格式转换在加载期。

另需官方 [XiaomiMiMo/MiMo-V2.6-Pro-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD) 仓库的部分文件 (目录由 `MIMO_DIR` / `--hf-dir` 指定, 不需要整包 1T+): 纯文本 (服务加 `--no-multimodal`) 只要 `tokenizer.json`; 多模态 (图片/视频/音频, 服务默认开) 另需 `config.json`、`modeling_mimo_v2.py`、`configuration_mimo_v2.py`、`model.safetensors.index.json`、塔权重所在的两个非专家分片 `model_pp0_ep0_shard0.safetensors` (34.4GB) + `model_pp0_ep0_shard1.safetensors` (2.0GB) (塔本身 ~3GB, 但按分片读取) 和 `audio_tokenizer/` 整个目录 (config.json + model.safetensors, 1.9GB); 部分测试 (AutoTokenizer / 官方模板对照) 还要 tokenizer 全套 (`vocab.json` / `merges.txt` / `tokenizer_config.json` / `chat_template.jinja`)。

## 当前状态

- ✅ decode 端到端 (GPU + 8 芯 NPU): 浅 ctx **~24 ms/token (41.5 tok/s, API 实测)**, 960k 处 45ms (22.1 tok/s); 内核口径浅 23.2ms (融合单遍浅 ctx 注意力 + NPU 等待窗 L2 预取下一层权重后), 相位分解用 MIMO_PROF=1
- ✅ NPU 片上严格 2.625 bpw (每芯 41.0GB): 不存 W2 修正平面, Σu 由 **m=2 mmad 的第二行 (全 1 向量) 同条指令现算** (C0−128·C1 整数域精确, 精度优于存 f32 W2); 单芯单测 gu/down vs f64 相对 <1e-6, hrep 逐字节一致, 整层链 125.8µs = gu 69.8 + down 53.4 (300 Gw/s; 存 W2 版 119µs, 2.625 的代价 ~6%)
- ✅ KV 全 Q8_0 (ggml 语义) + SWA 层 16384 槽环形 (窗口 128; 槽数 >= prefill chunk + 窗口, 且余量让前缀缓存窗口块免截断拷出): **1M ctx = 31.2GB, 默认 MIMO_CTX=1048576**
- ✅ 正确性: 逐层对照 vs 官方 bf16 modeling (同路由下层 0-55 rel ≤0.008, 最终 logits GPU 路径 top1 一致/KL 9e-5, NPU 路径 (A8) top1 一致/KL ~1.4e-3); 自写 tokenizer 与官方逐 id 一致
- ✅ OpenAI 兼容服务 (server.py, 见 [docs/server.md](docs/server.md)): 思考开关 / 续写 (含思考中) / 函数调用 (tools: 官方紧凑 XML, 边界 token 状态机硬保证 + 块内 best-effort 解析, raw_token_ids/raw_output 多层精确回传) / temperature / seed / 流式 / 输出 token 缓存, C++ 生成队列 (每 token 零 python 调用) + 采样快路径 (GPU 统计 k_lstat, ~0.09ms, 与全量路径逐 seed 一致)
- ✅ 自定义采样 (见 [docs/custom_sampler.md](docs/custom_sampler.md), glm/qwen 同款, 编译镜像通用): 请求带 C++ 源码 → chroot 隔离编译成 wasm → WAMR 解释执行, 每步拿全词表 f32 logits 自选 token (状态机硬校验); 自定义输出通道 (每 token 带额度) + 用户交互 (sample 内经 websocket 问客户端) + 回退 (sample 返回 -n 撤回 n 个, openai 只发已确认 token, 前缀缓存只写已确认位置)
- ✅ 多模态输入 (mimo_mm.py): 图片 / 视频 (有音轨一定带声音, 时间戳交错) / 音频, 官方三塔 bf16 CUDA ~3GB + 自实现预处理 (ffmpeg 解码 + 自写 mel/重采样), 上限按官方 API (fps=2 固定 / 2048 帧 / 131072 token / 单帧 300 token), 只支持 base64 且只能在 user 消息; 媒体转换缓存按 sha256 落盘 (mtime = 最后使用); 合成媒体实测: 红圆/彩条视频/正弦音全部识别正确
- ✅ 磁盘前缀缓存 (src/cache.h, 结构同 glm): 缓存点在每个 `<|im_end|>` 之前, 输出点任何结束方式都写; direct IO + 多线程读写流水; 全注意力层整段 + SWA 窗口块 (完整 128 行, 按 qwen state 稀疏规则存, 阈值 1024/256, 命中回退到最近窗口点); 媒体块按内容 sha256 进 key; 命中与不缓存逐 token 一致 (tests/test_prefix_cache.py)

## 性能测试

测量全部通过 OpenAI 兼容服务的流式接口完成 (`tests/bench_api.py`, 客户端只用标准库计时, 服务端代码零改动, 与 glm5.3-mixed 同一套方法), commit `103a870`, 服务默认采样 (thinking 开, seed 固定), 问题设计为连续书写整数 (模型会一直续写不停)。

输出 (decode): 客户端逐 SSE 事件计时 (每个事件恰好一个 token), 收满目标数量后主动断开; ≥1024 的上下文由磁盘前缀缓存命中还原:

| 上下文 | 输出 token 数 | decode 速度 |
|---|---|---|
| 64 | 64 / 256 / 1024 | 41.6 / 41.5 / 41.5 tok/s |
| 1024 | 64 / 256 / 1024 | 41.7 / 41.6 / 41.5 tok/s |
| 4096 | 1024 | 41.3 tok/s |
| 16384 | 1024 | 40.9 tok/s |
| 65536 | 1024 | 39.3 tok/s |
| 256k | 1024 | 33.8 tok/s |
| 512k | 1024 | 28.3 tok/s |
| 960k | 1024 | 22.1 tok/s |

首 token 延迟 (现场 prefill; 请求体大头先发好、最后 1 字节发出时开始计时, 到收到第一个输出 token, 取 3 次中位; 输入规格故意取不到 4096 整数倍, 避免多出一个小 chunk):

| 输入 token 数 | 首 token 延迟 | 折合 tok/s (整段平均) |
|---|---|---|
| 960 | 2.92s | 328 |
| 2000 | 5.20s | 384 |
| 4000 | 9.55s | 419 |
| 8150 | 10.61s | 768 |
| 16300 | 21.55s | 756 |

prefill 以 4096 token 的 chunk 成对流水处理: 输入不足两个 chunk 时没有流水, 整段平均偏慢; 贴满 chunk 对的输入最快 (扫 960~32700 后最快是 8150 处的 **768 tok/s**, 16300/24500/32700 在 727~756)。

输入 (prefill): 960 条恰好 1024 token 的 user 消息, 单个请求从空上下文一路 prefill 到 960k (983043 token 共 4144s, 平均 237 tok/s); 每条消息边界即一个前缀缓存点, 下图每个 chunk 对 (8192 token) 的速度取自各缓存点文件的落盘时刻, 原始计时数据在 [resources/pf_curve_960k.json](resources/pf_curve_960k.json):

![MiMo V2.6 Pro prefill 速度曲线 (0→960k)](resources/pf_curve_960k.png)

## 用法

```bash
source $CANN_HOME/set_env.sh
MIMO_CTX=131072 python -u -c "import mimo; mimo.init(); ..."   # ctypes 包装见 mimo.py
python -u server.py --port 8002 --cache-dir /path/to/cache      # OpenAI 兼容服务 (见 docs/server.md; 仓库根的 start.sh 是本人本地启动脚本)
```

环境变量: `MIMO_MODELS` (checkpoint 目录, 默认 /mnt/tmp/models/v3_mimo_sccn50_final) 与 `MIMO_DIR` (官方 HF 仓库目录: tokenizer + modeling + 多模态塔权重, 默认 /mnt/tmp/models/mimo_v26_pro_mopd) — 两个默认值都是本人本机路径, 其它环境请自行设置; `MIMO_CTX` (全注意力层 KV 容量 tokens, 默认 1048576), `MIMO_NPU=0` (回退纯 GPU + 专家盘上流式), `MIMO_NPU_CARDS` (逗号分隔的 NPU 卡号, npu-smi info -m 的 NPU ID, 整卡选取, 数量 = bits=2 时 4 张 / bits=4 时 6 张; 不传默认从卡号 58000 起升序选、到头回绕到更小的), `MIMO_NPU_NOBAR=1` (doorbell 不走 BAR MMIO), `MIMO_PROF=1` (decode 相位分解), `MIMO_DEC_FUSE=0` (关闭浅 ctx 融合单遍注意力, 回退 rope+attn+mrg 三连), `MIMO_L2PF=0` (关闭 NPU 等待窗的下一层权重 L2 预取)。

## 设备分工与显存/容量账

- GPU (RTX 6000D 89.8GB): 注意力 qkv/o q4_K (10.7GB) + 层0 dense + embed q4_K + lm_head Q8_0 (加载期从 q6_K 转) + 路由 f32 + 全部 KV。**KV = Q8_0 四平面 (值 u8 + 块 scale fp16), 全注意力层 (10 个) 全长 + SWA 层 (60 个) 16384 槽环形 (窗口 128)**: 1M ctx 共 31.2GB
- NPU (8x 310P3, 每芯可分配 48.2GB): 每芯 41.0GB = 69 层 x384 专家 x1.477MiB (gate/up 各 256 行 + down 256 列切片, 严格 2.625 bpw)
- 未来 6x 300i duo / W4A8 g128: 芯数/格式常量 + repack_w2.h 打包 + enqueue_layer kernel 选择集中在 src/npu.h; down kernel 的 2 组/芯切片假设需配套改 (12 芯时 2048 不整除, gu/down 切分要重设计)

## 目录

- `docs/` — [impl.md](docs/impl.md) (引擎实现: 权重加载、decode/prefill 路径、kernel、环境变量), [server.md](docs/server.md) (OpenAI 兼容服务: API、函数调用、多模态、缓存), [custom_sampler.md](docs/custom_sampler.md) (自定义采样); `notes/` — [attn_split_infeasible.md](notes/attn_split_infeasible.md) (注意力拆分上 NPU 的判死记录)
- `src/` — `mimo.cpp` (host 主体 + 采样 + 生成队列) + `kernels.cu` (CUDA: q4_K/Q8_0 gemv, GQA+SWA+sink flash-decoding 注意力, rope, W2 affine 回退 gemv) + `kernels_mimo_npu.cpp` (Ascend C: W2A8 affine gu/down + doorbell) + `npu.h` (8 芯调度 + 加载期 repack) + `repack_w2.h` + `bar.h` + `cu.h`; `compile.sh` 一键编译 `libmimo.so` (需 CANN_HOME + conda env local_llm 的 nvcc)
- `mimo.py` — ctypes 包装 (init/step/step_dbg/kvrow/route + generate 生成队列); `mimo_tok.py` — 自实现 tokenizer; `server.py` — OpenAI 兼容服务 ([docs/server.md](docs/server.md)); `mimo_mm.py` — 多模态编码 (官方三塔 + 预处理 + 媒体缓存); `tools/` — 静态 ffmpeg (`get_ffmpeg.sh` 从本仓库 [release](https://github.com/jtc1246/mimo-v2.6-pro-mixed/releases/tag/ffmpeg) 下载, 二进制不进 git); python 依赖见 `requirements.txt` (与 glm/qwen 同一 conda 环境)
- `tests/` — `ref_dump.py` (官方 modeling + checkpoint 的逐层参考 dump, conda env quant, 支持 --force-route 同路由对照) + `test_layer.py` (引擎逐层对照) + `test_gen.py` (贪心生成 vs generate_final 历史输出) + `npu_w2moe/` (NPU 单芯专家链单测 + 压测) + server 测试 (`test_tok.py` / `test_template.py` / `test_continue.py` / `test_tokdb.py` / `test_asis.py` / `test_sample.py` / `test_prefix_cache.py` / `test_server.py`, 见 docs/server.md 第 5 节) + `bench_api.py` (上面性能测试的客户端)
- `resources/` — `WAMR-2.4.5.tar.gz` (自定义采样用的 wasm 解释器源码), `pf_curve_960k.*` (README 的 prefill 曲线与原始数据)

## W2A8 affine NPU 格式要点

checkpoint 语义 w = u*s + b (u∈0..3 无符号), 零点全部由 b 吸收 → y_g = (s·sx/4^j)·(C0 − 128·C1) + Σ_j B_j·(sx·Sxj): **一条 m=2 mmad 同时出 C0 (A 行0 = xu) 与 C1 (A 行1 = 全 1) = Σu·4^j** (C0−128·C1 = Σ u·4^j·(xu−128) 为 |<4M| 整数, f32 精确, 无相消问题, 也省掉了 w4a8 式 W2 f32 修正平面 → 片上严格 2.625 bpw)。b8 的 m=2 A fractal 布局 = 每 512B [16m][32k] 行主序 (每 m 行 32B, tests/npu_m2probe 实测); A 膨胀 4 倍 (2048B/组) 超 L0A, gu 的 k 分两半、半在外层/双 acc 常驻只装 2 次。B=b 原值 fp16; 激活 aux 5 平面 [sx | sx·Sxj(4 个 per-32 子段和)]。

- gate/up: 每芯 256 行, k=6144, 4 组/sp 包字节 (w2sd 布局), 每核独吞一专家; x 紧凑上传 (7KB), m=2 布局片上 strided DataCopy 散射生成; 尾部融合 silu·路由权 + qx8(h)
- down: 每芯 k 切片 256 (= 2 个 g128 组), **每组拆两个 64k 半组 m=2 mmad** (byte 的 4 个 crumb = 2 组 x 2 半组; A = 片上产出的 hrep, 每 64-半组一个 1024B 槽: 行0 = xu 由 gu 尾部写, 行1 = 全 1 host 初始化一次), 保持 2.625 bpw 不膨胀
