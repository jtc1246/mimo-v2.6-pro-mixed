# OpenAI 兼容服务 (server.py)

python 侧三个文件 (都在仓库根): `mimo_tok.py` (自实现 tokenizer) + `mimo.py` (libmimo.so 的 ctypes 包装) + `server.py` (HTTP 服务)。整体结构与 [glm5.3-mixed](https://github.com/jtc1246/glm5.3-mixed) / [qwen3.8_27b_reference](https://github.com/jtc1246/qwen3.8_27b_reference) 的 server 相同, 本文只写 MiMo 的差异和要点。

## 1. 启动与参数

```bash
source $CANN_HOME/set_env.sh && python -u server.py [参数]
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model-dir` | `$MIMO_MODELS` (或 /mnt/tmp/models/v3_mimo_sccn50_final, 本人本机路径) | 引擎权重目录 (2bit/4bit 合并 checkpoint, 纯二进制布局) |
| `--bits` | 2 | 专家位宽: 2 = W2 affine (8 芯/4 卡), 4 = W4 对称 (12 芯/6 卡); 两种位宽的 KV/前缀缓存不互通 (缓存 tag 带位宽) |
| `--hf-dir` | `$MIMO_DIR` (或 /mnt/tmp/models/mimo_v26_pro_mopd, 本人本机路径) | 官方 [XiaomiMiMo/MiMo-V2.6-Pro-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD) 仓库目录 (tokenizer + modeling + 多模态塔权重 + audio_tokenizer/; 不需要整包, 具体文件清单见 README 权重段) |
| `--tokenizer` | `<hf-dir>/tokenizer.json` | tokenizer.json |
| `--host` / `--port` | 0.0.0.0 / 8000 | port 0 表示自动分配, 实际端口见启动完成日志 |
| `--gpu` | 0 | CUDA GPU 编号 (引擎与多模态塔同卡) |
| `--ctx` | 引擎默认 (1048576) | 最大上下文 (prompt + 输出), 即 MIMO_CTX |
| `--model-name` | mimo-v2.6-pro | 对外模型名; 请求里的 model 不校验 |
| `--cache-dir` | 不启用 | 缓存目录: 输出 token 缓存 (sqlite) + 媒体转换缓存 (media/) + 磁盘前缀缓存 (见第 5 节) + 自定义采样编译缓存 (wasm/) |
| `--no-multimodal` | 关 | 整体关闭多模态 (图片/视频/音频三个一起): 塔权重不加载, 请求带媒体直接 400 |
| `--sampler-rootfs` | 不启用 | 自定义采样的编译镜像 (tar, 与 glm/qwen 通用), 与 `--cache-dir` 一起指定后才能用 `sampler_cpp`, 见 [custom_sampler.md](custom_sampler.md) |
| `--wasm-tmp-dir` | /dev/shm | 自定义采样编译的临时目录 (每次编译解压一份镜像约 360MB, 用完删除) |

推理引擎是单序列全局状态, 请求用全局锁串行, 并发请求在 python 排队 (流式请求先回响应头, 排队不会超时)。生成是 glm/qwen 那样的队列结构 (单序列版): `mimo_generate` 启动 C++ 后台线程 (prefill + decode + 采样), token 写进队列, python 只用 `mimo_next` 阻塞批量取 (**每 token 没有 python 调用**); 客户端断开时 `mimo_cancel` 取消, prefill 的 chunk 之间和 decode 的每个 token 处都检查。

接口: `POST /v1/chat/completions` (或 /chat/completions), `GET /v1/models`, `GET /health`。

## 2. 请求字段

支持: `messages` (role: system / developer / user / assistant / tool, content 字符串或分段列表: text / image_url / video_url / input_audio), `tools` (函数调用, 见下), `temperature` (只能覆盖这一个采样参数), `seed`, `stream`, `stream_options.include_usage`, `enable_thinking` (也接受放在 `chat_template_kwargs` 里; `reasoning_effort` 只接受 none / minimal 表示关闭思考, 其它值 400 — 本模型没有 effort), 自定义采样 (`sampler_cpp` / `sampler_data` / `sample_options` 的用户交互与回退, 见 [custom_sampler.md](custom_sampler.md))。其余字段忽略。

**不支持** (带了直接 400): 媒体分段上的 `fps` / `media_resolution` 字段 (见第 3 节)。

### 函数调用 (tools)

整体与 glm/qwen 相同 (开关、请求校验、best-effort 解析、多层回传、流式行为), 本节写 MiMo 的差异:

- **开关**: `tools` 的存在与否是唯一开关 (带了必须是非空的对象列表, 空列表 400; `tool_choice` 等其它控制字段一律忽略)。不带 tools 时采样不到 `<tool_call>`, 但历史消息里的调用照常渲染
- **渲染** (与官方模板逐字一致): tools 定义是 prompt 最前面的独立 system 块 (`You are provided with the following tools:\n\n<tools>` + 每个工具整对象 tojson + `\n</tools>`, **没有格式指令文字**, `<tools>` 是纯文本); 用户 system 是另一个块。调用格式是**紧凑 XML**: `<tool_call><function=名字><parameter=参数>值</parameter>…</function></tool_call>`, 无任何排版换行、参数值 verbatim (string 原样, 其它 tojson), 多个调用背靠背、与正文之间也无分隔。tool 结果每条一个普通块 `<|im_start|>tool\n内容<|im_end|>` (词表里的 `<tool_response>` token 官方模板不用, 本服务也不用)
- **采样状态机** (C++, gen_run): 思考结束后才能出 `<tool_call>`; 块内只放行 文本/`</tool_call>` (不能结束), `</tool_call>` 后只放行 `<tool_call>`/`<|im_end|>` 二选一。**只有边界 token 是硬保证** — 块内的 `<function=`/`<parameter=` 是普通文本自由生成, 调用结束后一次性 best-effort 解析 (类型按 tools 的 schema: string/未声明原样, 其它 json.loads 失败保持字符串; 值 verbatim 不摘任何换行; 重复参数名后者覆盖; 名字/值原文不 strip), **解析失败不报错**: 函数名固定为 `__unparsed__`、无参数、带 `parse_error` 字段, 原文仍在 raw_output 里
- **返回**: 生成顺序 思考(可选) → 正文(可选, 一定在调用之前) → 调用(可连续多个) → `<|im_end|>`; `tool_calls` 按 OpenAI 格式 (`id`/`type`/`function.name`/`function.arguments`, arguments 是 JSON 字符串), `finish_reason` 为 `"tool_calls"`。每个调用带 4 个自定义 key: `raw_output` (`<tool_call>` 块内原文**单字符串**) + 协议标识 `template_level_protocol` (`jtc.raw_xml.mimo_v26.v1_0`), `raw_token_ids` (块含外壳的完整 token, int24 小端 base64) + 分词标识 `tokenizer_match_version` (`jtc.mimo2.v2_6.v1_0`); 流式时调用段每个 token 发一个空串 content 保活, 攒完整后一次性发一个带 `tool_calls` 的 delta
- **回传**: 带 tool_calls 的 assistant 后面**必须**紧跟数量相等、顺序一致的 tool 结果 (双方都有 id 时按位置比对, 否则 400); 重建按层回退, 每层先验版本标识: `raw_token_ids` (逐 token 精确) > `raw_output` (本协议原文重分词; 也认 glm 的 `jtc.one_name_then_paired_key_value_key_first.v1_0` 结构化协议, 还原成本模板紧凑 XML) > `name`/`arguments` (string 原样其它 tojson)。**qwen 的 `jtc.raw_xml.qwen35.v1_0` 不认**: 语法相同但换行语义不同 (qwen 原文带排版换行且解析时摘除, 本模板 verbatim), 直接嵌入会把排版换行变进参数值 — qwen 的调用回传会落到 name/arguments 层 (语义正确, token 非精确)。结尾是带 tool_calls 的 assistant 报 400 (调用不支持续写); 函数调用相关文本 (调用段、tool 结果) 不查也不写输出 token 缓存 (思考和正文照常)

采样默认值是 MiMo 官方 (generation_config / README Recommended sampling): temperature 1.0, top_p 0.95 (top_k / min_p / presence_penalty 关闭)。采样在 C++ 里 (`mimo_sample_spec`), 过滤语义与顺序按 HF transformers: presence_penalty → temperature → top_k → top_p → min_p; 可采样集合 = 普通文本 [0, 151643) + 当前状态的特殊 token (见下); 其余控制 token 不参与采样。结束 token 按官方 generation_config 三个: `<|endoftext|>` `<|im_end|>` `<|mimo_audio_eod|>`。

采样实现 (glm 同款三层): 快路径 ~0.09ms/token — GPU 在 decode/prefill 里顺带算好文本段 max 和 `sum(exp((l-max)/T))` (k_lstat1/2/wb, 写映射 pinned, 随 logits 的同步 d2h 一起完成), host 只扫一遍 logits 维护 top-64 候选 (阈值过滤+延迟压缩); 候选质量 ≥ top_p×总量时 top_p 边界必在候选内, 在候选上截断后前缀和+二分抽样, 与全量路径逐 seed 一致 (tests/test_sample_gpu.py, 真实 logits 3000 seed x 6 形态 0 差异)。指针或 itemp 不匹配 (非引擎 logits / 直接调用) 时统计量退回 host 计算 (~0.66ms, 与全量路径**逐位一致**, tests/test_sample.py); presence_penalty≠0 / top_k>64 / top_p≥1 / 候选不够时走全量路径 (全排序 ~14ms, 语义基准)。

### thinking 与思考状态机

官方模板的生成提示是 `<|im_start|>assistant\n` — 开 thinking 时 **`<think>` 由模型自己生成** (与 glm/qwen 的 `<think>` 在 prompt 里不同)。本服务用采样状态机把它定成硬保证:

- 思考前 (第一个 token): 只允许 `<think>` (151667)
- 思考中: 文本 + `</think>` (思考中不能直接结束)
- `</think>` 之后 (正文): 文本 + 三个结束 token

这样思考轮的输出一定是 `<think>` + 思考 + `</think>` + 正文 的形态, 与模板对历史轮次的还原逐 token 对应 (多轮 KV 精确一致的前提)。`enable_thinking: false` 时生成提示加 `<think></think>` (官方模板自带这个开关), 直接从正文开始。

- 开 thinking 时回复里 `</think>` 之前的内容在 `reasoning_content`, 之后在 `content` (`<think>` `</think>` 本身不进文本); 多轮时客户端把两个字段原样回传即可精确还原
- **续写**: 最后一条消息是 assistant 时一定按续写处理, 该轮不闭合, 模型从提交的内容往后继续。有 `content` (含空串) 从正文继续 (`reasoning_content` 没提交按空串, token 上与非思考轮次的 `<think></think>` 相同; 回复只有 `content`); 没有 `content` 只有 `reasoning_content` (含空串) 在思考内继续 (prompt 以 `<think>` + 已有思考结尾, 状态机从思考中开始); 两个 key 都没有报 400。此时 `enable_thinking` / none / minimal 被忽略。被续的字段合并成一个续写段, 在开头单独切开分词 (与生成时的边界一致), 照常查输出 token 缓存; 结束后把 已提交部分+生成部分 拼接成整体存回输出 token 缓存 (tests/test_continue.py)

## 3. 多模态输入 (图片 / 视频 / 音频, mimo_mm.py)

三个模态一个开关 (`--no-multimodal` 整体关闭, 关了塔权重不加载、请求带媒体直接 400), 没有任何可配置项, 全按官方 API 的默认与上限 (与 HF 仓库 config 不一致处以 API 文档为准):

- **请求格式**: content 分段 `image_url` / `video_url` (都是 `{"url": "data:<MIME>;base64,..."}`) / `input_audio` (`{"data": <base64 或 data URL>}`, format 字段忽略按内容探测); **只支持 base64, http 链接 400; 只能出现在 user 消息里** (system / assistant 带媒体 400); 文字和媒体在 content 里任意穿插, 原位内嵌 (与官方模板一致)。没有文件大小限制, 只有分辨率 / 帧数 / token 数这类模型侧上限
- **图片**: smart_resize 像素钳 [8192, 8388608], token = 像素/1024 (最多 8192); GIF 取第一帧
- **视频**: 固定 fps=2 抽帧 (请求带 `fps` 字段 400), 最多 2048 帧 (更长均匀降采样), `media_resolution` 固定 default 档 (单帧 ≤300 token), 总视觉预算 131072 token; 布局 = `<|mimo_video_start|>` + 每个时序 grid (2 帧) 一组 [时间戳文本 mm:ss + `<|vision_start|>` pad… `<|vision_end|>`] + `<|mimo_video_end|>`
- **视频声音**: 有音轨一定带 (不能关, 与官方 API 一致); 布局在每组的视觉段后加 `<|mimo_audio_start|>` pad… `<|mimo_audio_end|>` (按时间戳切分, interleave=0), 无音轨则纯视频布局
- **音频**: 任意采样率/声道 → 24k 单声道 (多声道取平均) → mel → RVQ 码 (25/s×20 通道) → 每 4 码一个 LLM 位置 ≈ **6.25 token/s**
- **实现**: 三个塔用官方 modeling (动态加载 `<hf-dir>/modeling_mimo_v2.py`): 视觉 ViT 739M + 音频编码器 450M + 音频 tokenizer (只建 encoder 半边) 308M, bf16 CUDA 共 ~3GB; merger 的 ln_q 按官方 serving 实现 (vLLM) 用 **RMSNorm** (HF modeling 文件里的 LayerNorm 定义与 ckpt 不符, ckpt 只有 weight 没有 bias); 预处理与 vLLM 的 MiMoVLProcessor 一致 (torch bilinear 缩放 + ImageNet 标准化); 解码用仓库 `tools/` 下的静态 ffmpeg (没有就跑 `tools/get_ffmpeg.sh` 从本仓库 release 下载, 或设 `MIMO_FFMPEG_DIR`); mel 与重采样为自实现 (环境没有 torchaudio), 与 torchaudio (MelSpectrogram power=1 / sinc_interp_hann) 等价, 验证见 tests/test_mm_units.py
- **embedding 注入**: 媒体块 token 预先拼好 (结构 + 时间戳 + 占位), build_tokens 原位插入并记录占位绝对位置; C++ 侧 `mimo_generate` 多收 (mm_pos, mm_embd f32), prefill 每个 chunk 在 embed 查表后用 `cuMemcpyHtoDAsync` 覆盖对应行 (同流顺序安全, 无新增显存分配; 缓冲由 python 持有到生成结束)
- **显存**: 塔加载在引擎之后, 启动时装不下直接报错退出; 运行时处理媒体 OOM 只让该请求 400 (torch.cuda.empty_cache 后继续), 不影响引擎 (引擎显存全部启动时固定分配)
- **媒体转换缓存** (`<cache-dir>/media/`): key = 原始字节 sha256, 一个条目一个文件 = [8B json 长度][json 元数据 (类型/原始大小/分辨率/时长/token 数/创建时间)][token 序列 int32][embedding bf16]; 读取时把 mtime 改成当前时间 (= 最后使用时间), 无上限不清理; 写入先落 `<cache-dir>/tmp/` 再原子改名。多轮对话里历史消息的媒体每轮都命中缓存, 不重跑塔

## 4. 分词与 token 拼接 (必须绝对准确)

- `mimo_tok.py` 只用标准库, 与 HF tokenizers 逐 token 一致 (tests/test_tok.py)
- build_tokens 按官方 chat_template.jinja 的结构直接拼 token: 控制 token 只按 id 插入, 正文只按文本分词 (**任何文本都不可能产生控制 token**, 防注入; 模板级对拍: tests/test_template.py 与官方 jinja 渲染 + HF 整段编码逐 token 一致)
- MiMo 模板比 glm/qwen 干净: 消息之间没有分隔换行 (`<|im_end|>` 直接接 `<|im_start|>`), assistant 轮固定 `<|im_start|>assistant\n<think>` + 思考 + `</think>` + 正文 + `<|im_end|>`, **模板本身不做任何 strip** — 所以本服务与官方渲染没有有意偏差 (唯一差别是上面的防注入); 输入输出全部原样, 无 strip / 无补换行 / 不丢字节 (tests/test_asis.py)
- 历史里非思考轮次 (没有 `reasoning_content` 字段) 渲染成 `<think></think>` + 正文, 与模板一致

## 5. 缓存目录: 输出 token 缓存 + 磁盘前缀缓存

- 缓存目录规则与 glm/qwen 相同: 必须是 (不存在且上级存在) / 空目录 / 有 cache.lock 的目录, flock 独占, 被占用时打印占用者 (/proc/locks) 并退出; tmp/ 启动时清空
- 输出 token 缓存 `output_tokens.sqlite3`: 每行 (文本 utf-8 的 sha256 → 生成时的 token 序列, 每个 3 字节小端), 生成结束 (含客户端断开) 时思考和正文各存一行
- build_tokens 时每段正文先查这个缓存, 命中就直接用生成时的 token 序列 (之前的结构文本单独分词): 解决 BPE 重新分词与生成序列不同的问题, 多轮的 prompt token 与上一轮实际算过的 KV 逐 token 一致, 也是磁盘前缀缓存命中输出点的前提

### 磁盘前缀缓存 (KV 落盘, src/cache.h)

整体与 [glm5.3-mixed](https://github.com/jtc1246/glm5.3-mixed) 相同 (写入/加载的线程结构、direct IO、失效覆盖、无清理), 本节只写 MiMo 的差异:

- **缓存点**: 每个 `<|im_end|>` 之前 (消息边界, mimo.py cache_plan); 例外: 同一轮函数调用的多个 tool 结果块是**一个缓存段**, 中间的 `<|im_end|>` 不是点 (build_tokens 的 skip_out)。输出缓存点 = prompt + 输出 (不含结束 token, 它没算进 KV): 下一轮 prompt 里的 `<|im_end|>` 正好接在这个位置, 所以**任何结束方式 (正常 / 长度上限 / 客户端断开) 都会写输出点**, 配合输出 token 缓存精确还原, 下一轮可整体命中 (调用轮以 `<|im_end|>` 结束, 同样适用)
- **媒体**: key 序列化时每个媒体块 (结构 + 时间戳 + 占位的整块 token) 换成 `int32 [-1, token 数]` + 原始字节 sha256 (32 字节) — 占位 token 的 embedding 由媒体内容决定, 同样的 token 布局不同内容必须区分开。媒体没有自己的缓存点, 与所在的 user 消息同一段; 命中段内的媒体不需要 embedding 注入 (prefill 从命中位置开始, 注入自动跳过之前的占位)
- **目录格式版本**: `<dir>/version` 文件 (当前内容 `2`), mimo.py init 时在加载权重前校验: 版本不一致、或没有 version 文件但目录里已有缓存条目 (两位十六进制子目录) 时**直接退出** — 盘上布局变更不向后兼容 (如旧格式把 SWA 窗口放在 kvcache.bin 头部预留区, 新代码按新偏移读会把它加载成错位的垃圾 KV, 输出完全损坏), 旧缓存目录只能删掉重建; 全新 (空) 目录首次使用时自动写入 version。以后每次改动盘上布局必须递增该版本
- **目录/文件** (结构与 qwen 相同, 只是没有压缩步): 每点一个目录 `<dir>/ab/cd/<64 hex key>`: `metadata.txt` (文本, 最后写, 末行 END 才有效; 含模型标识, 不一致视为无效) + `kvcache.bin` (本段全注意力层 KV, direct IO: 子段依次存放, 大输入段按 8192 token 切, 输出按 1024 token 增量追加, 每块补齐 4096; 每 token 27200B, Q8_0 四平面) + 可选 `state.bin` (SWA 窗口块, Q8_0 原字节, ≤20.9MB)。**state.bin 可以被外部删掉省盘**: 读取按文件实际存在判定 (不只看 metadata), 删掉后该点只是不能再当命中终点 (回退到前一个有 state 的点), 它的 KV 作为链中间段照常可用; 之后的请求若按写入规则选中该点, **只补写 state.bin** (kvcache.bin / metadata 不动; 仅限命中点及之后、本次重算过的点), 下一次命中即恢复
- **SWA 层** (60 层, 16384 槽环形, 窗口 128): 从位置 pos 继续需要 [pos-128, pos) 的窗口行, 窗口块 = 该点的完整窗口 min(pos, 128) 行 (跨段自包含, ≤20.9MB ≈ 768 token 的子段字节)。**按 qwen 的 state 稀疏规则保存 (阈值 1024/256, qwen 是 2048/512, 其余相同)**: 所在 1024 块 (按 pos-1) 内的第一个缓存点写 (首点恒写); prompt 最后一个点和输出点另外在距上一个有窗口的点 ≥256 时也写; 已有效存在的点不重写也不补 (metadata 的 swa_rows, 0 = 没写)。**命中 = 链有效前缀内从后往前第一个自身有窗口块的点** (KV 每点都有, 无窗口的点不能作继续点), 之后的 KV 段重算重写 (回退 <1024+256 token); 窗口块只加载命中终点那一个。拷出安全性由环形容量保证: 16384−128 的余量 ≥ 点在 chunk 对结束后拷出的最大滞后 8191, prefill 照常跑满 chunk, 不需要在缓存点处截断; 输出点在结束时拷, 末尾 128 行永远是最新写入
- **一致性**: KV 盘上按量化字节原样往返 (加载回的字节与写入时逐位相同, 还原本身无损); 首次请求开不开缓存输出逐 token 一致 (写盘不改计算); 命中路径自身确定 (同请求两次命中逐 token 一致, tests/test_prefix_cache.py)。**命中后的生成与"同一 prompt 从头重算"不保证一致, 实测差异远超 ULP 级** (2026-12-23 teacher-forced 对拍): 命中输出点复用的是上一轮 **decode 路径逐 token 写的 KV**, 与整条 prompt 批量 prefill 算出的 KV 有系统差异 (prefill fp16 / decode W2A8 两套实现, 且任何 ULP 级扰动经几百 token 的 KV 链级联放大, ~800 token 已缓存段 KV rms ~6e-2), 贪心约 5% 的位置翻转到 top 几名内的另一个 token; 多数是合理同义替换, 但 2.625bpw 模型边际很脆 (干净路径 top1-top2 <0.7 的位置占 ~24%, 坏 token 偶尔进前几名), 翻转踩中坏 token 时表现为个别错字。**这不是缓存实现的 bug**: 命中还原态与"同一会话里 decode 完上一轮直接续写"逐位一致; 对照实验显示逐 token prefill vs 批量 prefill、decode 注意力 f16/f32 等任何计算路径差异都产生同量级翻转, A8 并非特定元凶。根治只能提高权重位宽。当前按现状接受, 不做修改; 完整调查与数据见 [notes/cache_hit_divergence.md](../notes/cache_hit_divergence.md)
- **usage** (字段与 qwen 相同, 所有字段始终存在, 没有缓存时为 0): `prompt_tokens_details` = {cached_tokens (命中), uncached_tokens, cache_written_tokens (输入新写入的 KV token 数, 只到最后一个输入缓存点, 之后的 prompt 末尾算在输出缓存点里), cache_written_states (输入部分新写入的 SWA 窗口块数, 含补写)}, `completion_tokens_details` = {cache_written_states (输出缓存点写入的窗口块数, 0 或 1)}; 写入数是实际写成功的
- **回退 (自定义采样的 enable_backward)**: 输出点 key 在结束时用最终 token 序列一次算出 (不依赖生成过程), 输出 KV 追加以"已确认位置"为参数 (`cache_out_flush(min(G_pos, base + committed))`, 已确认的不会再被回退); SWA 窗口块只在结束时拷 (此时全部确认), 回退不会污染磁盘缓存

## 6. 测试

tests/ 下: `test_tok.py` (tokenizer 对比), `test_template.py` (build_tokens vs 官方模板渲染, 含 tools 块/历史调用/tool 结果), `test_tools.py` (函数调用单元: 三层重建/best-effort 解析/请求校验/Decoder 分流/缓存段合并), `test_continue.py` (续写 token 级验证), `test_tokdb.py` (输出 token 缓存), `test_asis.py` (原样文本往返), `test_prefix_cache.py` (磁盘前缀缓存端到端: 媒体 plan + 写入/命中/短消息 SWA 窗口拼接/大段/长输出, 直接加载引擎), `test_sample.py` (host 统计快路径 vs 全量路径逐 seed 一致 + numpy 语义参考, 不需要引擎但加载 so 需要 CANN 环境), `test_sample_gpu.py` (GPU 统计快路径 vs 全量, 需要引擎), `test_mm_units.py` (多模态离线: 自实现 mel/重采样的信号学验证 + 图片 token 数 vs 官方估算 + server 层媒体解析/各种 400, 塔用桩), `test_mm_media.py` (媒体转换端到端: 加载三个塔, ffmpeg 合成音视频, token 布局/数量/缓存往返与 mtime), `test_server.py --base http://127.0.0.1:8000/v1` (端到端: 思考/非思考、流式、seed、多轮还原、续写、400、并发排队), `test_mm_server.py` (多模态端到端: 红色圆形图/正弦音频/testsrc 视频的真实问答 + 媒体缓存), 自定义采样四件套 `test_wasm_sampler.py` / `test_wasm_output.py` / `test_user_action.py` / `test_backward.py` (见 [custom_sampler.md](custom_sampler.md) 测试节, 需要服务带 `--sampler-rootfs`)。
