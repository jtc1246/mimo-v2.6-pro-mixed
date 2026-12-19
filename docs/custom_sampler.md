# 自定义采样

请求里带一段 C++ 代码, 服务端编译成 wasm 后代替内置采样: 每生成一个 token 调用一次, 拿到本步的全部 logits, 自己决定输出哪个 token、何时结束思考、何时结束生成。整体与 glm5.3-mixed / qwen3.8_27b_reference 的自定义采样相同 (编译镜像通用), 差异: token 集合是 MiMo 的、三个结束 token、`sampler_init` 的第一个参数是 **int 的思考状态** (0 正文 / 1 思考模式从头 / 2 思考中续写; MiMo 的 `<think>` 由模型生成, 思考模式第一个 token 必须返回 `<think>`, bool 表达不了这三种状态)、超时是墙钟 (初始化 5s, 每次 sample 0.5s, 与 glm 相同)。

第一部分是使用方式, 第二部分是内部实现。

## 一、使用

### 1. 启用

需要两样资源: 编译 so 时的 WAMR 源码 (`WAMR_DIR`, 仓库内 [resources/WAMR-2.4.5.tar.gz](../resources/WAMR-2.4.5.tar.gz), 上游 [bytecodealliance/wasm-micro-runtime WAMR-2.4.5](https://github.com/bytecodealliance/wasm-micro-runtime/releases/tag/WAMR-2.4.5)), 运行服务时的编译镜像 `sampler_rootfs.tar` ([sampler_rootfs.tar.7z 下载](https://github.com/jtc1246/mimo-v2.6-pro-mixed/releases/download/wasm/sampler_rootfs.tar.7z), 用 `7z x` 解压; 与 glm / qwen 的镜像逐字节相同)。编译: 解压 WAMR 源码后 `WAMR_DIR=<源码目录> ./src/compile.sh` (不设置 WAMR_DIR 时 so 照常编译, 只是不支持自定义采样)。启动参数:

| 参数 | 说明 |
| --- | --- |
| `--sampler-rootfs <tar>` | 编译镜像, 不传则自定义采样不可用 |
| `--cache-dir <目录>` | 必须同时有; 编译结果缓存在 `<cache-dir>/wasm/` |
| `--wasm-tmp-dir <目录>` | 编译用的临时目录, 默认 `/dev/shm`, 每次编译约占 360MB, 用完删除 |

没有配置、镜像不存在、或 so 编译时没有 WAMR 时, 服务照常启动, 只有带 `sampler_cpp` 的请求报错。运行服务的机器需要 `tar`、`chroot`、`unshare` 命令和使用它们的权限。

### 2. API

在普通的 `POST /v1/chat/completions` 请求里加两个字段, 其余用法不变 (messages、`enable_thinking`、tools、`stream` 等):

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sampler_cpp` | string | C++ 源码, 最多 1MB (utf-8) |
| `sampler_data` | string, 可选 | base64, 解码后最多 1MB, 原样交给 `sampler_init` (`custom_data`); 只能和 `sampler_cpp` 一起用 |

- 有 `sampler_cpp` 时内置采样不起作用: `temperature`、`seed` 等都被忽略, 随机数需要自己生成 (种子可以放在 `sampler_data` 里)
- 自定义采样与多模态输入可以同时用 (媒体只影响 prompt, 不影响采样)
- **自定义输出** (采样代码写进 `out` 的二进制, 见下一节) 以 base64 原样返回, 没写就是空字符串; 没有 `sampler_cpp` 的请求完全没有这些字段:
  - 非流式: 响应顶层 `sampler_init_output` (string, `sampler_init` 的输出) 和 `sampler_outputs` (string 数组, 每个 token 一条, 条数等于 `usage.completion_tokens`)
  - 流式: 每个 token 的 chunk 顶层带 `sampler_output`; `sampler_init` 的输出作为 `sampler_init_output` 挂在**第一个 token 的 chunk** 上 (不单独造消息, 依赖消息数统计 token 数的客户端不受影响); 开头的 role 预告 chunk 和收尾 chunk 没有这些字段
- 返回格式与普通请求相同: 开 thinking 时 (默认开) `<think>` 和思考结束 token 之间的内容在 `reasoning_content`, 之后在 `content`; 以结束 token 结束时 `finish_reason` 是 `stop`, 上下文用完是 `length`, 函数调用是 `tool_calls`; `usage` (含前缀缓存统计) 照常
- 出错时 (编译失败、函数缺失或签名不对、运行时越界 / 超时 / trap、返回值不合法): 非流式返回 400 `{"error": {"message": "..."}}`; 流式在已经发出的 token 之后发一个 `data: {"error": {...}}` 事件。错误信息里有编译器输出或出错原因, 以及出错前已生成的 token 数
- 相同源码 (字符串完全相同) 只编译一次, 之后直接用缓存; 第一次编译约 0.3~2s

### 3. 代码怎么写

实现两个函数:

```cpp
void sampler_init(int think_state, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len);
int sample(void* data, void* out, int& out_len);
```

- `sampler_init`: 每个请求开始时调用一次。`think_state` 是初始状态: 0 正文 (不开 thinking / 正文续写), 1 思考模式从头 (**第一个 token 必须返回 `MS_THINK`**), 2 思考中续写; `is_tool_call_mode` 是本次是否允许函数调用 (请求带 tools, 可返回 `<tool_call>` 等边界 token, 集合按状态机, 见 prelude 的 `MsState`, 状态需要自己维护); `custom_data` / `custom_data_len` 是 `sampler_data` 解码后的二进制, 整个请求内有效, 不传时是 nullptr / 0
- `out` / `out_len`: 自定义输出通道 (返回给客户端, 见上面的响应字段)。`out` 是固定的 4MB 缓冲 (加载时就在, 调用之间不清零), 往里写任意二进制 (可以含 `\0`) 并把字节数写进 `out_len` 即可; `out_len` 每次调用前被清零, 不写就是没有输出。**额度**: `sampler_init` 1MB, 之后每个 token `2 * (MS_VOCAB + 1000)` 字节 (正好够全词表 fp16 概率 + 2000 字节调试信息), 没用完的累积不作废。`sample` 单次写入超过剩余额度 (但没超 4MB 缓冲) 时: 本 token 照常返回, 其输出**截断到剩余额度**, 紧接着本请求以出错结束 (流式在该 token 的 chunk 之后发 error 事件); `sampler_init` 超额度则直接报错 (没有承载它输出的消息)。`out_len` 超过 4MB 缓冲或为负数是**输出本身不合法** (内容无从读取), 该次调用直接失败、token 不返回; 真往缓冲外写则是越界 trap
- `sample`: 每生成一个 token 调用一次 (包括第一个), `data` 是本步的 `MS_VOCAB` (152576) 个 logits, 每个是 float32 (引擎的原始输出, 小端); 返回本步的 token id
- 每个请求一个全新的实例: 全局变量从初值开始, 在请求内一直保持, 不跨请求。已经输出了哪些 token、当前的思考 / 工具状态、随机数状态、计数器等都由代码自己用全局变量维护 (服务端不再传入历史)
- 何时结束完全由代码决定: 返回三个结束 token 之一 (`MS_END_OF_TEXT` / `MS_IM_END` / `MS_AUDIO_EOD`) 结束生成; 思考中返回思考结束 token (`MS_THINK_END`) 结束思考、开始正文, 思考中不能直接结束 (要先结束思考)。没有其他结束信号, 也没有长度限制, 一直不返回结束 token 就生成到上下文用完
- 以下内容已自动包含 ([wasm_sampler/prelude.h](../wasm_sampler/prelude.h)), 不需要也不应该自己声明:
  - 常量 `MS_VOCAB` (152576)、`MS_N_TEXT` (151643)、`MS_END_OF_TEXT` (151643)、`MS_IM_END` (151645)、`MS_AUDIO_EOD` (151672)、`MS_THINK` (151667)、`MS_THINK_END` (151668)、`MS_TOOL_CALL` (151657)、`MS_TOOL_CALL_END` (151658)
  - `bool ms_allowed(int id, int think_state)`: 非工具调用模式下返回值是否合法 (见下面的 token 范围); `MsState`: 完整状态机 (含工具调用, 与服务端一致)
  - `float ms_half_to_float(uint16_t h)`: fp16 转 float (工具, 比如解析自己以 fp16 压缩的输出)
- 编译: wasm32 (wasi-sdk, clang, C++23, `-O2`, 无异常、无 RTTI)。可以 include 标准 C / C++ 头文件, 用 STL 容器和算法、`new` / `malloc`; 不能调用需要系统接口的函数 (printf、文件、time、clock 等), 用了会编译失败 ("编译结果有导入")
- `sample` 和 `sampler_init` 必须是普通的 C++ 函数, 签名完全一致; 不能写成 `extern "C"`, 参数或返回值类型不对会编译失败并提示要求的签名
- 运行限制: 内存最多 1GB; 超时是墙钟: 初始化 (全局构造函数 + `sampler_init`) 合计 5s, 每次 `sample` 0.5s; 超时、越界访问、`__builtin_trap` 都会让本请求出错

### 4. token 范围

状态机与服务端内置采样完全一致, 状态: 0 正文, 1 思考前, 2 思考中, 3 调用块内, 4 刚出 `</tool_call>` (后两个只在 `is_tool_call_mode` 时可达):

| id | 内容 |
| --- | --- |
| `[0, 151643)` | 普通文本 token (BPE 词表), 状态 0 / 2 / 3 可以返回 |
| 151643 | `<\|endoftext\|>`, 状态 0 可以返回: 结束本次生成 |
| 151645 | `<\|im_end\|>`, 状态 0 / 4 可以返回: 结束本次生成 (正常对话回复的结束方式) |
| 151672 | `<\|mimo_audio_eod\|>`, 状态 0 可以返回: 结束本次生成 |
| 151667 | `<think>`, 只有状态 1 (思考模式的第一个 token) 可以返回, 而且状态 1 **只能**返回它 |
| 151668 | `</think>` 思考结束, 只有状态 2 (思考中) 可以返回 |
| 151657 / 151658 | `<tool_call>` / `</tool_call>`, `is_tool_call_mode` 时按状态机可返回 (0 / 4 可开调用, 3 内文本直到 `</tool_call>`; 块内的 `<function=` / `<parameter=` 是普通文本) |
| 151643 ~ 151674 中的其余 | 控制 token (`<\|im_start\|>`、媒体占位等), 不能返回 |
| `[151675, 152576)` | 输出层的填充位, 没有对应的 token, 不能返回 |

`data` 里 152576 个位置都有值 (填充位的 logits 没有意义)。返回其他值, 或在当前状态下返回不在集合里的 token, 本请求报错 (与内置采样的可采样集合相同)。`ms_allowed(id, think_state)` 是非工具调用模式 (状态 0 / 1 / 2) 的这条规则; `MsState` (成员 `s` / `tools`, 方法 `update(t)` / `allowed(id)`) 是完整状态机, 状态都需要自己维护 (初值 = `sampler_init` 的两个参数, 每返回一个 token 后 `update`)。

普通文本 token 是 byte-level BPE: 一个 token 是若干字节, 一个汉字 (3 字节) 可能被拆在两个 token 里。要按内容挑选 token (比如禁用某种文字) 时, 在客户端用仓库的 `mimo_tok` 查每个 id 的字节: `mimo_tok.load("tokenizer.json")` 之后 `mimo_tok.token_bytes(id)`; 文本转 id 用 `mimo_tok.encode(text)` (只产生普通文本 token)。

### 5. 样例

下面的 python 例子都用这个函数发请求 (只用标准库; `model` 会被忽略):

```python
import json, base64, struct, urllib.request, urllib.error

def chat(question, sampler_cpp, sampler_data=b"", thinking=False, base="http://127.0.0.1:8002/v1"):
    body = {"messages": [{"role": "user", "content": question}], "enable_thinking": thinking, "sampler_cpp": sampler_cpp}
    if sampler_data:
        body["sampler_data"] = base64.b64encode(sampler_data).decode()
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return json.load(e) # 400: {"error": {"message": ...}}
```

#### 5.1 贪心

每步取 logit 最大的合法 token (思考模式第一步合法集合只有 `<think>`, 自动就是它):

```cpp
// 样例: 贪心
int G_s = 0; // 思考状态 (0 正文 / 1 思考前 / 2 思考中)

void sampler_init(int think_state, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) { G_s = think_state; }

int sample(void* data, void* out, int& out_len) {
    const float* h = (const float*)data;
    int best = -1;
    float bv = 0;
    for (int i = 0; i < MS_VOCAB; i++) {
        if (!ms_allowed(i, G_s)) continue;
        float v = h[i];
        if (best < 0 || v > bv) best = i, bv = v;
    }
    if (G_s == 1) G_s = 2;
    else if (G_s == 2 && best == MS_THINK_END) G_s = 0;
    return best;
}
```

```python
r = chat("用一句话介绍一下北京。", GREEDY)
print(r["choices"][0]["message"]["content"])
```

#### 5.2 top-k + 温度 + 随机种子

完整代码见 [wasm_sampler/examples/top_k.cpp](../wasm_sampler/examples/top_k.cpp): top-k 20、温度 0.7、对已输出 token 的 presence penalty 1.5, 自己实现 splitmix64 随机数, 种子是 `sampler_data` 的前 8 字节 (状态用 prelude 的 `MsState` 维护)。同一个种子输出相同:

```python
r = chat("用一句话介绍一下北京。", open("wasm_sampler/examples/top_k.cpp").read(), struct.pack("<Q", 12345))
```

#### 5.3 限制思考长度

思考超过给定的 token 数就强制结束思考 (`sampler_data` 是 int32 小端的上限), 其余同贪心:

```cpp
// 样例: 限制思考长度
#include <cstring>

int G_s = 0;
int G_budget = 0, G_n = 0; // 思考 token 上限, 已生成的思考 token 数

void sampler_init(int think_state, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_s = think_state;
    if (custom_data_len >= 4) memcpy(&G_budget, custom_data, 4);
}

int sample(void* data, void* out, int& out_len) {
    if (G_s == 2 && G_n >= G_budget) {
        G_s = 0;
        return MS_THINK_END;
    }
    const float* h = (const float*)data;
    int best = -1;
    float bv = 0;
    for (int i = 0; i < MS_VOCAB; i++) {
        if (!ms_allowed(i, G_s)) continue;
        float v = h[i];
        if (best < 0 || v > bv) best = i, bv = v;
    }
    if (G_s == 2) G_n++;
    if (G_s == 1) G_s = 2; // 第一个 token 是 <think>
    else if (G_s == 2 && best == MS_THINK_END) G_s = 0;
    return best;
}
```

```python
r = chat("一个三位数, 各位数字之和是 16, 百位比个位大 3, 十位是 5, 求这个数。", BUDGET, struct.pack("<i", 64), thinking=True)
print(r["usage"]["completion_tokens"], r["choices"][0]["message"]["content"]) # 思考在第 64 个 token 处截断, 正文照常
```

#### 5.4 输出指定内容

按 `sampler_data` 里的 token 序列 (int32 小端) 逐个返回, 用完返回结束 token (开 thinking 时序列开头要有 `<think>`、中间要有思考结束 token, 否则违反状态机报错)。输出的文本与给定文本逐字节相同 (可以用来构造固定回复、测试客户端):

```cpp
// 样例: 输出指定内容
const int* G_tok = nullptr;
uint64_t G_n = 0, G_i = 0;

void sampler_init(int think_state, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_tok = (const int*)custom_data;
    G_n = custom_data_len / 4;
}

int sample(void* data, void* out, int& out_len) { return G_i < G_n ? G_tok[G_i++] : MS_IM_END; }
```

```python
import mimo_tok
mimo_tok.load("/path/to/tokenizer.json")
ids = mimo_tok.encode("你好，世界！")
r = chat("随便说点什么", REPLAY, b"".join(struct.pack("<i", t) for t in ids))
print(r["choices"][0]["message"]["content"]) # 你好，世界！
```

开 thinking 时序列是 `[151667] + 思考 token + [151668] + 正文 token`, `<think>` / 思考结束之间的进 `reasoning_content`, 之后的进 `content`。

#### 5.5 输出全词表概率和调试信息

完整代码见 [wasm_sampler/examples/dump_probs.cpp](../wasm_sampler/examples/dump_probs.cpp): 贪心采样, 每步把全词表 softmax 概率 (fp16, `MS_VOCAB*2` 字节) 加一行调试文本写进 `out`, `sampler_init` 输出初始化信息; `sampler_data` 前 4 字节 (int32 小端) 是步数上限。客户端从 `sampler_outputs` (或流式的 `sampler_output`) base64 解码后按 fp16 解析:

```python
import numpy as np
r = chat("用一句话介绍一下北京。", open("wasm_sampler/examples/dump_probs.cpp").read(), struct.pack("<i", 8))
print(base64.b64decode(r["sampler_init_output"]).decode()) # init: think=0 data_len=4
for o in r["sampler_outputs"]:
    raw = base64.b64decode(o)
    probs = np.frombuffer(raw[:152576 * 2], dtype=np.float16) # 全词表概率, 和 ≈ 1
    print(raw[152576 * 2:].decode(), "sum=", probs.sum()) # |step=0 tok=... p=...
```

#### 5.6 常见错误

| 写法 | 结果 |
| --- | --- |
| 没写 `sample`, 或写成 `int sample(float*)` | 编译失败: "缺少 int sample(void* data, void* out, int& out_len) 的定义" |
| `sampler_init` 第一个参数写成 bool (glm/qwen 的签名) | 编译失败: "缺少 void sampler_init(int think_state, ...) 的定义" |
| `float sample(void*)` | 编译失败: "返回值类型不对" |
| 调用 printf / time | 编译失败: "编译结果有导入" |
| `sample` 死循环 | "sample 超时 (超过 0.5s)" |
| `sampler_init` / 全局构造死循环 | "初始化超时 (全局构造 + sampler_init 合计超过 5s)" |
| 访问越界 / `__builtin_trap()` | "out of bounds memory access" / "unreachable" |
| 返回 `<\|im_start\|>` (151644) 等控制 token | "sample 返回了不允许的 token 151644" |
| 非 thinking 模式返回思考结束 token | "sample 返回了不允许的 token 151668" |
| 思考模式第一个 token 不是 `<think>` | "sample 返回了不允许的 token ... (当前位置只允许特殊 token 151667)" |
| 思考中直接返回结束 token | "sample 返回了不允许的 token 151645 ..." |

### 6. 用户交互 (sample_options.enable_user_action)

让 `sample` 把信息发给客户端、等客户端回复后再继续, 比如每一步能自己判断就自己选, 判断不了就把候选交给用户选。OpenAI 接口本身完全不变 (请求、响应、流式格式都一样), 外部看来只是一个 sample 很慢的采样器。

**开启**: 在带 `sampler_cpp` 的请求里加 `"sample_options": {"enable_user_action": true}` (必须是 bool, 没有 `sampler_cpp` 时 400)。只有开启时 prelude 才声明下面三个函数, 否则用到它们编译失败; 也只有开启时 `sample` 没有任何超时 (墙钟 0.5s 取消; `sampler_init` 的限制不变)。

```cpp
int get_user_action(void* data, uint64_t data_len, void* result, uint64_t result_buf_size, uint64_t& result_size);
uint64_t ms_time_us();         // 单调时钟 (微秒), 任何时候可用
void ms_sleep_us(uint64_t us); // 睡眠, 只能在 sample 里调用
```

- `get_user_action`: 把 `data` 发给客户端, 阻塞到从接收队列取到客户端的一条消息, 写进 `result`。只能在 `sample` 里调用 (在 `sampler_init` 里调用请求报错), 一轮里调用次数不限, 每次调用都先发出一条请求
  - 返回 `0`: 成功, `result_size` = 消息字节数
  - 返回 `-1`: 消息比 `result_buf_size` 大, **这条消息被丢弃** (已从队列拿掉), `result_size` = 它的字节数; 本次的 `data` 已经发出
  - 返回 `-2`: 客户端还没连上 websocket, 什么都没发 (轮询到连上后第一次调用才发出一条)
- 客户端的消息按到达顺序进接收队列, 不按 id 匹配: 默认是一问一答, 但客户端可以提前发 (包括连上之后、wasm 还没调用 `get_user_action` 时), 之后的调用直接按顺序拿到; 服务端的请求消息照常发出, 发出后立刻从队列取, 有就立即返回
- 没有超时。任何一个连接断开 (客户端主动关闭、连接出错、服务端发送时出错) 或客户端消息不合法, 都是**整个请求取消**, 服务端立即关闭另一个连接 (openai 连接直接断开, 不再发 error 事件 / 正文; websocket 发关闭帧 1001, 原因是取消原因); 没有收到断开 / 出错通知的连接一律视为正常 (不加 keepalive 等额外检测)。正在阻塞的 `get_user_action` / `ms_sleep_us` 不再返回, 正在执行的 wasm (包括纯计算的死循环) 也被直接终止
- **`-2` 必须自己处理**: 请求刚开始时客户端可能真的还没连上 (prompt 短、算得快时很常见), 需要自己轮询, 用 `ms_time_us` / `ms_sleep_us` 控制等待, 等太久就返回一个不存在的 token 让请求报错:

```cpp
int ask(const void* d, uint64_t n, void* r, uint64_t cap, uint64_t& sz) { // 最多等客户端连上 30 秒
    uint64_t t0 = ms_time_us();
    while (true) {
        int rc = get_user_action((void*)d, n, r, cap, sz);
        if (rc != -2 || ms_time_us() - t0 > 30000000) return rc;
        ms_sleep_us(10000);
    }
}
// sample 里: if (ask(...) != 0) return -12345; // 不合法的 token, 请求报错结束 (注意回退模式下负数是回退, 用 1 << 30 这类正的非法值)
```

**websocket**:

- 响应头 `sampler-ws-url: ws://<请求的 Host>/sampler_ws/<32 位十六进制随机 id>`, 一开始就返回 (流式和非流式都是, 排队期间就已经有)
- 只能连接一次: 第二次连接、请求结束之后、不存在的 id 都是 404; 没有认证, id 对就行
- 都是文本帧 (JSON, 二进制数据用 base64): 服务端发 `{"type": "request_user_action", "data_base64": "..."}`, 客户端发 `{"type": "user_response", "data_base64": "..."}`; 其它内容视为不合法 (请求取消)
- 请求正常结束时服务端关闭 websocket (1000), 请求取消时 1001

**注意**:

- 非流式请求的响应头也是一开始就发出 (状态码 200, 没有 Content-Length, 连接关闭表示正文结束), 所以之后的出错 (wasm 出错、返回值不合法等) 只能是 **200 + `{"error": {...}}` 正文**, 不是 400 (取消则是直接断开连接); 发响应头之前的错误 (参数、编译失败) 仍是 400
- 阻塞期间引擎停在这一步, 与普通 sample 走完全相同的路径: 本引擎单序列, 一个请求阻塞时其它请求排队等待

```python
# 客户端示意 (websocket 用任意库, 这里假设 ws 有 send / recv 文本): 每收到一个请求就回一条消息
resp = requests.post(base + "/chat/completions", json={..., "sampler_cpp": src, "sample_options": {"enable_user_action": True}, "stream": True}, stream=True)
ws = websocket.create_connection(resp.headers["sampler-ws-url"])
# 另一个线程: for m in ws: req = base64.b64decode(json.loads(m)["data_base64"]); ws.send(json.dumps({"type": "user_response", "data_base64": base64.b64encode(answer(req)).decode()}))
for line in resp.iter_lines(): ...  # 与普通流式请求相同
```

### 7. 回退 (sample_options.enable_backward)

让 `sample` 撤回最近已经输出的若干个 token 再重新选。OpenAI 接口的内容和格式完全不变, 只是**只发出已经确认、不会再被回退的 token**, 所以发送进度会比生成慢。prelude (采样代码能用的接口) 不变。

**开启**: 带 `sampler_cpp` 的请求里加 `"sample_options": {"enable_backward": true, "backward_max_steps": 20}` (可与 `enable_user_action` 同时开):

| 字段 | 说明 |
| --- | --- |
| `enable_backward` | `true` 开启回退 |
| `backward_max_steps` | 最多回退的 token 数, 整数 1 ~ 100, 开启回退时**必须给** (建议 20); 也是确认的滞后量, 越大发送越慢、占用越多 |

没给 `backward_max_steps`、不是整数、超出 1 ~ 100, 或没开回退却给了它, 都是 400。

**回退**: `sample` 返回负数 `-n` 表示撤回最近 n 个 token (`sample` 的返回值是有符号 `int`, 负数本来不合法, 没有其它含义)。服务端撤回之后, **立即用回退后那个位置的 logits 再调用一次 `sample`** (与当初在这个位置拿到的逐位相同)。采样代码要自己维护状态 (比如自己记录的已输出 token 数要减 n)。

以下情况整个请求报错结束 (非流式 200 + error 正文, 流式 error 事件):

- 没开 `enable_backward` 却返回了负数
- n 超过 `backward_max_steps`
- n 超过当前可回退的数量: 可回退的只有还没确认的 token (见下), 所以也**不能越过使状态变化的 token** (`<think>`、思考结束 token、`<tool_call>` / `</tool_call>`)

**确认**: 一个 token 在以下任一情况确认, 确认后才发到 openai 接口 (流式逐个发出, 非流式本来就是最后一起返回), 也才写进前缀缓存:

- 它之后已经又生成了超过 `backward_max_steps` 个 token
- 它本身或它之后有使状态变化的 token
- 生成结束 (结束 token、上下文用完、出错、取消), 剩下的全部确认

**自定义输出**: 回退模式下 `out` 的内容**不进 openai 响应** (没有 `sampler_init_output` / `sampler_outputs` / `sampler_output` 字段), 而是每次 `sampler_init` / `sample` 返回后立即经 websocket 发出 `{"type": "sampler_output", "output_base64": "..."}`, 不等确认, 回退的那次调用也有。纯发送, 客户端不回复; 没连上时一直排队, 连上后一次发完。服务端不会主动把最新的 (未确认的) token 发到 websocket, 需要的话由采样代码自己写进输出。websocket 与用户交互共用同一个 (开了任意一种就有 `sampler-ws-url`), 按 `type` 区分; 消息顺序与调用顺序一致 (一次调用里先是它的 `request_user_action`, 返回后是它的 `sampler_output`); 断开规则相同: 任何一个连接断开都取消整个请求。

没有开用户交互时 `sample` 的超时照旧 (墙钟 0.5s)。

```cpp
// 样例 (backward_max_steps 20): 贪心, 生成到第 10 个 token 时撤回 4 个 (重新生成的结果与不回退时相同, 只是演示接口)
int G_k = 0; // 已输出的 token 数 (自己维护)
bool G_done = false;
void sampler_init(int, bool, void*, uint64_t, void*, int&) {}
int sample(void* data, void* out, int& out_len) {
    if (G_k == 10 && !G_done) {
        G_done = true;
        G_k -= 4;
        return -4; // 回退 4 个, 之后立即用输出了 6 个 token 时的 logits 再调用一次
    }
    if (G_k >= 30) return MS_IM_END;
    const float* h = (const float*)data;
    int b = 0;
    for (int i = 1; i < MS_N_TEXT; i++) if (h[i] > h[b]) b = i;
    G_k++;
    return b;
}
```

## 二、内部实现

涉及的文件: `server.py` (请求字段)、[wasm_sampler.py](../wasm_sampler.py) (编译和缓存)、[wasm_sampler/prelude.h](../wasm_sampler/prelude.h) (强制包含的头文件)、[src/wasm_sampler.h](../src/wasm_sampler.h) (运行时)、`src/mimo.cpp` (接入 gen_run)、[user_action.py](../user_action.py) (websocket, 与 glm / qwen 同一份)、[tests/test_wasm_sampler.py](../tests/test_wasm_sampler.py)。整体从 glm5.3-mixed 原样移植 (编译 / 运行时 / websocket / 回退机制相同, glm 的 [docs/custom_sampler.md](https://github.com/jtc1246/glm5.3-mixed/blob/main/docs/custom_sampler.md) 有完整说明), 这里只写 MiMo 的差异:

- **prelude 前缀是 `ms_`** (导出 `ms_logits_ptr` / `ms_output_ptr` / `ms_output_len_ptr` / `ms_alloc` / `ms_init` / `ms_sample`, 用户交互的 native 导入是 `env.get_user_action` / `env.ms_time_us` / `env.ms_sleep_us`), 常量是 MiMo 的 token 集合; 用户交互模式的宏是 `MS_USER_ACTION`
- **`sampler_init` 的第一个参数是 int 的思考状态** (0 / 1 / 2, 直接传引擎的 `think`): MiMo 的 `<think>` 由模型生成, 思考模式下第一个 token 必须是它 (状态 1), 续写可以直接从思考中开始 (状态 2), bool 表达不了; `ms_init` 导出相应是 `(int think, int tool_call, ptr, len)`
- **返回值检查** (`mimo.cpp` 的 `wasm_check`): 与内置采样共用同一个状态机 (0 正文 / 1 思考前 / 2 思考中 / 3 调用块内 / 4 刚出 `</tool_call>`), 每步的可采样集合 = (多数状态) 普通文本 + 状态对应的特殊 token; 思考 / 工具状态由服务端按实际输出维护
- **回退的"使状态变化的 token"** 是 `<think>` (状态 1→2)、思考结束 (2→0)、`<tool_call>` (→3)、`</tool_call>` (3→4)
- **回退与前缀缓存 (MiMo 特有的 SWA 环形层)**: KV (全注意力层和 SWA 环形槽) 都按位置存, 回退只是退回位置、之后原地覆盖, 没有需要恢复的递归状态 (qwen 的 DeltaNet 快照在这里不存在), logits 环 (最近 backward_max_steps + 1 个位置, 主机内存, 100 步约 61.6MB) 每步 memcpy 一份; 输出 KV 的定期落盘只写到已确认位置 (`cache_out_flush(min(G_pos, base + committed))`), SWA 窗口块只在生成结束的输出缓存点拷出 (此时全部已确认, 末尾 128 行就是终局), 所以回退不会污染磁盘缓存
- 编译镜像、缓存 key (`sha256(prelude + \0 + 源码)`)、WAMR 配置 (fast interpreter + thread-mgr, 墙钟看门狗)、输出 store / 额度、用户交互通道 (原子 + futex)、取消 / 断开语义都与 glm 相同

### 测试

需要服务带 `--sampler-rootfs` / `--cache-dir` (默认 base `http://127.0.0.1:8002/v1`):

- `tests/test_wasm_sampler.py`: 编译错误 / 签名提示 / 隔离 / 超时 / 越界 / 各种不合法返回值 (含思考模式第一个 token 不是 `<think>`) / 回放逐字节 / f32 贪心 vs 内置 temperature=0 / top_k 种子复现 / 并发排队; `--long` 另测生成到上下文用完
- `tests/test_wasm_output.py`: 输出通道 (全词表概率 + 调试串 / 流式一致 / 空输出 / 额度累积 / init 超额 / 超缓冲 / 截断语义 / 无字段)
- `tests/test_user_action.py`: 用户交互全套 (晚连 -2 轮询 / 逐步选 token / 提前发消息 / -1 丢弃 / 404 / init 里调用报错 / 各种断开取消 / 死循环打断 / 无超时 / 并发 / 发送阻塞时断开 / 竞争窗口)
- `tests/test_backward.py`: 回退全套 (参数检查 / 回退后 logits 逐位复现 / 重新生成一致 / 流式确认滞后 / 状态变化确认 (含 `<think>`) / 越界报错 / sampler_output 经 websocket / 晚连排队 / 跨输出落盘段的 1100 token / 满额回退 100)
