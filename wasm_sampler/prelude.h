// 自定义采样 (wasm) 的预置头文件: 服务端编译用户代码时用 -include 强制包含在最前面, 用户只需实现 sampler_init 和 sample
// 用户代码由 wasi-sdk 编译成 wasm32, 不允许任何导入 (不能调用 printf 等需要 WASI 的函数), 在服务端 WAMR 解释器里运行
// 每个请求一个新实例: 先调用一次 sampler_init, 之后每生成一个 token 调用一次 sample; 全局变量在一个请求内保持, 不跨请求
#ifndef MS_PRELUDE_H
#define MS_PRELUDE_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <new>

// libc++ 的断言失败 / operator new 默认实现会经 fprintf(stderr) 引入 WASI 导入, 这里替换成直接 trap (运行时报 unreachable)
namespace std { inline namespace _LIBCPP_ABI_NAMESPACE { // 不用 _LIBCPP_BEGIN_NAMESPACE_STD: 它会给函数加 abi_tag / hidden, 与 <__verbose_abort> 里的声明不一致
[[noreturn]] _LIBCPP_OVERRIDABLE_FUNC_VIS void __libcpp_verbose_abort(const char*, ...) noexcept { __builtin_trap(); }
} }
void* operator new(size_t n) {
    void* p = malloc(n ? n : 1);
    if (!p) __builtin_trap();
    return p;
}
void* operator new[](size_t n) { return operator new(n); }
void* operator new(size_t n, const std::nothrow_t&) noexcept { return malloc(n ? n : 1); }
void* operator new[](size_t n, const std::nothrow_t&) noexcept { return malloc(n ? n : 1); }
void* operator new(size_t n, std::align_val_t a) {
    void* p = aligned_alloc((size_t)a, (n + (size_t)a - 1) / (size_t)a * (size_t)a + (size_t)a * !n); // aligned_alloc 要求大小是对齐的整数倍
    if (!p) __builtin_trap();
    return p;
}
void* operator new[](size_t n, std::align_val_t a) { return operator new(n, a); }
void operator delete(void* p) noexcept { free(p); }
void operator delete[](void* p) noexcept { free(p); }
void operator delete(void* p, size_t) noexcept { free(p); }
void operator delete[](void* p, size_t) noexcept { free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { free(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { free(p); }

const int MS_VOCAB = 152576; // logits 个数, 含控制 token 和输出层填充位
const int MS_N_TEXT = 151643; // 普通文本 token 是 [0, MS_N_TEXT)
const int MS_END_OF_TEXT = 151643, MS_IM_END = 151645, MS_AUDIO_EOD = 151672; // 三个结束 token (状态 0 可返回, 结束本次生成)
const int MS_THINK = 151667, MS_THINK_END = 151668; // <think> </think>
const int MS_TOOL_CALL = 151657, MS_TOOL_CALL_END = 151658; // <tool_call> </tool_call> (函数调用的边界; 块内的 <function=/<parameter= 是普通文本)

// 返回值的合法性 (服务端检查, 不合法则请求报错), 状态机与服务端一致, 状态: 0 正文, 1 思考前 (第一个 token 必须是 <think>), 2 思考中, 3 调用块内, 4 刚出 </tool_call>
// sampler_init 的 think_state 是初始状态 (0 正文 / 正文续写, 1 思考模式从头, 2 思考中续写), 之后需要自己跟踪 (每返回一个 token 后 update)
// 何时结束思考、何时结束生成完全由用户决定, 没有额外的结束信号; 不返回结束 token 就一直生成到上下文用完
inline bool ms_allowed(int id, int think_state) { // 非工具调用模式 (状态 0 / 1 / 2) 的合法集合
    if (think_state == 1) return id == MS_THINK;
    if (think_state == 2) return (id >= 0 && id < MS_N_TEXT) || id == MS_THINK_END;
    return (id >= 0 && id < MS_N_TEXT) || id == MS_END_OF_TEXT || id == MS_IM_END || id == MS_AUDIO_EOD;
}
struct MsState { // 完整状态机 (含工具调用, 与服务端一致); sampler_init 里: s = think_state, tools = is_tool_call_mode
    int s = 0;
    bool tools = false;
    void update(int t) {
        if (s == 1) s = 2;
        else if (s == 2 && t == MS_THINK_END) s = 0;
        else if (s == 3 && t == MS_TOOL_CALL_END) s = 4;
        else if (t == MS_TOOL_CALL) s = 3; // 正文 (tools 时) / 刚出 </tool_call> 两种状态可进调用块
    }
    bool allowed(int id) const { // 当前可返回的集合
        bool text = id >= 0 && id < MS_N_TEXT;
        if (s == 1) return id == MS_THINK; // 思考模式第一个 token 固定 <think>
        if (s == 2) return text || id == MS_THINK_END; // 思考中不能直接结束
        if (s == 3) return text || id == MS_TOOL_CALL_END; // 调用块内: 文本直到 </tool_call>, 不能结束
        if (s == 4) return id == MS_TOOL_CALL || id == MS_IM_END; // 刚出 </tool_call>: 下一个调用或 <|im_end|> 二选一
        return text || id == MS_END_OF_TEXT || id == MS_IM_END || id == MS_AUDIO_EOD || (tools && id == MS_TOOL_CALL);
    }
};
inline float ms_half_to_float(uint16_t h) { // IEEE fp16 -> float (含非规格化数、inf、nan)
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 31) f = s | 0x7f800000 | (m << 13);
    else if (e) f = s | ((e + 112) << 23) | (m << 13);
    else if (!m) f = s;
    else {
        for (e = 113; !(m & 0x400); e--) m <<= 1; // 非规格化数: 规格化后指数相应减小
        f = s | (e << 23) | ((m & 0x3ff) << 13);
    }
    return __builtin_bit_cast(float, f);
}

const int MS_OUT_CAP = 4 << 20; // 自定义输出缓冲 4MB (额度之外的硬上限)

// 用户实现:
// sampler_init: 每个请求开始时调用一次; think_state: 初始状态 (0 正文 / 正文续写, 1 思考模式从头: 第一个 token 必须返回 MS_THINK, 2 思考中续写); is_tool_call_mode: 本次是否允许函数调用 (请求带 tools); custom_data: 请求的 sampler_data (base64 解码后), 没有时为 nullptr / 0, 整个请求内有效
// sample: 每步调用一次, data 是本步的 MS_VOCAB 个 logits (float32 原始输出, 小端), 返回本步的 token
// out / out_len: 自定义输出 (二进制, 服务端 base64 返回给客户端): 往 out 写数据并把字节数写进 out_len (每次调用前被清零, 不写就是没有输出)
// 额度: sampler_init 1MB, 之后每个 token 2*(MS_VOCAB+1000) 字节, 没用完的累积; 单次写入超过剩余额度或 4MB 缓冲, 本请求报错
void sampler_init(int think_state, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len);
int sample(void* data, void* out, int& out_len);

#ifdef MS_USER_ACTION // 只有请求的 sample_options.enable_user_action 为 true 时服务端才定义它 (否则用到下面的函数编译失败); 此时 sample 没有超时
// 用户交互: 把 data 发给客户端 (websocket 消息 request_user_action), 阻塞到从接收队列取到客户端的一条消息 (user_response), 写进 result; 只能在 sample 里调用 (sampler_init 里调用请求报错)
// 返回 0: 成功, result_size = 消息字节数; -1: 消息比 result_buf_size 大, 这条消息被丢弃 (已从队列拿掉), result_size = 它的字节数 (本次的 data 已经发出); -2: 客户端还没连上 websocket, 什么都没发
// 客户端的消息按到达顺序排队, 可以提前发, 不按 id 匹配; 没有超时; 任何一个连接断开 (客户端关闭、连接出错、发送出错) 则整个请求取消, 服务端关闭另一个连接 (正在阻塞的调用不再返回, wasm 直接终止)
__attribute__((import_module("env"), import_name("get_user_action"))) int get_user_action(void* data, uint64_t data_len, void* result, uint64_t result_buf_size, uint64_t& result_size);
__attribute__((import_module("env"), import_name("ms_time_us"))) uint64_t ms_time_us(); // 单调时钟 (微秒), 任何时候可用
__attribute__((import_module("env"), import_name("ms_sleep_us"))) void ms_sleep_us(uint64_t us); // 睡眠, 只能在 sample 里调用; 请求取消时 wasm 直接终止
#endif

float ms_logits[MS_VOCAB];
uint8_t ms_output[MS_OUT_CAP];
int ms_output_len;

extern "C" {
__attribute__((export_name("ms_logits_ptr"))) float* ms_logits_ptr() { return ms_logits; }
__attribute__((export_name("ms_output_ptr"))) uint8_t* ms_output_ptr() { return ms_output; }
__attribute__((export_name("ms_output_len_ptr"))) int* ms_output_len_ptr() { return &ms_output_len; }
__attribute__((export_name("ms_alloc"))) void* ms_alloc(uint32_t n) { return malloc(n); } // 服务端用它在线性内存里放 custom_data
__attribute__((export_name("ms_init"))) void ms_init(int think, int tool_call, void* p, uint64_t n) {
    ms_output_len = 0; // 每次调用前清零, 不残留上一次的
    sampler_init(think, tool_call != 0, p, n, ms_output, ms_output_len);
}
__attribute__((export_name("ms_sample"))) int ms_sample() {
    ms_output_len = 0;
    return sample(ms_logits, ms_output, ms_output_len);
}
}

#endif
