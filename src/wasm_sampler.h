#ifndef MIMO_WASM_SAMPLER_H
#define MIMO_WASM_SAMPLER_H

// 自定义采样 (移植自 glm5.3-mixed src/wasm_sampler.h): 请求带来的 wasm (用户 C++ 代码由 server 编译, 接口见 wasm_sampler/prelude.h) 在 WAMR 解释器里执行, 每个请求一个新实例
// 实例的生命周期: 加载 -> _initialize (全局构造) -> sampler_init(think_state, is_tool_call, custom_data, len) 一次 -> 每步 sample(f32 logits) 一次; 下一个请求前卸载
// 本 so 是 glibc 编译且单序列, 生成线程 (gen_loop) 是本 so 自己的 std::thread, WAMR 全部调用直接在生成线程执行 (与 glm 相同, 不需要 qwen 的 musl worker/futex)
// 超时是真实墙钟: 看门狗线程到点 wasm_runtime_terminate (需要 WAMR_BUILD_THREAD_MGR, 解释器在分支/调用处停下), 初始化 (全局构造到 sampler_init 返回) 5s, 每次 sample 0.5s
// 第一次加载模块时才初始化 WAMR 和看门狗线程, 不用自定义采样就不占任何资源; 编译时没有 WAMR (MIMO_WAMR 未定义) 时接口照常存在, 加载直接报错
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifdef MIMO_WAMR
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <immintrin.h>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include "wasm_export.h"
#endif

namespace {

// 用户交互 (请求的 sample_options.enable_user_action): sample 里的 get_user_action 经 python (websocket) 转给客户端; 每个槽一个通道 (本引擎单序列, 只有槽 0), 只用原子变量 + futex
// native (生成线程) 填好请求后阻塞; python 的服务线程直接读写 wasm 线性内存 (native 给出的地址, 阻塞期间 wasm 不运行, 线性内存不会变) 后标记完成
// st: 0 空闲 -> 1 已提交 -> 2 python 读写中 -> 3 请求已发给客户端、等客户端消息 -> 2 -> 4 完成 -> 0; 取消时 native 把 1 / 3 改成 5 (放弃) 后抛异常, 2 时等 python 做完
// 绑定 (python 在生成开始前) 到解绑 (生成完全结束后) 之间通道属于该请求; 已取消或未绑定时 native 一律抛异常终止 wasm, 不会卡住生成线程
namespace UserAction {

const uint32_t F_BOUND = 1, F_CONN = 2, F_CLOSED = 4, F_UA = 8, F_BACK = 16; // flags: 已绑定 (本次生成开了用户交互或回退) / websocket 已连上 / 请求已取消 / 用户交互模式 / 回退模式
const uint32_t S_IDLE = 0, S_POSTED = 1, S_BUSY = 2, S_WAIT = 3, S_DONE = 4, S_ABANDON = 5;

struct Chan {
    std::atomic<uint32_t> flags{0}, st{0};
    std::atomic<uint32_t> ev{0}; // 提交请求 / 取消 / 解绑时 +1, python 服务线程在上面等
    std::atomic<uint32_t> wk{0}; // 完成 / 取消 / 解绑时 +1, native (get_user_action / 睡眠) 在上面等
    std::atomic<uint32_t> stage{0}; // 0 初始化阶段, 1 输出阶段 (第一次 sample 起)
    std::atomic<uint32_t> oc{0}; // 回退模式: 每次调用的自定义输出发布后 / 解绑时 +1, python 的输出转发线程在上面等
    std::atomic<uint32_t> ld{0}; // 本次绑定的 wasm 已加载 (输出 store 已重置): 绑定时清零, 之前 store 里还是上一个请求的输出, 不能给转发线程读
    int bw_max = 0; // 回退模式: 请求的 backward_max_steps (绑定时写, 生成线程读)
    uint64_t req[4] = {}; // native 地址: data, data_len, result, result_buf_size
    int64_t ret = 0;
    uint64_t res_size = 0;
};
Chan G_chan[1];

long fx(std::atomic<uint32_t>& a, int op, uint32_t v, const timespec* ts = nullptr) { return syscall(SYS_futex, (uint32_t*)&a, op, v, ts, nullptr, 0); }
void bump(std::atomic<uint32_t>& a) {
    a.fetch_add(1);
    fx(a, FUTEX_WAKE_PRIVATE, INT_MAX);
}
bool dead(Chan& C) { // 未绑定或已取消: native 必须终止 wasm
    uint32_t f = C.flags.load();
    return !(f & F_BOUND) || (f & F_CLOSED);
}
void bind(int s, uint32_t f, int bw_max) { // f: F_UA / F_BACK 模式, F_CONN (绑定前 websocket 已连上), F_CLOSED (请求已取消: 加载时直接失败, 不做 prefill); bw_max: 回退模式的 backward_max_steps
    Chan& C = G_chan[s];
    C.bw_max = bw_max;
    C.st.store(S_IDLE);
    C.stage.store(0);
    C.ld.store(0);
    C.flags.store(F_BOUND | (f & (F_CONN | F_CLOSED | F_UA | F_BACK)));
    bump(C.ev);
}
void unbind(int s) {
    Chan& C = G_chan[s];
    C.flags.store(0);
    bump(C.ev);
    bump(C.wk);
    bump(C.oc);
}
bool close(int s) { // 取消 (只对已绑定的): 唤醒所有等待方; 返回是否已绑定
    Chan& C = G_chan[s];
    uint32_t f = C.flags.load();
    do {
        if (!(f & F_BOUND)) return false;
    } while (!C.flags.compare_exchange_weak(f, f | F_CLOSED));
    bump(C.ev);
    bump(C.wk);
    return true;
}
bool closed(int s) { return (G_chan[s].flags.load() & (F_BOUND | F_CLOSED)) == (F_BOUND | F_CLOSED); }
uint32_t wait(int s, uint32_t last) { // python: 等 ev 不再是 last, 返回新值
    Chan& C = G_chan[s];
    uint32_t e;
    while ((e = C.ev.load()) == last) fx(C.ev, FUTEX_WAIT_PRIVATE, e);
    return e;
}
uint32_t owait(int s, uint32_t last) { // python 输出转发线程: 等 oc 不再是 last, 返回新值
    Chan& C = G_chan[s];
    uint32_t e;
    while ((e = C.oc.load()) == last) fx(C.oc, FUTEX_WAIT_PRIVATE, e);
    return e;
}
uint32_t req(int s, uint64_t* o) { // python: 当前状态 + 请求的 4 个值 (状态先读, native 是先写请求再置 1)
    Chan& C = G_chan[s];
    uint32_t st = C.st.load();
    memcpy(o, C.req, sizeof(C.req));
    return st;
}
int cas(int s, uint32_t a, uint32_t b) { // 成功后唤醒 native: 它在 2 (python 读写中) 时取消了, 要等离开 2 才能放弃
    if (!G_chan[s].st.compare_exchange_strong(a, b)) return 0;
    bump(G_chan[s].wk);
    return 1;
}
void done(int s, int64_t ret, uint64_t size) {
    Chan& C = G_chan[s];
    C.ret = ret, C.res_size = size;
    C.st.store(S_DONE);
    bump(C.wk);
}

} // namespace UserAction

namespace WasmSampler {

const int VOCAB = 152576;

#ifdef MIMO_WAMR

const uint32_t WASM_STACK = 1 << 20; // 实例的 wasm 栈 (WAMR exec env)
const uint32_t POOL_BYTES = 1u << 30; // WAMR 内部分配的内存池, mmap 后按需占用物理内存
const int INIT_TIMEOUT_MS = 5000; // 初始化 (全局构造到 sampler_init 返回的全部 wasm 调用) 墙钟上限
const int SAMPLE_TIMEOUT_MS = 500; // 每次 sample 的墙钟上限
const uint64_t OUT_CAP = 4 << 20; // 自定义输出缓冲 (prelude 的 ms_output) 4MB
const uint64_t QUOTA_INIT = 1 << 20, QUOTA_TOK = 2 * (VOCAB + 1000); // 输出额度: sampler_init 1MB, 每 token 2*(词表+1000), 未用完累积
const uint64_t STORE_MAX = 48ull << 30; // 输出 store 预留上限 (virtual, 按需占物理内存; 1M ctx 的总额度理论值放不进内存, 截到这里)

int G_ready = 0; // 0 未初始化, 1 可用, 2 初始化失败 (只在生成线程用, 无并发)
char G_err[512] = {};
uint8_t* G_buf = nullptr; // wasm 字节副本 (WAMR 要求模块存续期间 buffer 一直有效)
size_t G_buf_cap = 0;
wasm_module_t G_mod = nullptr;
wasm_module_inst_t G_inst = nullptr;
wasm_exec_env_t G_env = nullptr;
wasm_function_inst_t G_f_sample = nullptr;
uint64_t G_a_logits = 0; // logits 缓冲在线性内存里的偏移 (memory.grow 后 native 地址可能变, 每次重新换算)
uint64_t G_a_out = 0, G_a_outlen = 0; // ms_output / ms_output_len 的偏移
// 自定义输出 store: 生成线程顺序追加 (mmap 预留, 永不搬移), python 线程以 G_n_calls 为发布点随机读; offs[i] = 第 i 次调用 (0 是 sampler_init) 的输出结束偏移
uint8_t* G_store = nullptr;
uint64_t G_store_cap = 0;
uint64_t* G_offs = nullptr;
uint32_t G_offs_cap = 0;
std::atomic<uint32_t> G_n_calls{0};
uint64_t G_quota = 0; // 剩余输出额度
char G_qerr[256] = {}; // 非空 = sample 输出超额被截断: 本 token 照常返回, 引擎在它之后以此报错结束
bool G_ua = false; // 当前实例是用户交互模式 (加载时通道带 F_UA): 允许 UA 导入, sample 没有超时
bool G_back = false; // 当前实例是回退模式 (加载时通道带 F_BACK): 每次输出发布后唤醒 python 转发线程
const uint32_t BACK_CALLS = 1u << 26; // 回退模式的调用次数上限 (回退会让调用次数多于 token 数; offs 表虚拟预留)
const char* UA_CANCELLED = "请求已取消 (websocket 或 openai 连接已关闭)";

namespace WasmSamplerInternal {

// 用户交互的 native 函数 (导入模块 env, 只有用户交互模式的模块能导入): 地址都是线性内存偏移, 自己检查范围; 出错用 wasm_runtime_set_exception 终止 wasm
int32_t n_get_user_action(wasm_exec_env_t env, uint32_t a_data, uint64_t n_data, uint32_t a_res, uint64_t cap, uint32_t a_size) {
    wasm_module_inst_t inst = wasm_runtime_get_module_inst(env);
    UserAction::Chan& C = UserAction::G_chan[(intptr_t)wasm_runtime_get_custom_data(inst)];
    if (!C.stage.load()) {
        wasm_runtime_set_exception(inst, "get_user_action 不能在 sampler_init 里调用");
        return -3;
    }
    if (!wasm_runtime_validate_app_addr(inst, a_data, n_data) || !wasm_runtime_validate_app_addr(inst, a_res, cap) || !wasm_runtime_validate_app_addr(inst, a_size, 8)) return -3; // 越界: validate 已设好异常
    if (UserAction::dead(C)) {
        wasm_runtime_set_exception(inst, UA_CANCELLED);
        return -3;
    }
    if (!(C.flags.load() & UserAction::F_CONN)) return -2;
    C.req[0] = (uint64_t)wasm_runtime_addr_app_to_native(inst, a_data), C.req[1] = n_data;
    C.req[2] = (uint64_t)wasm_runtime_addr_app_to_native(inst, a_res), C.req[3] = cap;
    C.st.store(UserAction::S_POSTED);
    UserAction::bump(C.ev);
    while (true) {
        uint32_t w = C.wk.load(), s = C.st.load();
        if (s == UserAction::S_DONE) break;
        if (UserAction::dead(C) && s != UserAction::S_BUSY && C.st.compare_exchange_strong(s, UserAction::S_ABANDON)) { // python 读写线性内存时 (2) 不能放弃, 等它做完
            wasm_runtime_set_exception(inst, UA_CANCELLED);
            return -3;
        }
        UserAction::fx(C.wk, FUTEX_WAIT_PRIVATE, w);
    }
    *(uint64_t*)wasm_runtime_addr_app_to_native(inst, a_size) = C.res_size;
    int32_t r = (int32_t)C.ret;
    C.st.store(UserAction::S_IDLE);
    return r;
}

uint64_t n_time_us(wasm_exec_env_t) {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}

void n_sleep_us(wasm_exec_env_t env, uint64_t us) {
    wasm_module_inst_t inst = wasm_runtime_get_module_inst(env);
    UserAction::Chan& C = UserAction::G_chan[(intptr_t)wasm_runtime_get_custom_data(inst)];
    if (!C.stage.load()) {
        wasm_runtime_set_exception(inst, "ms_sleep_us 不能在 sampler_init 里调用");
        return;
    }
    uint64_t ddl = n_time_us(env) + (us < (1ull << 50) ? us : (1ull << 50)); // 上限约 35 年, 防溢出
    while (true) {
        uint32_t w = C.wk.load();
        if (UserAction::dead(C)) {
            wasm_runtime_set_exception(inst, UA_CANCELLED);
            return;
        }
        uint64_t now = n_time_us(env);
        if (now >= ddl) return;
        timespec ts = {(time_t)((ddl - now) / 1000000), (long)((ddl - now) % 1000000 * 1000)}; // 相对超时; 取消时 wk 变化提前醒
        UserAction::fx(C.wk, FUTEX_WAIT_PRIVATE, w, &ts);
    }
}

NativeSymbol G_ua_syms[] = {
    {"get_user_action", (void*)n_get_user_action, "(iIiIi)i", nullptr},
    {"ms_time_us", (void*)n_time_us, "()I", nullptr},
    {"ms_sleep_us", (void*)n_sleep_us, "(I)", nullptr},
};

// 看门狗: 每次 wasm 调用 (初始化按整体) 前 arm, 返回后 disarm; 到点 wasm_runtime_terminate 中断执行, 已超时的调用即使赶在边界返回也按超时算
std::mutex G_wd_mu;
std::condition_variable G_wd_cv;
wasm_module_inst_t G_wd_inst = nullptr; // 非空 = 计时中
std::chrono::steady_clock::time_point G_wd_ddl;
bool G_wd_fired = false;

void wd_loop() {
    std::unique_lock<std::mutex> lk(G_wd_mu);
    for (;;) {
        G_wd_cv.wait(lk, [] { return G_wd_inst != nullptr; });
        if (G_wd_cv.wait_until(lk, G_wd_ddl, [] { return G_wd_inst == nullptr; })) continue; // 调用按时返回, 已解除
        wasm_runtime_terminate(G_wd_inst); // 超时: 解释器在下一个分支/调用处以 "terminated by user" 停下
        G_wd_fired = true;
        G_wd_inst = nullptr;
    }
}

void wd_arm(int ms) { // ms < 0: 不限时 (用户交互模式的 sample), 只登记实例供取消时打断
    std::lock_guard<std::mutex> lk(G_wd_mu);
    G_wd_inst = G_inst;
    G_wd_fired = false;
    G_wd_ddl = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms < 0 ? 3153600000000ll : ms); // 100 年
    G_wd_cv.notify_all();
}

bool wd_disarm() { // 返回是否已超时
    std::lock_guard<std::mutex> lk(G_wd_mu);
    G_wd_inst = nullptr;
    G_wd_cv.notify_all();
    return G_wd_fired;
}

bool start() { // 第一次加载时: 初始化 WAMR + 看门狗线程
    if (G_ready) return G_ready == 1;
    RuntimeInitArgs args;
    memset(&args, 0, sizeof(args));
    void* pool = mmap(nullptr, POOL_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    args.mem_alloc_type = Alloc_With_Pool;
    args.mem_alloc_option.pool.heap_buf = pool;
    args.mem_alloc_option.pool.heap_size = POOL_BYTES;
    args.running_mode = Mode_Interp;
    bool ok = pool != MAP_FAILED && wasm_runtime_full_init(&args) && wasm_runtime_register_natives("env", G_ua_syms, sizeof(G_ua_syms) / sizeof(G_ua_syms[0]));
    if (ok) {
        wasm_runtime_set_log_level(WASM_LOG_LEVEL_ERROR);
        std::thread(wd_loop).detach();
        fprintf(stderr, "✅ wasm 自定义采样运行时 (WAMR) 已启动 (超时: 初始化 %dms, sample %dms)\n", INIT_TIMEOUT_MS, SAMPLE_TIMEOUT_MS);
    } else fprintf(stderr, "❌ WAMR 初始化失败, 自定义采样不可用\n");
    G_ready = ok ? 1 : 2;
    return ok;
}

void unload_impl() {
    if (G_env) wasm_runtime_destroy_exec_env(G_env);
    if (G_inst) wasm_runtime_deinstantiate(G_inst);
    if (G_mod) wasm_runtime_unload(G_mod);
    G_env = nullptr, G_inst = nullptr, G_mod = nullptr, G_f_sample = nullptr;
}

bool call(wasm_function_inst_t f, int n_args, wasm_val_t* args, wasm_val_t* res, const char* what) { // 结果最多 1 个 (res 为空表示没有返回值)
    if (wasm_runtime_call_wasm_a(G_env, f, res ? 1 : 0, res, n_args, args)) return true;
    const char* e = wasm_runtime_get_exception(G_inst);
    snprintf(G_err, sizeof(G_err), "%s 执行出错: %s", what, e ? e : "未知错误");
    wasm_runtime_clear_exception(G_inst);
    return false;
}

wasm_function_inst_t func(const char* name) {
    wasm_function_inst_t f = wasm_runtime_lookup_function(G_inst, name);
    if (!f) snprintf(G_err, sizeof(G_err), "模块缺少导出函数 %s", name);
    return f;
}

bool check_addr(uint64_t a, uint64_t bytes, const char* what) { // 整个缓冲区都要在线性内存内
    if (wasm_runtime_validate_app_addr(G_inst, a, bytes)) return true;
    wasm_runtime_clear_exception(G_inst);
    snprintf(G_err, sizeof(G_err), "%s 的地址 %llu (%llu 字节) 不在线性内存内", what, (unsigned long long)a, (unsigned long long)bytes);
    return false;
}

bool collect_out(const char* what, bool is_init) { // 调用结束后收取自定义输出: 读 ms_output_len, 额度检查, 拷进 store 并发布
    if (!check_addr(G_a_outlen, 4, "ms_output_len")) return false;
    int32_t len = *(int32_t*)wasm_runtime_addr_app_to_native(G_inst, G_a_outlen);
    if (len < 0) {
        snprintf(G_err, sizeof(G_err), "%s 把输出长度写成了负数 (%d), 输出不合法", what, len);
        return false;
    }
    if ((uint64_t)len > OUT_CAP) { // 超过缓冲本身: 输出不合法 (与负数同类), 该次调用直接失败
        snprintf(G_err, sizeof(G_err), "%s 输出 %d 字节, 超过 4MB 缓冲 (%llu), 输出不合法", what, len, (unsigned long long)OUT_CAP);
        return false;
    }
    uint64_t wr = len;
    if ((uint64_t)len > G_quota) { // 超额度: init 直接失败; sample 截断到剩余额度, 本 token 照常返回, 之后由引擎报错结束
        if (is_init) {
            snprintf(G_err, sizeof(G_err), "%s 输出 %d 字节, 超过剩余额度 %llu", what, len, (unsigned long long)G_quota);
            return false;
        }
        snprintf(G_qerr, sizeof(G_qerr), "%s 输出 %d 字节, 超过剩余额度 %llu, 输出已截断, 生成结束", what, len, (unsigned long long)G_quota);
        wr = G_quota;
    }
    uint32_t nc = G_n_calls.load(std::memory_order_relaxed);
    uint64_t start = nc ? G_offs[nc - 1] : 0;
    if (nc >= G_offs_cap || start + wr > G_store_cap) { // 只有 store 预留被 STORE_MAX 截断时才可能到
        snprintf(G_err, sizeof(G_err), "%s 输出 store 已满 (调用 %u, 偏移 %llu)", what, nc, (unsigned long long)start);
        return false;
    }
    if (wr) {
        if (!check_addr(G_a_out, wr, "ms_output")) return false;
        memcpy(G_store + start, wasm_runtime_addr_app_to_native(G_inst, G_a_out), wr);
    }
    G_offs[nc] = start + wr;
    G_quota -= wr;
    G_n_calls.store(nc + 1, std::memory_order_release);
    if (G_back) UserAction::bump(UserAction::G_chan[0].oc);
    return true;
}

bool load_impl(const uint8_t* wasm, uint32_t n, const uint8_t* cdata, uint64_t n_cdata, int think, bool tools, int max_new) {
    unload_impl();
    uint32_t fl = UserAction::G_chan[0].flags.load();
    G_ua = fl & UserAction::F_UA, G_back = fl & UserAction::F_BACK;
    uint64_t reserve = G_back ? STORE_MAX : QUOTA_INIT + ((uint64_t)max_new + 2) * QUOTA_TOK; // 回退模式调用次数不定, 按上限预留 (virtual)
    if (reserve > STORE_MAX) reserve = STORE_MAX;
    uint32_t calls = G_back ? BACK_CALLS : (uint32_t)max_new + 4;
    if (G_store_cap < reserve || G_offs_cap < calls) { // store 复用, 不够才重映射 (匿名 mmap 按需占物理内存)
        if (G_store) munmap(G_store, G_store_cap);
        if (G_offs) munmap(G_offs, (uint64_t)G_offs_cap * 8);
        G_store_cap = (reserve + 4095) & ~(uint64_t)4095;
        G_offs_cap = calls;
        G_store = (uint8_t*)mmap(nullptr, G_store_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        G_offs = (uint64_t*)mmap(nullptr, ((uint64_t)calls * 8 + 4095) & ~(uint64_t)4095, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (G_store == MAP_FAILED || G_offs == MAP_FAILED) {
            G_store = nullptr, G_offs = nullptr, G_store_cap = 0, G_offs_cap = 0;
            snprintf(G_err, sizeof(G_err), "输出 store 预留 %llu 字节失败", (unsigned long long)reserve);
            return false;
        }
    }
    G_n_calls.store(0, std::memory_order_relaxed);
    UserAction::G_chan[0].ld.store(1); // store 已重置, 之后的输出属于本次绑定
    G_quota = QUOTA_INIT;
    G_qerr[0] = 0;
    if (G_buf_cap < n) {
        free(G_buf);
        G_buf = (uint8_t*)malloc(n);
        G_buf_cap = G_buf ? n : 0;
        if (!G_buf) {
            snprintf(G_err, sizeof(G_err), "分配 %u 字节失败", n);
            return false;
        }
    }
    memcpy(G_buf, wasm, n);
    G_mod = wasm_runtime_load(G_buf, n, G_err, sizeof(G_err));
    if (!G_mod) return false;
    if ((fl & UserAction::F_BOUND) && UserAction::dead(UserAction::G_chan[0])) { // 用户交互 / 回退的请求已取消: 不再初始化, 也不做 prefill
        snprintf(G_err, sizeof(G_err), "%s", UA_CANCELLED);
        return false;
    }
    int n_imp = wasm_runtime_get_import_count(G_mod);
    for (int k = 0; k < n_imp; k++) { // 用户交互模式只允许 G_ua_syms 里的函数, 否则不允许任何导入
        wasm_import_t imp;
        wasm_runtime_get_import_type(G_mod, k, &imp);
        bool ok = G_ua && imp.kind == WASM_IMPORT_EXPORT_KIND_FUNC && !strcmp(imp.module_name, "env");
        int j = 0;
        while (ok && j < 3 && strcmp(imp.name, G_ua_syms[j].symbol)) j++;
        if (ok && j < 3) continue;
        if (G_ua) snprintf(G_err, sizeof(G_err), "模块有不允许的导入 %s.%s (用户交互模式只允许 get_user_action / ms_time_us / ms_sleep_us)", imp.module_name, imp.name);
        else snprintf(G_err, sizeof(G_err), "模块有 %d 个导入 (第一个 %s.%s), 不允许调用任何外部函数", n_imp, imp.module_name, imp.name);
        return false;
    }
    G_inst = wasm_runtime_instantiate(G_mod, WASM_STACK, 0, G_err, sizeof(G_err));
    if (!G_inst) return false;
    wasm_runtime_set_custom_data(G_inst, (void*)0); // 通道下标 (单序列, 槽 0)
    G_env = wasm_runtime_create_exec_env(G_inst, WASM_STACK);
    if (!G_env) {
        snprintf(G_err, sizeof(G_err), "创建 exec env 失败");
        return false;
    }
    if (n_cdata > 0x7fffffff) {
        snprintf(G_err, sizeof(G_err), "custom_data %llu 字节, 超过 wasm32 能放下的大小", (unsigned long long)n_cdata);
        return false;
    }
    wasm_val_t r[1], a[4];
    uint32_t a_data = 0;
    wd_arm(INIT_TIMEOUT_MS); // 从全局构造到 sampler_init 返回整体限时
    wasm_function_inst_t f_start = wasm_runtime_lookup_function(G_inst, "_initialize"); // reactor 模块: 全局构造函数
    wasm_function_inst_t f_ptr = nullptr, f_alloc = nullptr, f_init = nullptr;
    bool ok = !f_start || call(f_start, 0, nullptr, nullptr, "全局构造 (_initialize)");
    wasm_function_inst_t f_out = nullptr, f_outlen = nullptr;
    if (ok) {
        f_ptr = func("ms_logits_ptr"), f_alloc = func("ms_alloc"), f_init = func("ms_init");
        f_out = func("ms_output_ptr"), f_outlen = func("ms_output_len_ptr");
        G_f_sample = func("ms_sample");
        ok = f_ptr && f_alloc && f_init && f_out && f_outlen && G_f_sample;
    }
    if (ok && (ok = call(f_ptr, 0, nullptr, r, "ms_logits_ptr"))) {
        G_a_logits = (uint32_t)r[0].of.i32;
        ok = check_addr(G_a_logits, (uint64_t)VOCAB * 4, "logits 缓冲");
    }
    if (ok && (ok = call(f_out, 0, nullptr, r, "ms_output_ptr"))) {
        G_a_out = (uint32_t)r[0].of.i32;
        ok = check_addr(G_a_out, OUT_CAP, "ms_output 缓冲");
    }
    if (ok && (ok = call(f_outlen, 0, nullptr, r, "ms_output_len_ptr"))) {
        G_a_outlen = (uint32_t)r[0].of.i32;
        ok = check_addr(G_a_outlen, 4, "ms_output_len");
    }
    if (ok && n_cdata) {
        a[0].kind = WASM_I32, a[0].of.i32 = (int32_t)n_cdata;
        if ((ok = call(f_alloc, 1, a, r, "ms_alloc"))) {
            a_data = (uint32_t)r[0].of.i32;
            if (!a_data) {
                snprintf(G_err, sizeof(G_err), "线性内存放不下 custom_data (%llu 字节)", (unsigned long long)n_cdata);
                ok = false;
            }
        }
        if (ok && (ok = check_addr(a_data, n_cdata, "custom_data"))) memcpy(wasm_runtime_addr_app_to_native(G_inst, a_data), cdata, n_cdata);
    }
    if (ok) {
        a[0].kind = WASM_I32, a[0].of.i32 = think;
        a[1].kind = WASM_I32, a[1].of.i32 = tools;
        a[2].kind = WASM_I32, a[2].of.i32 = (int32_t)a_data; // 没有 custom_data 时为 0 (nullptr)
        a[3].kind = WASM_I64, a[3].of.i64 = (int64_t)n_cdata;
        ok = call(f_init, 4, a, nullptr, "sampler_init");
    }
    if (wd_disarm()) {
        snprintf(G_err, sizeof(G_err), "初始化超时 (全局构造 + sampler_init 合计超过 %gs)", INIT_TIMEOUT_MS / 1000.0);
        ok = false;
    }
    return ok && collect_out("sampler_init", true);
}

} // namespace WasmSamplerInternal

bool load(const uint8_t* wasm, uint32_t n, const uint8_t* cdata, uint64_t n_cdata, int think, bool tools, int max_new) { // 新实例 + sampler_init (think: 初始状态 0/1/2); 失败时 error() 是原因; max_new 决定输出 store 的预留 (总额度上限)
    if (!WasmSamplerInternal::start()) {
        snprintf(G_err, sizeof(G_err), "wasm 运行时不可用 (WAMR 初始化失败)");
        return false;
    }
    bool ok = WasmSamplerInternal::load_impl(wasm, n, cdata, n_cdata, think, tools, max_new);
    if (!ok) WasmSamplerInternal::unload_impl();
    return ok;
}

int64_t out_get(uint32_t idx, uint8_t* dst) { // 第 idx 次调用 (0 是 sampler_init, i+1 是第 i 个 token) 的自定义输出: 返回字节数并拷到 dst (容量至少 4MB), 还没有返回 -1
    if (idx >= G_n_calls.load(std::memory_order_acquire)) return -1;
    uint64_t s = idx ? G_offs[idx - 1] : 0, e = G_offs[idx];
    if (dst && e > s) memcpy(dst, G_store + s, e - s);
    return (int64_t)(e - s);
}

bool sample(const float* logits, int& tok) { // tok: sample 的返回值 (未检查是否合法, 回退模式下负数表示回退); 失败时 error() 是原因
    using namespace WasmSamplerInternal;
    if (!G_f_sample) {
        snprintf(G_err, sizeof(G_err), "没有加载采样模块");
        return false;
    }
    if (!check_addr(G_a_logits, (uint64_t)VOCAB * 4, "logits 缓冲")) return false;
    memcpy(wasm_runtime_addr_app_to_native(G_inst, G_a_logits), logits, (uint64_t)VOCAB * 4); // f32 原样给 wasm; 用户代码可能 memory.grow, 每次重新换算地址
    G_quota += QUOTA_TOK; // 本 token 的输出额度 (未用完的累积)
    wasm_val_t r[1];
    if (G_ua) UserAction::G_chan[0].stage.store(1);
    wd_arm(G_ua ? -1 : SAMPLE_TIMEOUT_MS); // 用户交互模式没有超时, 取消时由 interrupt 打断
    bool ok = !(G_ua && UserAction::dead(UserAction::G_chan[0])) && call(G_f_sample, 0, nullptr, r, "sample"); // 登记实例之后再看是否已取消, 与 interrupt 不会互相错过
    if (!ok && G_ua && UserAction::dead(UserAction::G_chan[0])) snprintf(G_err, sizeof(G_err), "%s", UA_CANCELLED);
    if (wd_disarm()) {
        snprintf(G_err, sizeof(G_err), "sample 超时 (超过 %gs)", SAMPLE_TIMEOUT_MS / 1000.0);
        return false;
    }
    if (!ok || !collect_out("sample", false)) return false;
    tok = r[0].of.i32;
    return true;
}

const char* pending_error() { // 最近一次 sample 输出被截断的待报错误 (该 token 已照常返回), 没有返回 nullptr
    return G_qerr[0] ? G_qerr : nullptr;
}

void unload() {
    if (G_ready == 1) WasmSamplerInternal::unload_impl();
}

void interrupt() { // 用户交互的请求取消 (python 线程调用): 打断正在执行的 wasm 调用 (纯计算死循环也能停下), 没有在执行则什么都不做
    std::lock_guard<std::mutex> lk(WasmSamplerInternal::G_wd_mu);
    if (WasmSamplerInternal::G_wd_inst) wasm_runtime_terminate(WasmSamplerInternal::G_wd_inst);
}

const char* error() { return G_err; }

#else // 编译时没有 WAMR: 接口照常存在, 只有真正加载时报错

char G_err[128];

bool load(const uint8_t*, uint32_t, const uint8_t*, uint64_t, int, bool, int) {
    snprintf(G_err, sizeof(G_err), "本 so 编译时没有 WAMR (未设置 WAMR_DIR), 不支持自定义采样");
    return false;
}
int64_t out_get(uint32_t, uint8_t*) { return -1; }
const char* pending_error() { return nullptr; }
bool sample(const float*, int& tok) {
    tok = -1;
    snprintf(G_err, sizeof(G_err), "本 so 编译时没有 WAMR, 不支持自定义采样");
    return false;
}
void unload() {}
void interrupt() {}
const char* error() { return G_err; }

#endif

} // namespace WasmSampler

} // namespace

#endif
