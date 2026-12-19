// 示例: top-k + 温度采样, 外加对已生成 token 的 presence penalty; custom_data 的前 8 字节 (小端) 是随机种子, 没有时用 0
#include <algorithm>
#include <cmath>
#include <cstring>

const int K = 20;
const float TEMP = 0.7f, PP = 1.5f;
float G_l[MS_VOCAB];
int G_idx[MS_VOCAB];
bool G_seen[MS_VOCAB]; // 本次已生成过的 token
MsState G_st; // 思考/工具状态机 (prelude)
uint64_t G_rng = 0;

uint64_t next_rand() { // splitmix64
    uint64_t z = (G_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void sampler_init(int think_state, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_st.s = think_state;
    G_st.tools = is_tool_call_mode;
    if (custom_data_len >= 8) memcpy(&G_rng, custom_data, 8);
}

int sample(void* data, void* out, int& out_len) {
    const float* h = (const float*)data;
    int m = 0;
    for (int i = 0; i < MS_VOCAB; i++) {
        if (!G_st.allowed(i)) continue;
        G_l[i] = h[i] - (G_seen[i] ? PP : 0.0f);
        G_idx[m++] = i;
    }
    int k = K < m ? K : m; // 思考前只有 <think> 一个候选
    std::partial_sort(G_idx, G_idx + k, G_idx + m, [](int a, int b) { return G_l[a] > G_l[b]; });
    double p[K], sum = 0;
    for (int i = 0; i < k; i++) sum += p[i] = std::exp((double)(G_l[G_idx[i]] - G_l[G_idx[0]]) / TEMP);
    double r = (next_rand() >> 11) * (1.0 / 9007199254740992.0) * sum;
    int t = G_idx[k - 1];
    for (int i = 0; i < k; i++)
        if ((r -= p[i]) <= 0) {
            t = G_idx[i];
            break;
        }
    G_seen[t] = true;
    G_st.update(t);
    return t;
}
