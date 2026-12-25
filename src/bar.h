#ifndef MIMO_NPU_BAR_H
#define MIMO_NPU_BAR_H

// doorbell 标志页的 BAR MMIO 直访 (自 qwen_npu/bar.h 改造成多卡多芯): 每张 300I Duo 在 PCIe 暴露一个 8GB 可预取
// BAR (resource4), 映射两颗芯 GM 的一部分 (高物理地址段)。标志页落在可见区时, host 对它的读写是一条 MMIO
// load/store (qwen 实测读 0.44µs 写 0.14µs), 替代同步 memcpy (4B ~6µs), doorbell 往返 12.2µs -> 1.2µs。
// glm 的 GM 几乎被权重 blob 占满 (97%), 可见区必然落在 blob 内 → 方案: blob 多分配一个专家槽,
// 加载权重前由片上 k_tagfill 给整个 blob 打标签 (零额外分配, 不碰内存池), 由粗到细扫窗口找到可见页后,
// 把该页所在的专家槽空出当 "洞" (其后专家整体后移一槽, 寻址由 host/kernel 的洞号重映射), 标志页就放洞里。
// 需要宿主机对 resource4 放开权限 (chmod 666, 重启复位); 打不开/探测不中的芯自动回退 memcpy 路径。
#include <acl/acl.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
namespace Bar {

const size_t BAR_SZ = 8ull << 30;
std::vector<uint8_t*> G_wins; // 全部已映射窗口基址

bool open_map() { // 映射全部华为 NPU (vendor 0x19e5) 的 8GB resource4
    DIR* d = opendir("/sys/bus/pci/devices");
    if (!d) { fprintf(stderr, "ℹ️ BAR: 打不开 /sys/bus/pci/devices, doorbell 全走 memcpy\n"); return false; }
    int nhw = 0; // 发现的华为 NPU PCI 设备数
    char path[320];
    struct dirent* e;
    while ((e = readdir(d)) != nullptr) {
        if (e->d_name[0] == '.') continue;
        snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/vendor", e->d_name);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        unsigned ven = 0;
        int ok = fscanf(f, "%x", &ven);
        fclose(f);
        if (ok != 1 || ven != 0x19e5) continue;
        nhw++;
        snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource4", e->d_name);
        struct stat st;
        if (stat(path, &st) != 0) { fprintf(stderr, "ℹ️ BAR 窗口 %s 无 resource4, 该卡 doorbell 走 memcpy\n", e->d_name); continue; }
        if ((size_t)st.st_size != BAR_SZ) { // 宿主机重启后 BAR 会回到默认 1GB (需要宿主机重新放开 8GB)
            fprintf(stderr, "ℹ️ BAR 窗口 %s 大小 %.1fGB != 8GB (宿主机未放开大 BAR), 该卡 doorbell 走 memcpy\n", e->d_name, st.st_size / 1e9);
            continue;
        }
        int fd = open(path, O_RDWR);
        if (fd < 0) { fprintf(stderr, "ℹ️ BAR 窗口 %s 无权限 (宿主机未放开), 该卡 doorbell 走 memcpy\n", e->d_name); continue; }
        void* p = mmap(nullptr, BAR_SZ, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd); // mmap 自持引用
        if (p == MAP_FAILED) { fprintf(stderr, "ℹ️ BAR 窗口 %s mmap 失败, 该卡 doorbell 走 memcpy\n", e->d_name); continue; }
        G_wins.push_back((uint8_t*)p);
    }
    closedir(d);
    if (!G_wins.empty()) fprintf(stderr, "ℹ️ BAR 窗口已映射 %zu 个 (华为 NPU PCI 设备 %d 个)\n", G_wins.size(), nhw);
    else fprintf(stderr, "ℹ️ BAR 窗口映射 0 个 (华为 NPU PCI 设备 %d 个), doorbell 全走 memcpy\n", nhw);
    return !G_wins.empty();
}

uint64_t probe_tag(int32_t seed) { // seed -> tag (与 k_tagfill 内推导逐位一致)
    uint64_t z = (uint64_t)(uint32_t)seed * 0x9E3779B97F4A7C15ULL + 0xA5A5A5A5ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// blob 已由 k_tagfill 打好标签: 由粗到细扫全部窗口 (任何带标签的页都可用), 命中后 nonce 经各自句柄回读确认所有权。
// 命中: offs[c] = 可见页在 blob 内的字节偏移, bar_ptrs[c] = host 侧 MMIO 指针; 未中 bar_ptrs[c] = null。
void probe_blob(int nchip, aclrtContext* ctxs, void** blobs, uint64_t bytes, const int32_t* seeds, uint64_t* offs, volatile int32_t** bar_ptrs) {
    for (int c = 0; c < nchip; c++) { offs[c] = 0; bar_ptrs[c] = nullptr; }
    if (G_wins.empty()) return;
    auto t0 = std::chrono::steady_clock::now();
    uint64_t n_pages = bytes / 4096;
    std::vector<uint64_t> tag(nchip);
    for (int c = 0; c < nchip; c++) tag[c] = probe_tag(seeds[c]);
    std::atomic<int> found{0};
    std::mutex cmu; // 候选确认互斥 (极少触发, 仅 init)
    const size_t strides[4] = {2ull << 20, 256ull << 10, 32ull << 10, 4096}; // 由粗到细, 粗采样通常一遍命中
    for (int si = 0; si < 4 && found.load() < nchip; si++) {
        std::vector<std::thread> sth; // 每窗口一线程 (不同卡的 MMIO 读并行)
        for (size_t w = 0; w < G_wins.size(); w++) sth.emplace_back([&, w] {
            uint8_t* base = G_wins[w];
            for (size_t off = 0; off < BAR_SZ && found.load(std::memory_order_relaxed) < nchip; off += strides[si]) {
                uint64_t v = *(volatile uint64_t*)(base + off);
                for (int c = 0; c < nchip; c++) {
                    if (bar_ptrs[c]) continue;
                    uint64_t delta = v - tag[c];
                    if (delta == 0 || delta > n_pages) continue;
                    bool full = true; // 整页核对 (页内其余 511 个 u64 均为 tag)
                    for (int j = 1; j < 512 && full; j++) full = *(volatile uint64_t*)(base + off + (size_t)j * 8) == tag[c];
                    if (!full) continue;
                    std::lock_guard<std::mutex> lk(cmu);
                    if (bar_ptrs[c]) break;
                    uint8_t* cand = (uint8_t*)blobs[c] + (delta - 1) * 4096;
                    if (aclrtSetCurrentContext(ctxs[c])) continue;
                    uint64_t nonce = probe_tag((int32_t)(off >> 12)) ^ tag[c];
                    if (aclrtMemcpy(cand, 8, &nonce, 8, ACL_MEMCPY_HOST_TO_DEVICE)) continue;
                    for (int r = 0; r < 100000; r++) { // 所有权确认: 经自己句柄写入的 nonce 必须从 BAR 读到 (防撞他芯页面)
                        if (*(volatile uint64_t*)(base + off) == nonce) {
                            offs[c] = (delta - 1) * 4096;
                            bar_ptrs[c] = (volatile int32_t*)(base + off);
                            found.fetch_add(1);
                            break;
                        }
                    }
                    break; // 本页已归属某芯 (或确认失败), 不再试其它芯
                }
            }
        });
        for (auto& t : sth) t.join();
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int nf = found.load();
    fprintf(stderr, "%s BAR 标志页探测: %d/%d 芯命中 (%.1fs)%s\n", nf == nchip ? "✅" : "⚠️", nf, nchip, sec, nf == nchip ? "" : ", 未中的芯 doorbell 走 memcpy");
}

} // namespace Bar
} // namespace

#endif
