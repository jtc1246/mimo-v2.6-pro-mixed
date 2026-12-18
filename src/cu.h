#ifndef MIMO_CUDA_CU_H
#define MIMO_CUDA_CU_H

#include <cstdio>
#include <cstdlib>
#include <cuda.h>

namespace {
namespace Cu { // CUDA driver API 薄封装 (源自 qwen_cuda/cu.h 裁剪), 出错直接退出进程

CUdevice G_dev = 0;
CUcontext G_ctx = nullptr; // primary context
CUlibrary G_lib = nullptr;
CUstream G_stream = nullptr;
CUstream G_stream2 = nullptr; // 旁路流 (L2 预取等只读工作, 不阻塞主流)

void ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    fprintf(stderr, "❌ CUDA %s 失败: %d %s\n", what, (int)r, s ? s : "?");
    _Exit(1);
}

void init(int device, const void* image) {
    char name[256] = {};
    ck(cuInit(0), "cuInit");
    ck(cuDeviceGet(&G_dev, device), "cuDeviceGet");
    ck(cuDeviceGetName(name, sizeof(name), G_dev), "cuDeviceGetName");
    ck(cuDevicePrimaryCtxRetain(&G_ctx, G_dev), "cuDevicePrimaryCtxRetain");
    ck(cuCtxSetCurrent(G_ctx), "cuCtxSetCurrent");
    ck(cuLibraryLoadData(&G_lib, image, nullptr, nullptr, 0, nullptr, nullptr, 0), "cuLibraryLoadData");
    ck(cuStreamCreate(&G_stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    ck(cuStreamCreate(&G_stream2, CU_STREAM_NON_BLOCKING), "cuStreamCreate2");
    fprintf(stderr, "ℹ️ GPU %d: %s\n", device, name);
}

void use() { ck(cuCtxSetCurrent(G_ctx), "cuCtxSetCurrent"); } // python 可能换线程调用, 调用前恢复 context

CUfunction func(const char* name) {
    CUkernel f;
    ck(cuLibraryGetKernel(&f, G_lib, name), name);
    return (CUfunction)f;
}

CUdeviceptr alloc(size_t bytes) {
    CUdeviceptr p;
    ck(cuMemAlloc(&p, bytes), "cuMemAlloc");
    ck(cuMemsetD8Async(p, 0, bytes, G_stream), "cuMemsetD8Async");
    return p;
}

void* alloc_pinned(size_t bytes) {
    void* p = nullptr;
    ck(cuMemAllocHost(&p, bytes), "cuMemAllocHost");
    return p;
}

CUdeviceptr devptr(void* pinned) { // 映射 pinned 的设备侧指针 (kernel 零拷贝直读/直写, DMA+自旋体系)
    CUdeviceptr p;
    ck(cuMemHostGetDevicePointer(&p, pinned, 0), "cuMemHostGetDevicePointer");
    return p;
}

void h2d(CUdeviceptr dst, const void* src, size_t bytes) { ck(cuMemcpyHtoDAsync(dst, src, bytes, G_stream), "cuMemcpyHtoDAsync"); }
void d2h(void* dst, CUdeviceptr src, size_t bytes) { // 同步: 返回时数据已到 dst
    ck(cuMemcpyDtoHAsync(dst, src, bytes, G_stream), "cuMemcpyDtoHAsync");
    ck(cuStreamSynchronize(G_stream), "cuStreamSynchronize");
}
void sync() { ck(cuStreamSynchronize(G_stream), "cuStreamSynchronize"); }

template <class... A> void launch(CUfunction f, unsigned gx, unsigned gy, unsigned block, A... args) { // 参数大小必须与 kernel 声明一致 (指针用 CUdeviceptr)
    void* params[] = {(void*)&args..., nullptr};
    ck(cuLaunchKernel(f, gx, gy, 1, block, 1, 1, 0, G_stream, params, nullptr), "cuLaunchKernel");
}

template <class... A> void launch2(CUfunction f, unsigned gx, unsigned gy, unsigned block, A... args) { // 旁路流版
    void* params[] = {(void*)&args..., nullptr};
    ck(cuLaunchKernel(f, gx, gy, 1, block, 1, 1, 0, G_stream2, params, nullptr), "cuLaunchKernel2");
}

template <class... A> void launch3(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned block, A... args) { // 三维 grid 版
    void* params[] = {(void*)&args..., nullptr};
    ck(cuLaunchKernel(f, gx, gy, gz, block, 1, 1, 0, G_stream, params, nullptr), "cuLaunchKernel3");
}

template <class... A> void launch_sm(CUfunction f, unsigned gx, unsigned gy, unsigned block, unsigned smem, A... args) { // 动态 smem 版 (>48KB 需先 set_smem)
    void* params[] = {(void*)&args..., nullptr};
    ck(cuLaunchKernel(f, gx, gy, 1, block, 1, 1, smem, G_stream, params, nullptr), "cuLaunchKernelSm");
}

void set_smem(CUfunction f, int bytes) { // func() 返回的是 CUkernel 句柄, 必须走 cuKernelSetAttribute
    ck(cuKernelSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes, (CUkernel)f, G_dev), "cuKernelSetAttribute smem");
}

} // namespace Cu
} // namespace

#endif
