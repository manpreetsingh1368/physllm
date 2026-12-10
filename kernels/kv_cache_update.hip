#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__global__ void kv_cache_update_kernel(
    __half* cache, const __half* new_kv, int position,
    int rows, int capacity, int head_dim
) {
    const size_t head = blockIdx.x;
    const size_t values = size_t(rows) * head_dim;
    const size_t offset = (head * capacity + position) * head_dim;
    for (size_t i = threadIdx.x; i < values; i += blockDim.x) {
        cache[offset + i] = new_kv[head * values + i];
    }
}

extern "C" void launch_kv_cache_update(
    void* cache, const void* new_kv, int position, int rows, int capacity,
    int num_heads, int head_dim, void* stream
) {
    hipLaunchKernelGGL(kv_cache_update_kernel,
        dim3(num_heads), dim3(256), 0, (hipStream_t)stream,
        (__half*)cache, (const __half*)new_kv, position, rows, capacity, head_dim);
}
