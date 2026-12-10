#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {
constexpr int lanes = 128;

// Each block owns one query. Online softmax keeps shared memory independent of
// context length. Each lane computes its share of the dot product and output.
__global__ void grouped_attention(
    const __half* q, const __half* k, const __half* v, __half* out,
    int heads, int kv_heads, int query_len, int key_len,
    int capacity, int width, float scale
) {
    const int query = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (heads / kv_heads);
    const int lane = threadIdx.x;
    const int causal_end = key_len - query_len + query + 1;
    const size_t query_offset = (size_t(head) * query_len + query) * width;
    const size_t cache_offset = size_t(kv_head) * capacity * width;

    __shared__ float dots[lanes];
    __shared__ float old_weight;
    __shared__ float new_weight;
    extern __shared__ float output[];
    for (int d = lane; d < width; d += lanes) output[d] = 0.0f;
    float maximum = -INFINITY;
    float denominator = 0.0f;

    for (int key = 0; key < causal_end; ++key) {
        const size_t offset = cache_offset + size_t(key) * width;
        float dot = 0.0f;
        for (int d = lane; d < width; d += lanes) {
            dot += __half2float(q[query_offset + d]) * __half2float(k[offset + d]);
        }
        dots[lane] = dot;
        __syncthreads();
        for (int step = lanes / 2; step > 0; step /= 2) {
            if (lane < step) dots[lane] += dots[lane + step];
            __syncthreads();
        }

        if (lane == 0) {
            const float score = dots[0] * scale;
            const float next_max = fmaxf(maximum, score);
            old_weight = key == 0 ? 0.0f : expf(maximum - next_max);
            new_weight = expf(score - next_max);
            denominator = old_weight * denominator + new_weight;
            maximum = next_max;
        }
        __syncthreads();
        for (int d = lane; d < width; d += lanes) {
            output[d] = old_weight * output[d] + new_weight * __half2float(v[offset + d]);
        }
        __syncthreads();
    }

    if (lane == 0) old_weight = 1.0f / denominator;
    __syncthreads();
    for (int d = lane; d < width; d += lanes) {
        out[query_offset + d] = __float2half(output[d] * old_weight);
    }
}
}  // namespace

extern "C" void launch_flash_attention_v2(
    const void* q, const void* k, const void* v, void* out,
    int heads, int kv_heads, int query_len, int key_len,
    int capacity, int width, float scale, void* stream
) {
    hipLaunchKernelGGL(grouped_attention,
        dim3(query_len, heads), dim3(lanes), size_t(width) * sizeof(float),
        (hipStream_t)stream, (const __half*)q, (const __half*)k, (const __half*)v, (__half*)out,
        heads, kv_heads, query_len, key_len, capacity, width, scale);
}
