#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__global__ void residual_add_kernel(
    __half* output, const __half* residual, int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = __float2half(__half2float(output[idx]) + __half2float(residual[idx]));
}

extern "C" void launch_residual_add(
    void* output, const void* residual, int size, void* stream
) {
    hipLaunchKernelGGL(residual_add_kernel,
        dim3((size + 255) / 256), dim3(256), 0, (hipStream_t)stream,
        (__half*)output, (const __half*)residual, size);
}

__global__ void projection_bias_kernel(
    __half* output, const __half* bias, size_t len, size_t width
) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < len) {
        output[index] = __float2half(__half2float(output[index]) + __half2float(bias[index % width]));
    }
}

extern "C" void launch_projection_bias(
    void* output, const void* bias, size_t len, size_t width, void* stream
) {
    hipLaunchKernelGGL(projection_bias_kernel,
        dim3((len + 255) / 256), dim3(256), 0, (hipStream_t)stream,
        (__half*)output, (const __half*)bias, len, width);
}
