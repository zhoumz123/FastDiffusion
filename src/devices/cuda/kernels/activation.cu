#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cmath>

namespace fastdiffusion {

__global__ void GeluKernel(const float *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float x = input[idx];
    output[idx] = 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

__global__ void SiluKernel(const float *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float x = input[idx];
    output[idx] = x / (1.0f + expf(-x));
}

__global__ void ReluKernel(const float *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    output[idx] = fmaxf(0.0f, input[idx]);
}

__global__ void SigmoidKernel(const float *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    output[idx] = 1.0f / (1.0f + expf(-input[idx]));
}

// BF16 wrappers that convert to FP32, apply activation, and write back as FP32
__global__ void GeluKernelBF16(const __nv_bfloat16 *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float x = __bfloat162float(input[idx]);
    output[idx] = 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
}

__global__ void SiluKernelBF16(const __nv_bfloat16 *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float x = __bfloat162float(input[idx]);
    output[idx] = x / (1.0f + expf(-x));
}

__global__ void ReluKernelBF16(const __nv_bfloat16 *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    output[idx] = fmaxf(0.0f, __bfloat162float(input[idx]));
}

__global__ void SigmoidKernelBF16(const __nv_bfloat16 *input, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float x = __bfloat162float(input[idx]);
    output[idx] = 1.0f / (1.0f + expf(-x));
}

} // namespace fastdiffusion

extern "C" {

void CudaGelu(const void *input, void *output, int n, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    // Assume BF16 input, FP32 output
    fastdiffusion::GeluKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<float*>(output), n);
}

void CudaSilu(const void *input, void *output, int n, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    fastdiffusion::SiluKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<float*>(output), n);
}

void CudaRelu(const void *input, void *output, int n, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    fastdiffusion::ReluKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<float*>(output), n);
}

void CudaSigmoid(const void *input, void *output, int n, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    fastdiffusion::SigmoidKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<float*>(output), n);
}

} // extern "C"
