#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>

namespace fastdiffusion {

__global__ void MulKernel(const float *a, const float *b, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    output[idx] = a[idx] * b[idx];
}

__global__ void AddKernel(const float *a, const float *b, float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    output[idx] = a[idx] + b[idx];
}

// Cat along axis: output = concat(a, b) along the cat dimension
// a shape: [outerDim, dimA, innerDim]
// b shape: [outerDim, dimB, innerDim]
// output shape: [outerDim, dimA + dimB, innerDim]
__global__ void CatKernel(const float *a, const float *b, float *output,
                           int dimA, int dimB, int innerDim, int outerDim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalA = outerDim * dimA * innerDim;
    int totalB = outerDim * dimB * innerDim;
    int totalOut = totalA + totalB;

    if (idx >= totalOut) return;

    // Decode the output index into (outer, cat_idx, inner)
    int outer = idx / (dimA + dimB) / innerDim;
    int remainder = idx - outer * (dimA + dimB) * innerDim;
    int catIdx = remainder / innerDim;
    int inner = remainder % innerDim;

    if (catIdx < dimA) {
        // Comes from a
        output[idx] = a[outer * dimA * innerDim + catIdx * innerDim + inner];
    } else {
        // Comes from b
        int bIdx = catIdx - dimA;
        output[idx] = b[outer * dimB * innerDim + bIdx * innerDim + inner];
    }
}

// data[row * dim + col] += bias[col]
__global__ void BiasAddKernel(float *data, const float *bias, int n, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int col = idx % dim;
    data[idx] += bias[col];
}

// BF16 variants
__global__ void MulKernelBF16(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                               float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    output[idx] = __bfloat162float(a[idx]) * __bfloat162float(b[idx]);
}

__global__ void AddKernelBF16(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                               float *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    output[idx] = __bfloat162float(a[idx]) + __bfloat162float(b[idx]);
}

__global__ void CatKernelBF16(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                               __nv_bfloat16 *output,
                               int dimA, int dimB, int innerDim, int outerDim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalOut = outerDim * (dimA + dimB) * innerDim;

    if (idx >= totalOut) return;

    int outer = idx / (dimA + dimB) / innerDim;
    int remainder = idx - outer * (dimA + dimB) * innerDim;
    int catIdx = remainder / innerDim;
    int inner = remainder % innerDim;

    if (catIdx < dimA) {
        output[idx] = a[outer * dimA * innerDim + catIdx * innerDim + inner];
    } else {
        int bIdx = catIdx - dimA;
        output[idx] = b[outer * dimB * innerDim + bIdx * innerDim + inner];
    }
}

__global__ void BiasAddKernelBF16(const __nv_bfloat16 *input, const __nv_bfloat16 *bias,
                                   float *output, int n, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int col = idx % dim;
    output[idx] = __bfloat162float(input[idx]) + __bfloat162float(bias[col]);
}

} // namespace fastdiffusion

extern "C" {

void CudaMul(const void *a, const void *b, void *output, int n, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    // BF16 input, FP32 output
    fastdiffusion::MulKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<float*>(output), n);
}

void CudaAdd(const void *a, const void *b, void *output, int n, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    fastdiffusion::AddKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<float*>(output), n);
}

void CudaCat(const void *a, const void *b, void *output,
             int dimA, int dimB, int outerDim, int innerDim, int devId) {
    cudaSetDevice(devId);
    int totalOut = outerDim * (dimA + dimB) * innerDim;
    int threads = 256;
    int blocks = (totalOut + threads - 1) / threads;
    // BF16 input and output
    fastdiffusion::CatKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(a),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(output),
        dimA, dimB, innerDim, outerDim);
}

void CudaBiasAdd(const void *input, const void *bias, void *output,
                 int batch, int dim, int devId) {
    cudaSetDevice(devId);
    int n = batch * dim;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    // BF16 input/bias, FP32 output
    fastdiffusion::BiasAddKernelBF16<<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<float*>(output), n, dim);
}

} // extern "C"
