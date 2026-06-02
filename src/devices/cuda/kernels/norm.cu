#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cmath>

namespace fastdiffusion {

// Each block handles one row. Threads cooperatively reduce over the row.
__global__ void RMSNormKernel(const __nv_bfloat16 *input, const __nv_bfloat16 *weight,
                               float *output, int cols, float epsilon) {
    int row = blockIdx.x;
    const __nv_bfloat16 *in_row = input + (size_t)row * cols;
    float *out_row = output + (size_t)row * cols;

    // Compute sum of squares
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = __bfloat162float(in_row[i]);
        ss += val * val;
    }

    __shared__ float s_ss;
    if (threadIdx.x == 0) s_ss = 0.0f;
    __syncthreads();
    atomicAdd(&s_ss, ss);
    __syncthreads();

    float rms = rsqrtf(s_ss / cols + epsilon);

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = __bfloat162float(in_row[i]);
        float w = __bfloat162float(weight[i]);
        out_row[i] = w * val * rms;
    }
}

__global__ void LayerNormKernel(const __nv_bfloat16 *input, const __nv_bfloat16 *weight,
                                 const __nv_bfloat16 *bias, float *output,
                                 int cols, float epsilon) {
    int row = blockIdx.x;
    const __nv_bfloat16 *in_row = input + (size_t)row * cols;
    float *out_row = output + (size_t)row * cols;

    // Compute mean
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        sum += __bfloat162float(in_row[i]);
    }

    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();
    atomicAdd(&s_sum, sum);
    __syncthreads();
    float mean = s_sum / cols;

    // Compute variance
    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float diff = __bfloat162float(in_row[i]) - mean;
        var_sum += diff * diff;
    }

    __shared__ float s_var;
    if (threadIdx.x == 0) s_var = 0.0f;
    __syncthreads();
    atomicAdd(&s_var, var_sum);
    __syncthreads();
    float inv_std = rsqrtf(s_var / cols + epsilon);

    // Apply normalization
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = __bfloat162float(in_row[i]);
        float w = __bfloat162float(weight[i]);
        float b = __bfloat162float(bias[i]);
        out_row[i] = w * (val - mean) * inv_std + b;
    }
}

} // namespace fastdiffusion

extern "C" {

void CudaRMSNorm(const void *input, const void *weight, void *output,
                 int batch, int dim, float epsilon, int devId) {
    cudaSetDevice(devId);

    const __nv_bfloat16 *in = static_cast<const __nv_bfloat16*>(input);
    const __nv_bfloat16 *w = static_cast<const __nv_bfloat16*>(weight);
    float *out = static_cast<float*>(output);

    int threads = 256;
    int blocks = batch;
    fastdiffusion::RMSNormKernel<<<blocks, threads>>>(in, w, out, dim, epsilon);
}

void CudaLayerNorm(const void *input, const void *weight, const void *bias,
                   void *output, int batch, int dim, float epsilon, int devId) {
    cudaSetDevice(devId);

    const __nv_bfloat16 *in = static_cast<const __nv_bfloat16*>(input);
    const __nv_bfloat16 *w = static_cast<const __nv_bfloat16*>(weight);
    const __nv_bfloat16 *b = static_cast<const __nv_bfloat16*>(bias);
    float *out = static_cast<float*>(output);

    int threads = 256;
    int blocks = batch;
    fastdiffusion::LayerNormKernel<<<blocks, threads>>>(in, w, b, out, dim, epsilon);
}

} // extern "C"
