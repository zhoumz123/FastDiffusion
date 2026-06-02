#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cmath>
#include <cfloat>

namespace fastdiffusion {

// One block per row. Threads cooperatively find max, compute exp, and normalize.
__global__ void SoftmaxKernel(const float *input, float *output,
                               int rows, int cols, float scale) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float *in_row = input + row * cols;
    float *out_row = output + row * cols;

    float max_val = -FLT_MAX;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        max_val = fmaxf(max_val, in_row[i] * scale);
    }
    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = -FLT_MAX;
    __syncthreads();
    atomicMax(reinterpret_cast<int*>(&s_max), __float_as_int(max_val));
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = expf(in_row[i] * scale - s_max);
        out_row[i] = val;
        sum += val;
    }
    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();
    atomicAdd(&s_sum, sum);
    __syncthreads();

    float inv_sum = 1.0f / s_sum;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out_row[i] *= inv_sum;
    }
}

// All tensors row-major: Q/B/K/V [batch, heads, seqLen, headDim]
// Uses cublasGemmStridedBatchedEx to avoid a separate BF16->FP32 conversion pass.
// Row-major Q * K^T via cublas (col-major): opA=T(Q_col), opB=N(K_col), m=seqLen, n=seqLen, k=headDim
// Row-major S * V  via cublas (col-major): opA=N(V_col), opB=N(S_col), m=headDim, n=seqLen, k=seqLen
static void FlashAttentionImpl(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                                const __nv_bfloat16 *v, __nv_bfloat16 *output,
                                int batch, int numQoHeads, int numKvHeads,
                                int seqLen, int headDim, float scale, int devId) {
    cudaSetDevice(devId);

    int numGroups = numQoHeads / numKvHeads;
    size_t attn_bytes = (size_t)batch * numQoHeads * seqLen * seqLen * sizeof(float);

    float *attn_scores = nullptr;
    cudaMalloc(&attn_scores, attn_bytes);

    cublasHandle_t handle;
    cublasCreate(&handle);

    // GQA: expand K/V so every query head has its own copy
    __nv_bfloat16 *k_expanded = nullptr;
    __nv_bfloat16 *v_expanded = nullptr;
    const __nv_bfloat16 *k_ptr = k;
    const __nv_bfloat16 *v_ptr = v;

    if (numGroups > 1) {
        size_t kv_bytes = (size_t)batch * numQoHeads * seqLen * headDim * sizeof(__nv_bfloat16);
        cudaMalloc(&k_expanded, kv_bytes);
        cudaMalloc(&v_expanded, kv_bytes);
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < numQoHeads; h++) {
                int kv_h = h / numGroups;
                size_t src = ((size_t)b * numKvHeads + kv_h) * seqLen * headDim;
                size_t dst = ((size_t)b * numQoHeads + h) * seqLen * headDim;
                cudaMemcpy(k_expanded + dst, k + src,
                           seqLen * headDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
                cudaMemcpy(v_expanded + dst, v + src,
                           seqLen * headDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
            }
        }
        k_ptr = k_expanded;
        v_ptr = v_expanded;
    }

    float alpha = 1.0f, beta = 0.0f;
    int batchCount = batch * numQoHeads;
    long long strideQ = (long long)seqLen * headDim;
    long long strideKV = (long long)seqLen * headDim;

    // Step 1: QK^T
    cublasGemmStridedBatchedEx(handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        seqLen, seqLen, headDim,
        &alpha,
        q, CUDA_R_16BF, headDim, strideQ,
        k_ptr, CUDA_R_16BF, headDim, strideKV,
        &beta,
        attn_scores, CUDA_R_32F, seqLen, (long long)seqLen * seqLen,
        batchCount, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

    // Step 2: Softmax
    int total_rows = batch * numQoHeads * seqLen;
    SoftmaxKernel<<<total_rows, 256>>>(attn_scores, attn_scores, total_rows, seqLen, scale);

    // Step 3: Attn * V
    cublasGemmStridedBatchedEx(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        headDim, seqLen, seqLen,
        &alpha,
        v_ptr, CUDA_R_16BF, headDim, strideKV,
        attn_scores, CUDA_R_32F, seqLen, (long long)seqLen * seqLen,
        &beta,
        output, CUDA_R_16BF, headDim, strideQ,
        batchCount, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

    cudaFree(attn_scores);
    if (k_expanded) cudaFree(k_expanded);
    if (v_expanded) cudaFree(v_expanded);
    cublasDestroy(handle);
}

} // namespace fastdiffusion

extern "C" {

void CudaFlashAttention(const void *q, const void *k, const void *v, void *output,
                        int batch, int numQoHeads, int numKvHeads, int headDim,
                        int seqLen, float scale, int devId) {
    fastdiffusion::FlashAttentionImpl(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        static_cast<__nv_bfloat16*>(output),
        batch, numQoHeads, numKvHeads, seqLen, headDim, scale, devId);
}

} // extern "C"
