#include "cuda_kernels.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

namespace fastdiffusion {

// ---------------------------------------------------------------------------
// Helper: cuBLAS handle cache per device
// ---------------------------------------------------------------------------
static cublasHandle_t GetCublasHandle(int devId) {
    cudaSetDevice(devId);
    cublasHandle_t handle;
    cublasCreate(&handle);
    return handle;
}

static void DestroyCublasHandle(cublasHandle_t handle) {
    cublasDestroy(handle);
}

// ---------------------------------------------------------------------------
// Bias-add kernel: [batch, outDim] + [outDim]
// ---------------------------------------------------------------------------
__global__ void LinearBiasAddKernel(__nv_bfloat16 *output, const __nv_bfloat16 *bias,
                                     int total, int outDim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = idx % outDim;
    float v = __bfloat162float(output[idx]) + __bfloat162float(bias[col]);
    output[idx] = __float2bfloat16(v);
}

// ---------------------------------------------------------------------------
// GELU kernel (exact tanh approximation)
// ---------------------------------------------------------------------------
__global__ void GeluKernel(const __nv_bfloat16 *input, __nv_bfloat16 *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = __bfloat162float(input[idx]);
    float cdf = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x)));
    output[idx] = __float2bfloat16(cdf);
}

// ---------------------------------------------------------------------------
// SiLU kernel: x * sigmoid(x)
// ---------------------------------------------------------------------------
__global__ void SiluKernel(const __nv_bfloat16 *input, __nv_bfloat16 *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = __bfloat162float(input[idx]);
    float val = x / (1.0f + expf(-x));
    output[idx] = __float2bfloat16(val);
}

// ---------------------------------------------------------------------------
// RMSNorm in-place kernel
// ---------------------------------------------------------------------------
__global__ void RMSNormKernel(__nv_bfloat16 *data, const __nv_bfloat16 *weight,
                               int rows, int cols, float epsilon) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16 *rowPtr = data + row * cols;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = __bfloat162float(rowPtr[col]);
        sum += v * v;
    }

    __shared__ float sSum;
    if (threadIdx.x == 0) sSum = 0.0f;
    __syncthreads();
    atomicAdd(&sSum, sum);
    __syncthreads();

    float rms = rsqrtf(sSum / cols + epsilon);

    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = __bfloat162float(rowPtr[col]);
        float w = weight ? __bfloat162float(weight[col]) : 1.0f;
        ((__nv_bfloat16 *)rowPtr)[col] = __float2bfloat16(v * rms * w);
    }
}

// ---------------------------------------------------------------------------
// AdaLN fused kernel: LayerNorm + adaptive scale/shift + weight
// ---------------------------------------------------------------------------
__global__ void AdaLNFusedKernel(const __nv_bfloat16 *input, const __nv_bfloat16 *shift,
                                  const __nv_bfloat16 *scale, const __nv_bfloat16 *weight,
                                  __nv_bfloat16 *output, int cols, float epsilon) {
    int row = blockIdx.x;
    const __nv_bfloat16 *rowIn = input + row * cols;
    __nv_bfloat16 *rowOut = output + row * cols;

    // Compute mean
    float sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        sum += __bfloat162float(rowIn[col]);
    }
    __shared__ float sMean;
    if (threadIdx.x == 0) sMean = 0.0f;
    __syncthreads();
    atomicAdd(&sMean, sum);
    __syncthreads();
    sMean /= cols;

    // Compute variance
    float varSum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = __bfloat162float(rowIn[col]) - sMean;
        varSum += v * v;
    }
    __shared__ float sVar;
    if (threadIdx.x == 0) sVar = 0.0f;
    __syncthreads();
    atomicAdd(&sVar, varSum);
    __syncthreads();

    float invStd = rsqrtf(sVar / cols + epsilon);

    // Normalize and apply adaptive scale/shift + weight
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float normed = (__bfloat162float(rowIn[col]) - sMean) * invStd;
        float s = scale ? __bfloat162float(scale[col]) : 0.0f;
        float sh = shift ? __bfloat162float(shift[col]) : 0.0f;
        float w = weight ? __bfloat162float(weight[col]) : 1.0f;
        float out = (1.0f + s) * normed + sh;
        rowOut[col] = __float2bfloat16(out * w);
    }
}

// ---------------------------------------------------------------------------
// Gate-Up-SiLU kernel: output[i] = gate[i] * silu(up[i])
// ---------------------------------------------------------------------------
__global__ void GateUpSiluKernel(const __nv_bfloat16 *gate, const __nv_bfloat16 *up,
                                  __nv_bfloat16 *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    float silu = u / (1.0f + expf(-u));
    output[idx] = __float2bfloat16(g * silu);
}

// ---------------------------------------------------------------------------
// 3D RoPE kernel for Q or K: [batchSize, numHeads, seqLen, headDim]
// ---------------------------------------------------------------------------
__global__ void RoPE3DKernel(__nv_bfloat16 *data, int batchSize, int numHeads,
                              int seqLen, int headDim,
                              int dimT, int dimH, int dimW,
                              int seqLenT, int seqLenH, int seqLenW,
                              float theta) {
    // Each thread handles one pair (2i, 2i+1) in one head of one seq position
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalPairs = batchSize * seqLen * numHeads * (headDim / 2);
    if (idx >= totalPairs) return;

    int pairInHead = idx % (headDim / 2);
    int head = (idx / (headDim / 2)) % numHeads;
    int pos = (idx / (headDim / 2 / numHeads)) / (headDim / 2);

    // Actually decompose idx properly:
    int rem = idx;
    pairInHead = rem % (headDim / 2);
    rem /= (headDim / 2);
    head = rem % numHeads;
    rem /= numHeads;
    pos = rem % seqLen;
    int b = rem / seqLen;

    // Determine position components from 3D grid
    int posW = pos % seqLenW;
    int posH = (pos / seqLenW) % seqLenH;
    int posT = pos / (seqLenW * seqLenH);

    // Determine which dimension portion this pair belongs to
    int halfDimT = dimT / 2;
    int halfDimH = dimH / 2;
    int halfDimW = dimW / 2;

    float freq;
    int spatialPos;
    int dim;

    if (pairInHead < halfDimT) {
        dim = pairInHead;
        spatialPos = posT;
        freq = 1.0f / powf(theta, 2.0f * dim / (float)dimT);
    } else if (pairInHead < halfDimT + halfDimH) {
        dim = pairInHead - halfDimT;
        spatialPos = posH;
        freq = 1.0f / powf(theta, 2.0f * dim / (float)dimH);
    } else {
        dim = pairInHead - halfDimT - halfDimH;
        spatialPos = posW;
        freq = 1.0f / powf(theta, 2.0f * dim / (float)dimW);
    }

    float angle = freq * spatialPos;
    float cosA = cosf(angle);
    float sinA = sinf(angle);

    int i0 = pairInHead * 2;
    int i1 = i0 + 1;
    int baseIdx = ((b * seqLen + pos) * numHeads + head) * headDim;

    float v0 = __bfloat162float(data[baseIdx + i0]);
    float v1 = __bfloat162float(data[baseIdx + i1]);

    data[baseIdx + i0] = __float2bfloat16(v0 * cosA - v1 * sinA);
    data[baseIdx + i1] = __float2bfloat16(v0 * sinA + v1 * cosA);
}

// ---------------------------------------------------------------------------
// Euler sampling kernel
// ---------------------------------------------------------------------------
__global__ void SampleEulerKernel(const float *latent, const float *noisePred,
                                   float *output, int count, float tCur, float tNext,
                                   uint64_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float x0 = latent[idx] - noisePred[idx] * tCur;

    // Simple xorshift RNG
    uint64_t s = seed + idx;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    float noise = ((s & 0x7FFFFFFF) / (float)0x7FFFFFFF) * 2.0f - 1.0f;

    output[idx] = (1.0f - tNext) * x0 + tNext * noise;
}

// ---------------------------------------------------------------------------
// CudaLinearGelu: BF16 GEMM + GELU
// ---------------------------------------------------------------------------
static void LinearGeluImpl(const void *input, const void *weight, const void *bias,
                            void *output, int batch, int inDim, int outDim, int devId) {
    cudaSetDevice(devId);

    cublasHandle_t handle = GetCublasHandle(devId);

    // output = input @ weight^T  (BF16 GEMM)
    // input: [batch, inDim], weight: [outDim, inDim], output: [batch, outDim]
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // cuBLAS is column-major; for row-major: C = A @ B^T -> cublasGemmEx with opB=CUBLAS_OP_T
    cublasGemmEx(handle,
                 CUBLAS_OP_T, CUBLAS_OP_N,
                 outDim, batch, inDim,
                 &alpha,
                 weight, CUDA_R_16BF, inDim,
                 input, CUDA_R_16BF, inDim,
                 &beta,
                 output, CUDA_R_16BF, outDim,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // Add bias if present
    if (bias) {
        int total = batch * outDim;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        LinearBiasAddKernel<<<blocks, threads>>>((__nv_bfloat16 *)output,
                                                   (const __nv_bfloat16 *)bias,
                                                   total, outDim);
    }

    // Apply GELU
    int total = batch * outDim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    GeluKernel<<<blocks, threads>>>((const __nv_bfloat16 *)output, (__nv_bfloat16 *)output, total);

    DestroyCublasHandle(handle);
}

// ---------------------------------------------------------------------------
// CudaAdaLNFused
// ---------------------------------------------------------------------------
static void AdaLNFusedImpl(const void *input, const void *shift, const void *scale,
                            const void *weight, void *output,
                            int batch, int dim, float epsilon, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    AdaLNFusedKernel<<<batch, threads>>>((const __nv_bfloat16 *)input,
                                          (const __nv_bfloat16 *)shift,
                                          (const __nv_bfloat16 *)scale,
                                          (const __nv_bfloat16 *)weight,
                                          (__nv_bfloat16 *)output,
                                          dim, epsilon);
}

// ---------------------------------------------------------------------------
// CudaGateUpSilu
// ---------------------------------------------------------------------------
static void GateUpSiluImpl(const void *gate, const void *up, void *output,
                            int batch, int dim, int devId) {
    cudaSetDevice(devId);
    int count = batch * dim;
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    GateUpSiluKernel<<<blocks, threads>>>((const __nv_bfloat16 *)gate,
                                           (const __nv_bfloat16 *)up,
                                           (__nv_bfloat16 *)output,
                                           count);
}

// ---------------------------------------------------------------------------
// CudaQKVRoPE3D: Three GEMMs + RMSNorm + 3D RoPE
// ---------------------------------------------------------------------------
static void QKVRoPE3DImpl(const void *input, const void *wq, const void *wk, const void *wv,
                            const void *rqNorm, const void *rkNorm,
                            void *qOut, void *kOut, void *vOut,
                            int batchSize, int numHeads, int headDim,
                            int dimT, int dimH, int dimW,
                            int seqLenT, int seqLenH, int seqLenW,
                            float theta, int devId) {
    cudaSetDevice(devId);

    int seqLen = seqLenT * seqLenH * seqLenW;
    int inDim = numHeads * headDim;

    cublasHandle_t handle = GetCublasHandle(devId);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Q = input @ wq^T  ->  [batchSize * seqLen, inDim] @ [inDim, inDim]^T = [batchSize*seqLen, inDim]
    int m = inDim;
    int n = batchSize * seqLen;
    int k = inDim;

    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 m, n, k, &alpha,
                 wq, CUDA_R_16BF, k,
                 input, CUDA_R_16BF, k,
                 &beta, qOut, CUDA_R_16BF, m,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 m, n, k, &alpha,
                 wk, CUDA_R_16BF, k,
                 input, CUDA_R_16BF, k,
                 &beta, kOut, CUDA_R_16BF, m,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                 m, n, k, &alpha,
                 wv, CUDA_R_16BF, k,
                 input, CUDA_R_16BF, k,
                 &beta, vOut, CUDA_R_16BF, m,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    DestroyCublasHandle(handle);

    // RMSNorm on Q
    int totalRows = batchSize * seqLen;
    if (rqNorm) {
        RMSNormKernel<<<totalRows, 256>>>((__nv_bfloat16 *)qOut, (const __nv_bfloat16 *)rqNorm,
                                           totalRows, inDim, 1e-6f);
    }
    // RMSNorm on K
    if (rkNorm) {
        RMSNormKernel<<<totalRows, 256>>>((__nv_bfloat16 *)kOut, (const __nv_bfloat16 *)rkNorm,
                                           totalRows, inDim, 1e-6f);
    }

    // Apply 3D RoPE to Q
    {
        int totalPairs = batchSize * seqLen * numHeads * (headDim / 2);
        int threads = 256;
        int blocks = (totalPairs + threads - 1) / threads;
        RoPE3DKernel<<<blocks, threads>>>((__nv_bfloat16 *)qOut, batchSize, numHeads,
                                           seqLen, headDim,
                                           dimT, dimH, dimW,
                                           seqLenT, seqLenH, seqLenW, theta);
    }

    // Apply 3D RoPE to K
    {
        int totalPairs = batchSize * seqLen * numHeads * (headDim / 2);
        int threads = 256;
        int blocks = (totalPairs + threads - 1) / threads;
        RoPE3DKernel<<<blocks, threads>>>((__nv_bfloat16 *)kOut, batchSize, numHeads,
                                           seqLen, headDim,
                                           dimT, dimH, dimW,
                                           seqLenT, seqLenH, seqLenW, theta);
    }
}

} // namespace fastdiffusion

extern "C" {

void CudaLinearGelu(const void *input, const void *weight, const void *bias,
                    void *output, int batch, int inDim, int outDim, int devId) {
    fastdiffusion::LinearGeluImpl(input, weight, bias, output, batch, inDim, outDim, devId);
}

void CudaAdaLNFused(const void *input, const void *shift, const void *scale,
                    const void *weight, void *output,
                    int batch, int dim, float epsilon, int devId) {
    fastdiffusion::AdaLNFusedImpl(input, shift, scale, weight, output, batch, dim, epsilon, devId);
}

void CudaGateUpSilu(const void *gate, const void *up, void *output,
                    int batch, int dim, int devId) {
    fastdiffusion::GateUpSiluImpl(gate, up, output, batch, dim, devId);
}

void CudaQKVRoPE3D(const void *input, const void *wq, const void *wk, const void *wv,
                   const void *rqNorm, const void *rkNorm,
                   void *qOut, void *kOut, void *vOut,
                   int batchSize, int numHeads, int headDim,
                   int dimT, int dimH, int dimW,
                   int seqLenT, int seqLenH, int seqLenW,
                   float theta, int devId) {
    fastdiffusion::QKVRoPE3DImpl(input, wq, wk, wv, rqNorm, rkNorm,
                             qOut, kOut, vOut,
                             batchSize, numHeads, headDim,
                             dimT, dimH, dimW,
                             seqLenT, seqLenH, seqLenW, theta, devId);
}

void CudaConv3dSiLU(const void *input, const void *weight, const void *bias,
                    void *output, int batchSize,
                    int inC, int outC,
                    int inT, int inH, int inW,
                    int kT, int kH, int kW,
                    int strideT, int strideH, int strideW,
                    int padT, int padH, int padW, int devId) {
    // Step 1: Run Conv3d
    CudaConv3d(input, weight, bias, output, batchSize,
               inC, outC, inT, inH, inW, kT, kH, kW,
               strideT, strideH, strideW, padT, padH, padW, devId);

    // Step 2: Apply SiLU in-place
    cudaSetDevice(devId);
    int ot = (inT + 2 * padT - kT) / strideT + 1;
    int oh = (inH + 2 * padH - kH) / strideH + 1;
    int ow = (inW + 2 * padW - kW) / strideW + 1;
    int count = batchSize * outC * ot * oh * ow;
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    fastdiffusion::SiluKernel<<<blocks, threads>>>((const __nv_bfloat16 *)output,
                                               (__nv_bfloat16 *)output, count);
}

void CudaSampleEuler(const void *latent, const void *noisePred,
                     void *output, int n, float tCur, float tNext,
                     uint64_t seed, int devId) {
    cudaSetDevice(devId);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    fastdiffusion::SampleEulerKernel<<<blocks, threads>>>((const float *)latent,
                                                      (const float *)noisePred,
                                                      (float *)output,
                                                      n, tCur, tNext, seed);
}

} // extern "C"
