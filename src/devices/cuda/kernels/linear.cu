#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstring>

// ---------------------------------------------------------------------------
// Bias-add kernel: output[row * k + col] += bias[col]
// ---------------------------------------------------------------------------
__global__ void BiasAddKernel(float *data, const float *bias, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * k;
    if (idx >= total) return;
    int col = idx % k;
    data[idx] += bias[col];
}

// ---------------------------------------------------------------------------
// BF16 GEMV kernel for small batches (n < 8).
//   input  [n, m]   BF16 row-major
//   weight [k, m]   BF16 row-major (each row is one output neuron)
//   output [n, k]   FP32 row-major
// Template param PART: number of output rows each block computes.
// ---------------------------------------------------------------------------
template <int THREAD_PER_BLOCK, int PART>
__global__ void BF16GemvKernel(const __nv_bfloat16 *input,
                                const __nv_bfloat16 *weight,
                                float *output,
                                int n, int m, int k) {
    int rowOut = blockIdx.x * PART;   // first output row for this block
    int rowIn  = blockIdx.y;          // which input row (batch index)

    const __nv_bfloat16 *wRow = weight + (int64_t)rowOut * m;
    const __nv_bfloat16 *iRow = input  + (int64_t)rowIn  * m;

    float sum[PART];
    #pragma unroll
    for (int p = 0; p < PART; p++) sum[p] = 0.0f;

    // Kahan-compensated reduction
    float comp[PART];
    #pragma unroll
    for (int p = 0; p < PART; p++) comp[p] = 0.0f;

    int tid = threadIdx.x;
    for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
        float vi = __bfloat162float(iRow[i]);
        #pragma unroll
        for (int p = 0; p < PART; p++) {
            int r = rowOut + p;
            if (r >= k) break;
            float vw = __bfloat162float(wRow[(int64_t)p * m + i]);
            float y = vi * vw - comp[p];
            float t = sum[p] + y;
            comp[p] = (t - sum[p]) - y;
            sum[p] = t;
        }
    }

    // Warp-shuffle reduction
    #pragma unroll
    for (int p = 0; p < PART; p++) {
        for (int offset = THREAD_PER_BLOCK / 2; offset > 0; offset >>= 1) {
            sum[p] += __shfl_down_sync(0xFFFFFFFF, sum[p], offset);
        }
    }

    if (tid == 0) {
        #pragma unroll
        for (int p = 0; p < PART; p++) {
            int r = rowOut + p;
            if (r >= k) break;
            output[(int64_t)rowIn * k + r] = sum[p];
        }
    }
}

// ---------------------------------------------------------------------------
// FP8 E4M3 -> BF16 dequantization kernel (block-wise)
//   fp8Weight [k, m]   uint8 row-major
//   scales    [k * numBlocks]  float, one per block per row
//   bf16Weight [k, m]  output BF16 row-major
// blockK is the block size (typically 128)
// ---------------------------------------------------------------------------
__global__ void FP8Block128ToBF16Kernel(const uint8_t *fp8Weight,
                                         const float *scales,
                                         __nv_bfloat16 *bf16Weight,
                                         int k, int m, int blockK) {
    int r = blockIdx.x;  // one block per output row
    if (r >= k) return;

    int numBlocks = (m + blockK - 1) / blockK;
    const uint8_t *fp8Row = fp8Weight + (int64_t)r * m;
    __nv_bfloat16 *bf16Row = bf16Weight + (int64_t)r * m;

    for (int b = threadIdx.x; b < numBlocks; b += blockDim.x) {
        float scale = scales[(int64_t)r * numBlocks + b];
        int start = b * blockK;
        int end = start + blockK;
        if (end > m) end = m;

        for (int i = start + threadIdx.y; i < end; i += blockDim.y) {
            uint8_t byte = fp8Row[i];
            // FP8 E4M3: sign=bit7, exp=bits[6:3] (bias=7), mantissa=bits[2:0]
            uint32_t sign = (byte >> 7) & 1;
            uint32_t exp  = (byte >> 3) & 0xF;
            uint32_t mant = byte & 0x7;

            // Convert to BF16 via FP32
            float val;
            if (exp == 0 && mant == 0) {
                val = 0.0f;
            } else if (exp == 0) {
                // Subnormal FP8 -> normalize
                // value = (-1)^sign * 2^(1-7) * (mant/8)
                //       = (-1)^sign * 2^(-6) * mant/8
                val = (float)mant / 8.0f * (1.0f / 64.0f);
            } else {
                // Normal: value = (-1)^sign * 2^(exp-7) * (1 + mant/8)
                val = (1.0f + (float)mant / 8.0f);
                int e = (int)exp - 7;
                if (e >= 0) {
                    for (int p = 0; p < e; p++) val *= 2.0f;
                } else {
                    for (int p = 0; p < -e; p++) val *= 0.5f;
                }
            }
            if (sign) val = -val;

            bf16Row[i] = __float2bfloat16(val * scale);
        }
    }
}

// ---------------------------------------------------------------------------
// cuBLAS handle cache (one per device, lazily created)
// ---------------------------------------------------------------------------
static const int MAX_DEVICES = 8;
static cublasHandle_t g_cublasHandles[MAX_DEVICES] = {};
static bool g_cublasInit[MAX_DEVICES] = {};

static cublasHandle_t GetCublasHandle(int devId) {
    if (devId < 0 || devId >= MAX_DEVICES) {
        fprintf(stderr, "CudaLinear: invalid devId=%d\n", devId);
        return nullptr;
    }
    if (!g_cublasInit[devId]) {
        cudaSetDevice(devId);
        cublasCreate(&g_cublasHandles[devId]);
        g_cublasInit[devId] = true;
    }
    return g_cublasHandles[devId];
}

// ---------------------------------------------------------------------------
// Scratch buffer cache for FP8 dequantization
// ---------------------------------------------------------------------------
static void *g_fp8Scratch[MAX_DEVICES] = {};
static size_t g_fp8ScratchSize[MAX_DEVICES] = {};

static __nv_bfloat16 *GetFP8Scratch(int devId, size_t bytes) {
    if (devId < 0 || devId >= MAX_DEVICES) return nullptr;
    if (bytes > g_fp8ScratchSize[devId]) {
        cudaSetDevice(devId);
        if (g_fp8Scratch[devId]) cudaFree(g_fp8Scratch[devId]);
        cudaMalloc(&g_fp8Scratch[devId], bytes);
        g_fp8ScratchSize[devId] = bytes;
    }
    return (__nv_bfloat16 *)g_fp8Scratch[devId];
}

// ===========================================================================
// CudaLinearBF16
//   input  [batch, inDim]  BF16
//   weight [outDim, inDim] BF16
//   bias   [outDim]        FP32 or nullptr
//   output [batch, outDim] FP32
// ===========================================================================
extern "C" {

void CudaLinearBF16(const void *input, const void *weight, const void *bias,
                    void *output, int batch, int inDim, int outDim, int devId) {
    cudaSetDevice(devId);
    cublasHandle_t handle = GetCublasHandle(devId);
    if (!handle) return;

    const float alpha = 1.0f, beta = 0.0f;

    if (batch >= 8) {
        // Use cuBLAS GEMM for larger batches.
        // weight is [outDim, inDim] = [k, m], input is [batch, inDim] = [n, m]
        // We want output = input * weight^T, i.e. C = B * A^T
        // cuBLAS: C = alpha * op(A) * op(B) + beta * C
        //   A = weight [k, m], opA = CUBLAS_OP_T => A^T is [m, k], lda = m
        //   B = input  [n, m], opB = CUBLAS_OP_N => B is [n, m], ldb = m
        //   C = output [n, k], ldc = k
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     outDim, batch, inDim,
                     &alpha,
                     weight, CUDA_R_16BF, inDim,
                     input,  CUDA_R_16BF, inDim,
                     &beta,
                     output, CUDA_R_32F, outDim,
                     CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
    } else {
        // Small batch: use custom GEMV kernel
        constexpr int TPB = 256;
        constexpr int PART = 4;
        int gridX = (outDim + PART - 1) / PART;
        dim3 grid(gridX, batch);
        BF16GemvKernel<TPB, PART><<<grid, TPB>>>(
            (const __nv_bfloat16 *)input,
            (const __nv_bfloat16 *)weight,
            (float *)output,
            batch, inDim, outDim);
    }

    // Apply bias
    if (bias) {
        int total = batch * outDim;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        BiasAddKernel<<<blocks, threads>>>((float *)output, (const float *)bias,
                                           batch, outDim);
    }
}

// ===========================================================================
// CudaLinearFP8
//   input  [batch, inDim]  BF16
//   weight [outDim, inDim] FP8 E4M3 block-quantized
//   scales [outDim * ceil(inDim/blockK)] FP32
//   bias   [outDim]        FP32 or nullptr
//   output [batch, outDim] FP32
// ===========================================================================
void CudaLinearFP8(const void *input, const void *weight, const float *scales,
                   const void *bias, void *output,
                   int batch, int inDim, int outDim, int blockK, int devId) {
    cudaSetDevice(devId);
    cublasHandle_t handle = GetCublasHandle(devId);
    if (!handle) return;

    // Step 1: Dequantize FP8 weight -> BF16 scratch buffer
    size_t scratchBytes = (size_t)outDim * inDim * sizeof(__nv_bfloat16);
    __nv_bfloat16 *bf16Weight = GetFP8Scratch(devId, scratchBytes);

    {
        int threads = 128;
        // Use 2D thread block: .x iterates over blocks-of-blockK, .y iterates within a block
        dim3 blockDim(32, 4);
        FP8Block128ToBF16Kernel<<<outDim, blockDim>>>(
            (const uint8_t *)weight, scales, bf16Weight,
            outDim, inDim, blockK);
    }

    // Step 2: cuBLAS GEMM: output = input * bf16Weight^T
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(handle,
                 CUBLAS_OP_T, CUBLAS_OP_N,
                 outDim, batch, inDim,
                 &alpha,
                 bf16Weight, CUDA_R_16BF, inDim,
                 input,      CUDA_R_16BF, inDim,
                 &beta,
                 output,     CUDA_R_32F, outDim,
                 CUDA_R_32F, CUBLAS_GEMM_DEFAULT);

    // Step 3: Apply bias
    if (bias) {
        int total = batch * outDim;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        BiasAddKernel<<<blocks, threads>>>((float *)output, (const float *)bias,
                                           batch, outDim);
    }
}

} // extern "C"
