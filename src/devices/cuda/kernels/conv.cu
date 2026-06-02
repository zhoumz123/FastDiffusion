#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>

namespace fastdiffusion {

// Bias add kernel for 3D conv output: [N, C, T, H, W] + [C]
__global__ void BiasAdd3DKernel(__nv_bfloat16 *output, const __nv_bfloat16 *bias,
                                 int n, int c, int spatial) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * c * spatial;
    if (idx >= total) return;
    int cIdx = (idx / spatial) % c;
    float val = __bfloat162float(output[idx]) + __bfloat162float(bias[cIdx]);
    output[idx] = __float2bfloat16(val);
}

// Bias add kernel for 2D conv output: [N, C, H, W] + [C]
__global__ void BiasAdd2DKernel(__nv_bfloat16 *output, const __nv_bfloat16 *bias,
                                 int n, int c, int spatial) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * c * spatial;
    if (idx >= total) return;
    int cIdx = (idx / spatial) % c;
    float val = __bfloat162float(output[idx]) + __bfloat162float(bias[cIdx]);
    output[idx] = __float2bfloat16(val);
}

// 3D Convolution kernel for [N, C_in, T, H, W] x [C_out, C_in, kT, kH, kW]
// Using naive direct convolution (slow but correct)
__global__ void Conv3dKernel(const __nv_bfloat16 *__restrict__ input,
                              const __nv_bfloat16 *__restrict__ weight,
                              __nv_bfloat16 *output,
                              int batch, int inC, int outC,
                              int inT, int inH, int inW,
                              int kT, int kH, int kW,
                              int outT, int outH, int outW,
                              int strideT, int strideH, int strideW,
                              int padT, int padH, int padW) {
    int n = blockIdx.z;
    int c = blockIdx.y;
    int t = blockIdx.x / (outH * outW);
    int hwIdx = blockIdx.x % (outH * outW);
    int h = hwIdx / outW;
    int w = hwIdx % outW;

    if (n >= batch || c >= outC || t >= outT || h >= outH || w >= outW) return;

    float sum = 0.0f;
    int inTStart = t * strideT - padT;
    int inHStart = h * strideH - padH;
    int inWStart = w * strideW - padW;

    for (int ic = 0; ic < inC; ic++) {
        for (int kt = 0; kt < kT; kt++) {
            int inTIdx = inTStart + kt;
            if (inTIdx < 0 || inTIdx >= inT) continue;
            for (int kh = 0; kh < kH; kh++) {
                int inHIdx = inHStart + kh;
                if (inHIdx < 0 || inHIdx >= inH) continue;
                for (int kw = 0; kw < kW; kw++) {
                    int inWIdx = inWStart + kw;
                    if (inWIdx < 0 || inWIdx >= inW) continue;

                    size_t inputIdx = ((size_t)n * inC + ic) * inT * inH * inW +
                                      inTIdx * inH * inW + inHIdx * inW + inWIdx;
                    size_t weightIdx = ((size_t)c * inC + ic) * kT * kH * kW +
                                       kt * kH * kW + kh * kW + kw;

                    float inVal = __bfloat162float(input[inputIdx]);
                    float wVal = __bfloat162float(weight[weightIdx]);
                    sum += inVal * wVal;
                }
            }
        }
    }

    size_t outIdx = ((size_t)n * outC + c) * outT * outH * outW +
                     t * outH * outW + h * outW + w;
    output[outIdx] = __float2bfloat16(sum);
}

// 2D Convolution kernel for [N, C_in, H, W] x [C_out, C_in, kH, kW]
__global__ void Conv2dKernel(const __nv_bfloat16 *__restrict__ input,
                              const __nv_bfloat16 *__restrict__ weight,
                              __nv_bfloat16 *output,
                              int batch, int inC, int outC,
                              int inH, int inW,
                              int kH, int kW,
                              int outH, int outW,
                              int strideH, int strideW,
                              int padH, int padW) {
    int n = blockIdx.z;
    int c = blockIdx.y;
    int idx = blockIdx.x;
    int h = idx / outW;
    int w = idx % outW;

    if (n >= batch || c >= outC || h >= outH || w >= outW) return;

    float sum = 0.0f;
    int inHStart = h * strideH - padH;
    int inWStart = w * strideW - padW;

    for (int ic = 0; ic < inC; ic++) {
        for (int kh = 0; kh < kH; kh++) {
            int inHIdx = inHStart + kh;
            if (inHIdx < 0 || inHIdx >= inH) continue;
            for (int kw = 0; kw < kW; kw++) {
                int inWIdx = inWStart + kw;
                if (inWIdx < 0 || inWIdx >= inW) continue;

                size_t inputIdx = ((size_t)n * inC + ic) * inH * inW +
                                  inHIdx * inW + inWIdx;
                size_t weightIdx = ((size_t)c * inC + ic) * kH * kW +
                                   kh * kW + kw;

                float inVal = __bfloat162float(input[inputIdx]);
                float wVal = __bfloat162float(weight[weightIdx]);
                sum += inVal * wVal;
            }
        }
    }

    size_t outIdx = ((size_t)n * outC + c) * outH * outW +
                     h * outW + w;
    output[outIdx] = __float2bfloat16(sum);
}

static void Conv3dImpl(const void *input, const void *weight, const void *bias,
                       void *output, int batch, int inC, int outC,
                       int it, int ih, int iw,
                       int kt, int kh, int kw,
                       int strideT, int strideH, int strideW,
                       int padT, int padH, int padW, int devId) {
    cudaSetDevice(devId);

    int ot = (it + 2 * padT - kt) / strideT + 1;
    int oh = (ih + 2 * padH - kh) / strideH + 1;
    int ow = (iw + 2 * padW - kw) / strideW + 1;

    // Zero output
    size_t outBytes = (size_t)batch * outC * ot * oh * ow * sizeof(__nv_bfloat16);
    cudaMemset(output, 0, outBytes);

    // Launch convolution kernel
    dim3 gridDim(ot * oh * ow, outC, batch);
    Conv3dKernel<<<gridDim, 128>>>((const __nv_bfloat16 *)input,
                                    (const __nv_bfloat16 *)weight,
                                    (__nv_bfloat16 *)output,
                                    batch, inC, outC,
                                    it, ih, iw,
                                    kt, kh, kw,
                                    ot, oh, ow,
                                    strideT, strideH, strideW,
                                    padT, padH, padW);
    cudaDeviceSynchronize();

    if (bias) {
        int spatial = ot * oh * ow;
        int total = batch * outC * spatial;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        BiasAdd3DKernel<<<blocks, threads>>>((__nv_bfloat16 *)output,
                                              (const __nv_bfloat16 *)bias,
                                              batch, outC, spatial);
        cudaDeviceSynchronize();
    }
}

static void Conv2dImpl(const void *input, const void *weight, const void *bias,
                       void *output, int batch, int inC, int outC,
                       int ih, int iw,
                       int kh, int kw,
                       int strideH, int strideW,
                       int padH, int padW, int devId) {
    cudaSetDevice(devId);

    int oh = (ih + 2 * padH - kh) / strideH + 1;
    int ow = (iw + 2 * padW - kw) / strideW + 1;

    // Zero output
    size_t outBytes = (size_t)batch * outC * oh * ow * sizeof(__nv_bfloat16);
    cudaMemset(output, 0, outBytes);

    // Launch convolution kernel
    dim3 gridDim(oh * ow, outC, batch);
    Conv2dKernel<<<gridDim, 128>>>((const __nv_bfloat16 *)input,
                                    (const __nv_bfloat16 *)weight,
                                    (__nv_bfloat16 *)output,
                                    batch, inC, outC,
                                    ih, iw,
                                    kh, kw,
                                    oh, ow,
                                    strideH, strideW,
                                    padH, padW);
    cudaDeviceSynchronize();

    if (bias) {
        int spatial = oh * ow;
        int total = batch * outC * spatial;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        BiasAdd2DKernel<<<blocks, threads>>>((__nv_bfloat16 *)output,
                                              (const __nv_bfloat16 *)bias,
                                              batch, outC, spatial);
        cudaDeviceSynchronize();
    }
}

} // namespace fastdiffusion

extern "C" {

void CudaConv3d(const void *input, const void *weight, const void *bias,
                void *output, int batchSize,
                int inC, int outC,
                int inT, int inH, int inW,
                int kT, int kH, int kW,
                int strideT, int strideH, int strideW,
                int padT, int padH, int padW, int devId) {
    fastdiffusion::Conv3dImpl(input, weight, bias, output, batchSize, inC, outC,
                          inT, inH, inW, kT, kH, kW,
                          strideT, strideH, strideW,
                          padT, padH, padW, devId);
}

void CudaConv2d(const void *input, const void *weight, const void *bias,
                void *output, int batchSize,
                int inC, int outC,
                int inH, int inW,
                int kH, int kW,
                int strideH, int strideW,
                int padH, int padW, int devId) {
    fastdiffusion::Conv2dImpl(input, weight, bias, output, batchSize, inC, outC,
                          inH, inW, kH, kW,
                          strideH, strideW,
                          padH, padW, devId);
}

} // extern "C"
