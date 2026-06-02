#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Linear
void CudaLinearFP8(const void *input, const void *weight, const float *scales,
                   const void *bias, void *output,
                   int batch, int inDim, int outDim, int blockK, int devId);
void CudaLinearBF16(const void *input, const void *weight, const void *bias,
                    void *output, int batch, int inDim, int outDim, int devId);

// Attention
void CudaFlashAttention(const void *q, const void *k, const void *v, void *output,
                        int batch, int numQoHeads, int numKvHeads, int headDim,
                        int seqLen, float scale, int devId);

// Norm
void CudaRMSNorm(const void *input, const void *weight, void *output,
                 int batch, int dim, float epsilon, int devId);
void CudaLayerNorm(const void *input, const void *weight, const void *bias,
                   void *output, int batch, int dim, float epsilon, int devId);

// Activations
void CudaGelu(const void *input, void *output, int n, int devId);
void CudaSilu(const void *input, void *output, int n, int devId);
void CudaRelu(const void *input, void *output, int n, int devId);
void CudaSigmoid(const void *input, void *output, int n, int devId);

// Elementwise
void CudaMul(const void *a, const void *b, void *output, int n, int devId);
void CudaAdd(const void *a, const void *b, void *output, int n, int devId);
void CudaCat(const void *a, const void *b, void *output,
             int dimA, int dimB, int outerDim, int innerDim, int devId);
void CudaBiasAdd(const void *input, const void *bias, void *output,
                 int batch, int dim, int devId);

// Conv
void CudaConv3d(const void *input, const void *weight, const void *bias,
                void *output, int batchSize,
                int inC, int outC,
                int inT, int inH, int inW,
                int kT, int kH, int kW,
                int strideT, int strideH, int strideW,
                int padT, int padH, int padW, int devId);
void CudaConv2d(const void *input, const void *weight, const void *bias,
                void *output, int batchSize,
                int inC, int outC,
                int inH, int inW,
                int kH, int kW,
                int strideH, int strideW,
                int padH, int padW, int devId);

// Fused
void CudaLinearGelu(const void *input, const void *weight, const void *bias,
                    void *output, int batch, int inDim, int outDim, int devId);
void CudaAdaLNFused(const void *input, const void *shift, const void *scale,
                    const void *weight, void *output,
                    int batch, int dim, float epsilon, int devId);
void CudaGateUpSilu(const void *gate, const void *up, void *output,
                    int batch, int dim, int devId);
void CudaQKVRoPE3D(const void *input, const void *wq, const void *wk, const void *wv,
                   const void *rqNorm, const void *rkNorm,
                   void *qOut, void *kOut, void *vOut,
                   int batchSize, int numHeads, int headDim,
                   int dimT, int dimH, int dimW,
                   int seqLenT, int seqLenH, int seqLenW,
                   float theta, int devId);
void CudaConv3dSiLU(const void *input, const void *weight, const void *bias,
                    void *output, int batchSize,
                    int inC, int outC,
                    int inT, int inH, int inW,
                    int kT, int kH, int kW,
                    int strideT, int strideH, int strideW,
                    int padT, int padH, int padW, int devId);
void CudaSampleEuler(const void *latent, const void *noisePred,
                     void *output, int n, float tCur, float tNext,
                     uint64_t seed, int devId);

#ifdef __cplusplus
} // extern "C"
#endif
