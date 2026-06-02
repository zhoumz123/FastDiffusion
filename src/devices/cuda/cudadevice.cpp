#include "devices/cuda/cudadevice.h"
#include "cuda_kernels.h"
#include "fastdiffusion.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace fastdiffusion {

// --- Operator stub classes ---

class CudaLinearOp : public BaseOperator {
    void *d_scalesCache = nullptr;
    size_t d_scalesCacheBytes = 0;
    int d_scalesCacheDevId = -1;

    const float *EnsureScalesOnDevice(Tensor *weight, int devId) {
        if (weight->scales.empty()) return nullptr;
        int blockK = weight->blockK > 0 ? weight->blockK : 128;
        int outDim = weight->dims[0];
        int inDim = weight->dims[1];
        int numBlocks = (inDim + blockK - 1) / blockK;
        size_t bytes = (size_t)outDim * numBlocks * sizeof(float);
        if (d_scalesCacheDevId != devId || bytes > d_scalesCacheBytes) {
            cudaSetDevice(devId);
            if (d_scalesCache) cudaFree(d_scalesCache);
            cudaMalloc(&d_scalesCache, bytes);
            d_scalesCacheBytes = bytes;
            d_scalesCacheDevId = devId;
        }
        cudaMemcpy(d_scalesCache, weight->scales.data(), bytes,
                   cudaMemcpyHostToDevice);
        return (const float *)d_scalesCache;
    }

public:
    ~CudaLinearOp() {
        if (d_scalesCache) cudaFree(d_scalesCache);
    }
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *output = tensors["output"];
        int batch = input->dims[0];
        int outDim = weight->dims[0];
        output->dtype = input->dtype;
        output->dims = {batch, outDim};
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *bias = tensors["bias"];
        auto *output = tensors["output"];
        int batch = input->dims[0];
        int inDim = input->dims[1];
        int outDim = weight->dims[0];
        int devId = output->deviceId;
        if (weight->dtype == DTYPE_FP8_E4M3 || weight->dtype == DTYPE_FP8_E4M3_BLOCK) {
            int blockK = weight->blockK > 0 ? weight->blockK : 128;
            const float *dScales = EnsureScalesOnDevice(weight, devId);
            CudaLinearFP8(input->cudaData, weight->cudaData, dScales,
                          bias ? bias->cudaData : nullptr,
                          output->cudaData, batch, inDim, outDim, blockK, devId);
        } else {
            CudaLinearBF16(input->cudaData, weight->cudaData,
                           bias ? bias->cudaData : nullptr,
                           output->cudaData, batch, inDim, outDim, devId);
        }
    }
};

class CudaAttentionOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &intParams) override {
        auto *q = tensors["q"];
        auto *output = tensors["output"];
        int batch = q->dims[0];
        int numQoHeads = intParams.at("numQoHeads");
        int headDim = q->dims[2];
        output->dtype = q->dtype;
        output->dims = {batch, numQoHeads, headDim};
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &floatParams, IntDict &intParams) override {
        auto *q = tensors["q"];
        auto *k = tensors["k"];
        auto *v = tensors["v"];
        auto *output = tensors["output"];
        int batch = q->dims[0];
        int numQoHeads = intParams.at("numQoHeads");
        int numKvHeads = intParams.at("numKvHeads");
        int headDim = q->dims[2];
        int seqLen = q->dims[1];
        float scale = floatParams.at("scale");
        int devId = output->deviceId;
        CudaFlashAttention(q->cudaData, k->cudaData, v->cudaData,
                           output->cudaData, batch, numQoHeads, numKvHeads,
                           headDim, seqLen, scale, devId);
    }
};

class CudaRMSNormOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        output->dtype = input->dtype;
        output->dims = input->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &floatParams, IntDict &) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *output = tensors["output"];
        int batch = input->dims[0];
        int dim = input->dims[1];
        float epsilon = floatParams.at("epsilon");
        int devId = output->deviceId;
        CudaRMSNorm(input->cudaData, weight->cudaData, output->cudaData,
                    batch, dim, epsilon, devId);
    }
};

class CudaLayerNormOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        output->dtype = input->dtype;
        output->dims = input->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &floatParams, IntDict &) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *bias = tensors["bias"];
        auto *output = tensors["output"];
        int batch = input->dims[0];
        int dim = input->dims[1];
        float epsilon = floatParams.at("epsilon");
        int devId = output->deviceId;
        CudaLayerNorm(input->cudaData, weight->cudaData,
                      bias ? bias->cudaData : nullptr,
                      output->cudaData, batch, dim, epsilon, devId);
    }
};

class CudaGeluOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        output->dtype = input->dtype;
        output->dims = input->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        int n = input->Count();
        int devId = output->deviceId;
        CudaGelu(input->cudaData, output->cudaData, n, devId);
    }
};

class CudaSiluOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        output->dtype = input->dtype;
        output->dims = input->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        int n = input->Count();
        int devId = output->deviceId;
        CudaSilu(input->cudaData, output->cudaData, n, devId);
    }
};

class CudaReluOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        output->dtype = input->dtype;
        output->dims = input->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        int n = input->Count();
        int devId = output->deviceId;
        CudaRelu(input->cudaData, output->cudaData, n, devId);
    }
};

class CudaSigmoidOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        output->dtype = input->dtype;
        output->dims = input->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        int n = input->Count();
        int devId = output->deviceId;
        CudaSigmoid(input->cudaData, output->cudaData, n, devId);
    }
};

class CudaMulOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *a = tensors["a"];
        auto *output = tensors["output"];
        output->dtype = a->dtype;
        output->dims = a->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *a = tensors["a"];
        auto *b = tensors["b"];
        auto *output = tensors["output"];
        int n = a->Count();
        int devId = output->deviceId;
        CudaMul(a->cudaData, b->cudaData, output->cudaData, n, devId);
    }
};

class CudaAddOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *a = tensors["a"];
        auto *output = tensors["output"];
        output->dtype = a->dtype;
        output->dims = a->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *a = tensors["a"];
        auto *b = tensors["b"];
        auto *output = tensors["output"];
        int n = a->Count();
        int devId = output->deviceId;
        CudaAdd(a->cudaData, b->cudaData, output->cudaData, n, devId);
    }
};

class CudaCatOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &intParams) override {
        auto *a = tensors["a"];
        auto *b = tensors["b"];
        auto *output = tensors["output"];
        int axis = intParams.at("axis");
        output->dtype = a->dtype;
        output->dims = a->dims;
        output->dims[axis] = a->dims[axis] + b->dims[axis];
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &intParams) override {
        auto *a = tensors["a"];
        auto *b = tensors["b"];
        auto *output = tensors["output"];
        int axis = intParams.at("axis");
        int dimA = a->dims[axis];
        int dimB = b->dims[axis];
        int outerDim = 1;
        for (int i = 0; i < axis; i++) outerDim *= a->dims[i];
        int innerDim = 1;
        for (int i = axis + 1; i < (int)a->dims.size(); i++) innerDim *= a->dims[i];
        int devId = output->deviceId;
        CudaCat(a->cudaData, b->cudaData, output->cudaData,
                dimA, dimB, outerDim, innerDim, devId);
    }
};

class CudaConv3dOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *output = tensors["output"];
        int strideT = intParams.at("strideT");
        int strideH = intParams.at("strideH");
        int strideW = intParams.at("strideW");
        int padT = intParams.at("padT");
        int padH = intParams.at("padH");
        int padW = intParams.at("padW");
        int batchSize = input->dims[0];
        int outC = weight->dims[0];
        int inT = input->dims[2];
        int inH = input->dims[3];
        int inW = input->dims[4];
        int kT = weight->dims[2];
        int kH = weight->dims[3];
        int kW = weight->dims[4];
        int outT = (inT + 2 * padT - kT) / strideT + 1;
        int outH = (inH + 2 * padH - kH) / strideH + 1;
        int outW = (inW + 2 * padW - kW) / strideW + 1;
        output->dtype = input->dtype;
        output->dims = {batchSize, outC, outT, outH, outW};
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *bias = tensors["bias"];
        auto *output = tensors["output"];
        int batchSize = input->dims[0];
        int inC = input->dims[1];
        int outC = weight->dims[0];
        int inT = input->dims[2], inH = input->dims[3], inW = input->dims[4];
        int kT = weight->dims[2], kH = weight->dims[3], kW = weight->dims[4];
        int strideT = intParams.at("strideT");
        int strideH = intParams.at("strideH");
        int strideW = intParams.at("strideW");
        int padT = intParams.at("padT");
        int padH = intParams.at("padH");
        int padW = intParams.at("padW");
        int devId = output->deviceId;
        CudaConv3d(input->cudaData, weight->cudaData,
                   bias ? bias->cudaData : nullptr,
                   output->cudaData, batchSize, inC, outC,
                   inT, inH, inW, kT, kH, kW,
                   strideT, strideH, strideW, padT, padH, padW, devId);
    }
};

class CudaConv2dOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *output = tensors["output"];
        int strideH = intParams.at("strideH");
        int strideW = intParams.at("strideW");
        int padH = intParams.at("padH");
        int padW = intParams.at("padW");
        int batchSize = input->dims[0];
        int outC = weight->dims[0];
        int inH = input->dims[2];
        int inW = input->dims[3];
        int kH = weight->dims[2];
        int kW = weight->dims[3];
        int oH = (inH + 2 * padH - kH) / strideH + 1;
        int oW = (inW + 2 * padW - kW) / strideW + 1;
        output->dtype = input->dtype;
        output->dims = {batchSize, outC, oH, oW};
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *bias = tensors["bias"];
        auto *output = tensors["output"];
        int batchSize = input->dims[0];
        int inC = input->dims[1];
        int outC = weight->dims[0];
        int inH = input->dims[2], inW = input->dims[3];
        int kH = weight->dims[2], kW = weight->dims[3];
        int strideH = intParams.at("strideH");
        int strideW = intParams.at("strideW");
        int padH = intParams.at("padH");
        int padW = intParams.at("padW");
        int devId = output->deviceId;
        CudaConv2d(input->cudaData, weight->cudaData,
                   bias ? bias->cudaData : nullptr,
                   output->cudaData, batchSize, inC, outC,
                   inH, inW, kH, kW, strideH, strideW, padH, padW, devId);
    }
};

class CudaLinearGeluOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *output = tensors["output"];
        int batch = input->dims[0];
        int outDim = weight->dims[0];
        output->dtype = input->dtype;
        output->dims = {batch, outDim};
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *bias = tensors["bias"];
        auto *output = tensors["output"];
        int batch = input->dims[0];
        int inDim = input->dims[1];
        int outDim = weight->dims[0];
        int devId = output->deviceId;
        CudaLinearGelu(input->cudaData, weight->cudaData,
                       bias ? bias->cudaData : nullptr,
                       output->cudaData, batch, inDim, outDim, devId);
    }
};

class CudaAdaLNFusedOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *input = tensors["input"];
        auto *output = tensors["output"];
        output->dtype = input->dtype;
        output->dims = input->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &floatParams, IntDict &) override {
        auto *input = tensors["input"];
        auto *shift = tensors["shift"];
        auto *scale = tensors["scale"];
        auto *weight = tensors["weight"];
        auto *output = tensors["output"];
        int batch = input->dims[0];
        int dim = input->dims[1];
        float epsilon = floatParams.at("epsilon");
        int devId = output->deviceId;
        CudaAdaLNFused(input->cudaData, shift->cudaData, scale->cudaData,
                       weight->cudaData, output->cudaData,
                       batch, dim, epsilon, devId);
    }
};

class CudaGateUpSiluOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *gate = tensors["gate"];
        auto *output = tensors["output"];
        output->dtype = gate->dtype;
        output->dims = gate->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &) override {
        auto *gate = tensors["gate"];
        auto *up = tensors["up"];
        auto *output = tensors["output"];
        int batch = gate->dims[0];
        int dim = gate->dims[1];
        int devId = output->deviceId;
        CudaGateUpSilu(gate->cudaData, up->cudaData, output->cudaData,
                       batch, dim, devId);
    }
};

class CudaQKVRoPE3DOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *qOut = tensors["qOut"];
        auto *kOut = tensors["kOut"];
        auto *vOut = tensors["vOut"];
        int batchSize = input->dims[0];
        int numHeads = intParams.at("numHeads");
        int headDim = intParams.at("headDim");
        int seqLen = input->dims[1];
        qOut->dtype = input->dtype;
        qOut->dims = {batchSize, numHeads, seqLen, headDim};
        kOut->dtype = input->dtype;
        kOut->dims = {batchSize, numHeads, seqLen, headDim};
        vOut->dtype = input->dtype;
        vOut->dims = {batchSize, numHeads, seqLen, headDim};
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &floatParams, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *wq = tensors["wq"];
        auto *wk = tensors["wk"];
        auto *wv = tensors["wv"];
        auto *rqNorm = tensors["rqNorm"];
        auto *rkNorm = tensors["rkNorm"];
        auto *qOut = tensors["qOut"];
        auto *kOut = tensors["kOut"];
        auto *vOut = tensors["vOut"];
        int batchSize = input->dims[0];
        int numHeads = intParams.at("numHeads");
        int headDim = intParams.at("headDim");
        int dimT = intParams.at("dimT");
        int dimH = intParams.at("dimH");
        int dimW = intParams.at("dimW");
        int seqLenT = intParams.at("seqLenT");
        int seqLenH = intParams.at("seqLenH");
        int seqLenW = intParams.at("seqLenW");
        float theta = floatParams.at("theta");
        int devId = qOut->deviceId;
        CudaQKVRoPE3D(input->cudaData, wq->cudaData, wk->cudaData, wv->cudaData,
                      rqNorm->cudaData, rkNorm->cudaData,
                      qOut->cudaData, kOut->cudaData, vOut->cudaData,
                      batchSize, numHeads, headDim,
                      dimT, dimH, dimW, seqLenT, seqLenH, seqLenW,
                      theta, devId);
    }
};

class CudaConv3dSiLUOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *output = tensors["output"];
        int strideT = intParams.at("strideT");
        int strideH = intParams.at("strideH");
        int strideW = intParams.at("strideW");
        int padT = intParams.at("padT");
        int padH = intParams.at("padH");
        int padW = intParams.at("padW");
        int batchSize = input->dims[0];
        int outC = weight->dims[0];
        int inT = input->dims[2];
        int inH = input->dims[3];
        int inW = input->dims[4];
        int kT = weight->dims[2];
        int kH = weight->dims[3];
        int kW = weight->dims[4];
        int outT = (inT + 2 * padT - kT) / strideT + 1;
        int outH = (inH + 2 * padH - kH) / strideH + 1;
        int outW = (inW + 2 * padW - kW) / strideW + 1;
        output->dtype = input->dtype;
        output->dims = {batchSize, outC, outT, outH, outW};
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &, IntDict &intParams) override {
        auto *input = tensors["input"];
        auto *weight = tensors["weight"];
        auto *bias = tensors["bias"];
        auto *output = tensors["output"];
        int batchSize = input->dims[0];
        int inC = input->dims[1];
        int outC = weight->dims[0];
        int inT = input->dims[2], inH = input->dims[3], inW = input->dims[4];
        int kT = weight->dims[2], kH = weight->dims[3], kW = weight->dims[4];
        int strideT = intParams.at("strideT");
        int strideH = intParams.at("strideH");
        int strideW = intParams.at("strideW");
        int padT = intParams.at("padT");
        int padH = intParams.at("padH");
        int padW = intParams.at("padW");
        int devId = output->deviceId;
        CudaConv3dSiLU(input->cudaData, weight->cudaData,
                       bias ? bias->cudaData : nullptr,
                       output->cudaData, batchSize, inC, outC,
                       inT, inH, inW, kT, kH, kW,
                       strideT, strideH, strideW, padT, padH, padW, devId);
    }
};

class CudaSampleEulerOp : public BaseOperator {
public:
    void Reshape(const std::string &, TensorDict &tensors,
                 FloatDict &, IntDict &) override {
        auto *latent = tensors["latent"];
        auto *output = tensors["output"];
        output->dtype = latent->dtype;
        output->dims = latent->dims;
    }
    void Run(const std::string &, TensorDict &tensors,
             FloatDict &floatParams, IntDict &intParams) override {
        auto *latent = tensors["latent"];
        auto *noisePred = tensors["noisePred"];
        auto *output = tensors["output"];
        int n = latent->Count();
        float tCur = floatParams.at("tCur");
        float tNext = floatParams.at("tNext");
        uint64_t seed = ((uint64_t)intParams.at("seed_high") << 32) |
                        (uint64_t)(uint32_t)intParams.at("seed_low");
        int devId = output->deviceId;
        CudaSampleEuler(latent->cudaData, noisePred->cudaData,
                        output->cudaData, n, tCur, tNext, seed, devId);
    }
};

// --- CudaDevice implementation ---

CudaDevice::CudaDevice() {
    deviceType = "cuda";
    deviceName = "CUDA";
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    for (int i = 0; i < deviceCount; i++) {
        deviceIds.push_back(i);
    }

    ops["Linear"] = new CudaLinearOp();
    ops["Attention"] = new CudaAttentionOp();
    ops["RMSNorm"] = new CudaRMSNormOp();
    ops["LayerNorm"] = new CudaLayerNormOp();
    ops["GELU"] = new CudaGeluOp();
    ops["SiLU"] = new CudaSiluOp();
    ops["ReLU"] = new CudaReluOp();
    ops["Sigmoid"] = new CudaSigmoidOp();
    ops["Mul"] = new CudaMulOp();
    ops["Add"] = new CudaAddOp();
    ops["Cat"] = new CudaCatOp();
    ops["Conv3d"] = new CudaConv3dOp();
    ops["Conv2d"] = new CudaConv2dOp();
    ops["LinearGelu"] = new CudaLinearGeluOp();
    ops["AdaLNFused"] = new CudaAdaLNFusedOp();
    ops["GateUpSilu"] = new CudaGateUpSiluOp();
    ops["QKVRoPE3D"] = new CudaQKVRoPE3DOp();
    ops["Conv3dSiLU"] = new CudaConv3dSiLUOp();
    ops["SampleEuler"] = new CudaSampleEulerOp();
}

void* CudaDevice::Malloc(int bytes, int deviceId) {
    return CudaMalloc((size_t)bytes, deviceId);
}

void CudaDevice::Free(void *ptr, int deviceId) {
    (void)deviceId;
    CudaFree(ptr);
}

void CudaDevice::CopyToCPU(void *dst, const void *src, size_t bytes, int deviceId) {
    CudaCopyToHost(dst, src, bytes, deviceId);
}

void CudaDevice::CopyFromCPU(void *dst, const void *src, size_t bytes, int deviceId) {
    CudaCopyToDevice(dst, src, bytes, deviceId);
}

} // namespace fastdiffusion
