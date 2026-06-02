#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <cassert>

namespace fastdiffusion {

enum DataType {
    DTYPE_FLOAT32 = 0,
    DTYPE_BFLOAT16,
    DTYPE_FLOAT16,
    DTYPE_FP8_E4M3,
    DTYPE_FP8_E4M3_BLOCK,
    DTYPE_INT8,
    DTYPE_INT4_NOZERO
};

enum DataDevice {
    DEVICE_CPU = 0,
    DEVICE_CUDA = 1
};

inline int DataTypeSize(DataType dt) {
    switch (dt) {
        case DTYPE_FLOAT32: return 4;
        case DTYPE_BFLOAT16: return 2;
        case DTYPE_FLOAT16: return 2;
        case DTYPE_FP8_E4M3: return 1;
        case DTYPE_FP8_E4M3_BLOCK: return 1;
        case DTYPE_INT8: return 1;
        case DTYPE_INT4_NOZERO: return 1;
        default: return 0;
    }
}

extern "C" {
void *CudaMalloc(size_t bytes, int deviceId);
void CudaFree(void *ptr);
void CudaCopyToDevice(void *dst, const void *src, size_t bytes, int deviceId);
void CudaCopyToHost(void *dst, const void *src, size_t bytes, int deviceId);
}

class Tensor {
public:
    std::vector<int> dims;
    DataType dtype = DTYPE_FLOAT32;
    DataDevice device = DEVICE_CPU;
    int deviceId = 0;
    uint8_t *cpuData = nullptr;
    void *cudaData = nullptr;

    bool isQuantized = false;
    int blockK = 0;
    std::vector<float> scales;
    std::vector<float> mins;

    bool isModelWeight = false;
    bool isDiskWeight = false;

    Tensor() = default;

    Tensor(const std::vector<int> &dims, DataType dtype = DTYPE_FLOAT32)
        : dims(dims), dtype(dtype) {}

    ~Tensor() { Free(); }

    Tensor(const Tensor &) = delete;
    Tensor &operator=(const Tensor &) = delete;

    Tensor(Tensor &&o) noexcept
        : dims(std::move(o.dims)), dtype(o.dtype), device(o.device),
          deviceId(o.deviceId), cpuData(o.cpuData), cudaData(o.cudaData),
          isQuantized(o.isQuantized), blockK(o.blockK),
          scales(std::move(o.scales)), mins(std::move(o.mins)),
          isModelWeight(o.isModelWeight), isDiskWeight(o.isDiskWeight) {
        o.cpuData = nullptr;
        o.cudaData = nullptr;
    }

    Tensor &operator=(Tensor &&o) noexcept {
        if (this != &o) {
            Free();
            dims = std::move(o.dims);
            dtype = o.dtype;
            device = o.device;
            deviceId = o.deviceId;
            cpuData = o.cpuData;
            cudaData = o.cudaData;
            isQuantized = o.isQuantized;
            blockK = o.blockK;
            scales = std::move(o.scales);
            mins = std::move(o.mins);
            isModelWeight = o.isModelWeight;
            isDiskWeight = o.isDiskWeight;
            o.cpuData = nullptr;
            o.cudaData = nullptr;
        }
        return *this;
    }

    int Count() const {
        if (dims.empty()) return 0;
        int c = 1;
        for (int d : dims) c *= d;
        return c;
    }

    size_t GetBytes() const {
        int n = Count();
        if (dtype == DTYPE_FP8_E4M3_BLOCK || dtype == DTYPE_INT4_NOZERO) {
            size_t unitSize = (dtype == DTYPE_INT4_NOZERO) ? 1 : 1;
            if (blockK > 0) {
                int blocks = (n + blockK - 1) / blockK;
                return (size_t)n * unitSize + (size_t)blocks * 4;
            }
            return (size_t)n * unitSize;
        }
        return (size_t)n * DataTypeSize(dtype);
    }

    void Allocate(DataDevice dev = DEVICE_CPU, int devId = 0) {
        Free();
        device = dev;
        deviceId = devId;
        size_t bytes = GetBytes();
        if (bytes == 0) return;
        if (dev == DEVICE_CPU) {
            cpuData = new uint8_t[bytes]();
        } else {
            cudaData = CudaMalloc(bytes, devId);
        }
    }

    void ToDevice(DataDevice dev, int devId = 0, bool copy = true) {
        if (dev == device && devId == deviceId) return;
        size_t bytes = GetBytes();
        if (!copy || bytes == 0) {
            Free();
            device = dev;
            deviceId = devId;
            if (bytes > 0) Allocate(dev, devId);
            return;
        }
        uint8_t *oldCpu = cpuData;
        void *oldCuda = cudaData;
        cpuData = nullptr;
        cudaData = nullptr;
        DataDevice oldDev = device;
        device = dev;
        deviceId = devId;
        if (dev == DEVICE_CPU) {
            cpuData = new uint8_t[bytes]();
            if (oldDev == DEVICE_CUDA && oldCuda) {
                CudaCopyToHost(cpuData, oldCuda, bytes, devId);
            }
        } else {
            cudaData = CudaMalloc(bytes, devId);
            if (oldDev == DEVICE_CPU && oldCpu) {
                CudaCopyToDevice(cudaData, oldCpu, bytes, devId);
            }
        }
        if (oldCpu) delete[] oldCpu;
        if (oldCuda) CudaFree(oldCuda);
    }

    void CopyFrom(const Tensor &src) {
        assert(src.Count() == Count());
        assert(src.dtype == dtype);
        size_t bytes = GetBytes();
        if (device == DEVICE_CPU && src.device == DEVICE_CPU) {
            if (cpuData && src.cpuData) {
                memcpy(cpuData, src.cpuData, bytes);
            }
        } else if (device == DEVICE_CUDA && src.device == DEVICE_CPU) {
            if (cudaData && src.cpuData) {
                CudaCopyToDevice(cudaData, src.cpuData, bytes, deviceId);
            }
        } else if (device == DEVICE_CPU && src.device == DEVICE_CUDA) {
            if (cpuData && src.cudaData) {
                CudaCopyToHost(cpuData, src.cudaData, bytes, src.deviceId);
            }
        } else {
            // CUDA to CUDA: copy to host then to device as fallback
            // A real implementation would use cudaMemcpyDeviceToDevice
            assert(false);
        }
    }

    void Reshape(const std::vector<int> &newDims) {
        int newCount = 1;
        for (int d : newDims) newCount *= d;
        assert(newCount == Count());
        dims = newDims;
    }

    void Free() {
        if (cpuData) {
            delete[] cpuData;
            cpuData = nullptr;
        }
        if (cudaData) {
            CudaFree(cudaData);
            cudaData = nullptr;
        }
        scales.clear();
        mins.clear();
    }

    static Tensor Empty(const std::vector<int> &dims, DataType dtype = DTYPE_FLOAT32,
                        DataDevice dev = DEVICE_CPU, int devId = 0) {
        Tensor t(dims, dtype);
        t.Allocate(dev, devId);
        return t;
    }

    static Tensor FromCPU(const std::vector<int> &dims, const void *data,
                          DataType dtype = DTYPE_FLOAT32) {
        Tensor t(dims, dtype);
        t.Allocate(DEVICE_CPU, 0);
        size_t bytes = t.GetBytes();
        if (bytes > 0 && data) {
            memcpy(t.cpuData, data, bytes);
        }
        return t;
    }
};

struct WeightMap {
    std::map<std::string, Tensor> weight;

    Tensor &operator[](const std::string &name) {
        return weight[name];
    }

    bool Contains(const std::string &name) const {
        return weight.find(name) != weight.end();
    }
};

class Executor;
Executor *GetExecutor();

// Operator free-function declarations
void Linear(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output);
void Attention(Tensor &q, Tensor &k, Tensor &v, Tensor &output,
               int numQoHeads, int numKvHeads, float scale);
void Conv3d(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output,
            int strideT, int strideH, int strideW, int padT, int padH, int padW);
void Conv2d(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output,
            int strideH, int strideW, int padH, int padW);
void RMSNorm(Tensor &input, Tensor &weight, Tensor &output, float epsilon);
void LayerNorm(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output, float epsilon);
void GELU(Tensor &input, Tensor &output);
void SiLU(Tensor &input, Tensor &output);
void ReLU(Tensor &input, Tensor &output);
void Sigmoid(Tensor &input, Tensor &output);
void Cat(Tensor &a, Tensor &b, Tensor &output, int axis);
void Mul(Tensor &a, Tensor &b, Tensor &output);
void Add(Tensor &a, Tensor &b, Tensor &output);
void ReshapeOp(Tensor &input, Tensor &output, const std::vector<int> &newDims);
void PermuteOp(Tensor &input, Tensor &output, const std::vector<int> &perm);
void Embedding(Tensor &input, Tensor &weight, Tensor &output);
void RoPE3D(Tensor &q, Tensor &k, int dimT, int dimH, int dimW,
            int seqLenT, int seqLenH, int seqLenW, float theta);
void RoPE1D(Tensor &q, Tensor &k, int pos, int dim, float theta);
void LinearGelu(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output);
void AdaLNFused(Tensor &input, Tensor &shift, Tensor &scale, Tensor &weight, Tensor &output, float epsilon);
void GateUpSilu(Tensor &gate, Tensor &up, Tensor &output);
void QKVRoPE3D(Tensor &input, Tensor &wq, Tensor &wk, Tensor &wv,
               Tensor &rqNorm, Tensor &rkNorm,
               int numHeads, int headDim,
               int dimT, int dimH, int dimW,
               int seqLenT, int seqLenH, int seqLenW, float theta,
               Tensor &qOut, Tensor &kOut, Tensor &vOut);
void Conv3dSiLU(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output,
                int strideT, int strideH, int strideW, int padT, int padH, int padW);
void SampleEuler(Tensor &latent, Tensor &noisePred, float tCur, float tNext,
                 uint64_t seed, Tensor &output);

} // namespace fastdiffusion
