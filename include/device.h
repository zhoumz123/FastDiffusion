#pragma once
#include <string>
#include <map>
#include <vector>

namespace fastdiffusion {

class Tensor;

typedef std::map<std::string, Tensor*> TensorDict;
typedef std::map<std::string, float> FloatDict;
typedef std::map<std::string, int> IntDict;

class BaseOperator {
public:
    virtual ~BaseOperator() = default;
    virtual bool CanRun(const std::string &opType, TensorDict &tensors,
                        FloatDict &floatParams, IntDict &intParams) { return true; }
    virtual void Reshape(const std::string &opType, TensorDict &tensors,
                         FloatDict &floatParams, IntDict &intParams);
    virtual void Run(const std::string &opType, TensorDict &tensors,
                     FloatDict &floatParams, IntDict &intParams) = 0;
};

class BaseDevice {
public:
    std::string deviceType;
    std::string deviceName;
    std::vector<int> deviceIds;
    std::map<std::string, BaseOperator*> ops;

    virtual ~BaseDevice() = default;

    bool CanRun(const std::string &opType, TensorDict &tensors,
                FloatDict &floatParams, IntDict &intParams);
    void Reshape(const std::string &opType, TensorDict &tensors,
                 FloatDict &floatParams, IntDict &intParams);
    void Run(const std::string &opType, TensorDict &tensors,
             FloatDict &floatParams, IntDict &intParams);

    virtual void* Malloc(int bytes, int deviceId) = 0;
    virtual void Free(void *ptr, int deviceId) = 0;
    virtual void CopyToCPU(void *dst, const void *src, size_t bytes, int deviceId) = 0;
    virtual void CopyFromCPU(void *dst, const void *src, size_t bytes, int deviceId) = 0;
};

} // namespace fastdiffusion
