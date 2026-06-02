#pragma once
#include "device.h"
#include <vector>
#include <string>

namespace fastdiffusion {

class Executor {
    std::vector<BaseDevice*> devices;
public:
    void AddDevice(BaseDevice *device);
    void Run(const std::string &opType, TensorDict &tensors,
             FloatDict &floatParams, IntDict &intParams);
    bool HasDevice(const std::string &deviceType) const;
    BaseDevice* GetDevice(const std::string &deviceType);
};

Executor *GetExecutor();

} // namespace fastdiffusion
