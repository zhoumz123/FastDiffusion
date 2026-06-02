#include "device.h"
#include "fastdiffusion.h"

namespace fastdiffusion {

void BaseOperator::Reshape(const std::string &opType, TensorDict &tensors,
                           FloatDict &floatParams, IntDict &intParams) {
    auto outIt = tensors.find("output");
    auto inIt = tensors.find("input");
    if (outIt != tensors.end() && inIt != tensors.end() &&
        outIt->second != inIt->second) {
        outIt->second->dtype = inIt->second->dtype;
        outIt->second->dims = inIt->second->dims;
    }
}

bool BaseDevice::CanRun(const std::string &opType, TensorDict &tensors,
                        FloatDict &floatParams, IntDict &intParams) {
    auto it = ops.find(opType);
    if (it != ops.end()) {
        return it->second->CanRun(opType, tensors, floatParams, intParams);
    }
    return false;
}

void BaseDevice::Reshape(const std::string &opType, TensorDict &tensors,
                         FloatDict &floatParams, IntDict &intParams) {
    auto it = ops.find(opType);
    if (it != ops.end()) {
        it->second->Reshape(opType, tensors, floatParams, intParams);
    }
}

void BaseDevice::Run(const std::string &opType, TensorDict &tensors,
                     FloatDict &floatParams, IntDict &intParams) {
    auto it = ops.find(opType);
    if (it != ops.end()) {
        it->second->Run(opType, tensors, floatParams, intParams);
    }
}

} // namespace fastdiffusion
