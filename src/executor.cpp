#include "executor.h"
#include "fastdiffusion.h"
#include <cstdio>

namespace fastdiffusion {

static Executor gExecutor;

Executor *GetExecutor() {
    return &gExecutor;
}

void Executor::AddDevice(BaseDevice *device) {
    devices.push_back(device);
}

bool Executor::HasDevice(const std::string &deviceType) const {
    for (auto *d : devices) {
        if (d->deviceType == deviceType) return true;
    }
    return false;
}

BaseDevice* Executor::GetDevice(const std::string &deviceType) {
    for (auto *d : devices) {
        if (d->deviceType == deviceType) return d;
    }
    return nullptr;
}

void Executor::Run(const std::string &opType, TensorDict &tensors,
                   FloatDict &floatParams, IntDict &intParams) {
    for (auto *device : devices) {
        if (!device->CanRun(opType, tensors, floatParams, intParams)) continue;

        int devId = device->deviceIds.empty() ? 0 : device->deviceIds[0];
        for (auto &kv : tensors) {
            if (kv.first == "output") continue;
            if (kv.second->device != DEVICE_CUDA || kv.second->deviceId != devId) {
                kv.second->ToDevice(DEVICE_CUDA, devId, true);
            }
        }

        device->Reshape(opType, tensors, floatParams, intParams);

        auto outIt = tensors.find("output");
        if (outIt != tensors.end() && outIt->second->Count() > 0) {
            Tensor *output = outIt->second;
            if (output->cudaData == nullptr && output->cpuData == nullptr) {
                output->Allocate(DEVICE_CUDA, devId);
            }
        }

        device->Run(opType, tensors, floatParams, intParams);
        return;
    }

    fprintf(stderr, "Executor: no device can run op \"%s\"\n", opType.c_str());
}

} // namespace fastdiffusion
