#pragma once
#include "device.h"

namespace fastdiffusion {

class CudaDevice : public BaseDevice {
public:
    CudaDevice();
    void* Malloc(int bytes, int deviceId) override;
    void Free(void *ptr, int deviceId) override;
    void CopyToCPU(void *dst, const void *src, size_t bytes, int deviceId) override;
    void CopyFromCPU(void *dst, const void *src, size_t bytes, int deviceId) override;
};

} // namespace fastdiffusion
