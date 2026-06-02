#pragma once

#include "fastdiffusion.h"
#include <string>
#include <vector>

namespace fastdiffusion {

class SafeTensors {
    struct Impl;
    Impl *impl;

public:
    SafeTensors();
    ~SafeTensors();

    // Load safetensors file
    bool Load(const std::string &filepath);

    // Get tensor names
    std::vector<std::string> GetTensorNames() const;

    // Check if tensor exists
    bool HasTensor(const std::string &name) const;

    // Get tensor shape
    std::vector<size_t> GetShape(const std::string &name) const;

    // Get tensor dtype as string
    std::string GetDtype(const std::string &name) const;

    // Get tensor dtype as FastDiff DataType
    DataType GetFastDiffDtype(const std::string &name) const;

    // Get raw data pointer
    const uint8_t* GetData(const std::string &name) const;

    // Get data size in bytes
    size_t GetBytes(const std::string &name) const;

    // Get tensor element count
    size_t GetCount(const std::string &name) const;

    // Load tensor into FastDiff Tensor
    Tensor LoadTensor(const std::string &name, DataDevice device = DEVICE_CPU, int deviceId = 0) const;

private:
    size_t GetHeaderSize() const;
};

} // namespace fastdiffusion
