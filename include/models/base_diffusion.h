#pragma once
#include "fastdiffusion.h"
#include <string>

namespace fastdiffusion {

class BaseDiffusionModel {
public:
    WeightMap weight;
    std::string modelType;
    DataType dtype = DTYPE_BFLOAT16;
    DataType weightType = DTYPE_BFLOAT16;

    virtual ~BaseDiffusionModel() = default;
    virtual void LoadFromHF(const std::string &modelDir) = 0;
};

} // namespace fastdiffusion
