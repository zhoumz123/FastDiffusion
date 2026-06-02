#pragma once
#include "fastdiffusion.h"
#include <vector>
#include <cmath>

namespace fastdiffusion {

class EulerScheduler {
    float shift_ = 5.0f;
    std::vector<float> timesteps_;

    static float TransformTimestep(float t, float shift) {
        float x = t / 1000.0f;
        return 1000.0f * (shift * x) / (1.0f + (shift - 1.0f) * x);
    }

public:
    void SetTimesteps(int numSteps, float shift = 5.0f) {
        shift_ = shift;
        timesteps_.clear();
        for (int i = numSteps; i >= 0; i--) {
            float t = (float)i / numSteps * 1000.0f;
            timesteps_.push_back(TransformTimestep(t, shift));
        }
    }
    const std::vector<float>& GetTimesteps() const { return timesteps_; }
    int GetNumSteps() const { return (int)timesteps_.size() - 1; }
};

} // namespace fastdiffusion
