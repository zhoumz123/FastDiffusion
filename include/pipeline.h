#pragma once
#include "fastdiffusion.h"
#include "scheduler.h"
#include "models/wan_model.h"
#include "models/wan_vae.h"
#include <vector>
#include <cstdint>

namespace fastdiffusion {

class FastDiffusionPipeline {
    WanModel model_;
    WanVAE vae_;
    EulerScheduler scheduler_;
    Tensor motionFrameLatent_;
    uint64_t currentSeed_ = 42;
    Tensor context_, refLatent_, mask_;
    bool prepared_ = false;

public:
    bool Init(const std::string &modelDir, const std::vector<int> &gpuIds);
    void Prepare(const float *contextData, int ctxTokens, int ctxDim,
                 const float *refData, int refC, int refT, int refH, int refW,
                 const float *maskData, int maskC, int maskT, int maskH, int maskW);
    void GenerateChunk(const float *audioData, int audioT, int audioCtxTokens, int audioDim,
                       float *outputFrames, int maxFrameBytes);
    void SetSeed(uint64_t seed);
    void SetMotionFrames(const float *data, int c, int t, int h, int w);
    void GetMotionFrames(float *data, int maxBytes);
};

} // namespace fastdiffusion
