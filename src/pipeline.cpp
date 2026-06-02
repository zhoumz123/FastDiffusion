#include "pipeline.h"
#include "executor.h"
#include "devices/cuda/cudadevice.h"
#include <cstdio>
#include <cstring>

namespace fastdiffusion {

bool FastDiffusionPipeline::Init(const std::string &modelDir, const std::vector<int> &gpuIds) {
    CudaDevice *cudaDev = new CudaDevice();
    cudaDev->deviceIds = gpuIds;
    GetExecutor()->AddDevice(cudaDev);

    model_.LoadFromHF(modelDir);
    vae_.LoadFromHF(modelDir);
    scheduler_.SetTimesteps(4, 5.0f);
    return true;
}

void FastDiffusionPipeline::Prepare(const float *contextData, int ctxTokens, int ctxDim,
                               const float *refData, int refC, int refT, int refH, int refW,
                               const float *maskData, int maskC, int maskT, int maskH, int maskW) {
    int devId = 0;

    context_ = Tensor::FromCPU({1, ctxTokens, ctxDim}, contextData);
    context_.ToDevice(DEVICE_CUDA, devId, true);

    refLatent_ = Tensor::FromCPU({1, refC, refT, refH, refW}, refData);
    refLatent_.ToDevice(DEVICE_CUDA, devId, true);

    mask_ = Tensor::FromCPU({1, maskC, maskT, maskH, maskW}, maskData);
    mask_.ToDevice(DEVICE_CUDA, devId, true);

    prepared_ = true;
}

void FastDiffusionPipeline::GenerateChunk(const float *audioData, int audioT, int audioCtxTokens, int audioDim,
                                     float *outputFrames, int maxFrameBytes) {
    if (!prepared_) {
        fprintf(stderr, "FastDiffusionPipeline: Prepare() must be called before GenerateChunk()\n");
        return;
    }
    int devId = 0;

    Tensor audioEmb = Tensor::FromCPU({1, audioT, audioCtxTokens, audioDim}, audioData);
    audioEmb.ToDevice(DEVICE_CUDA, devId, true);

    const std::vector<float> &timesteps = scheduler_.GetTimesteps();
    int numSteps = scheduler_.GetNumSteps();

    Tensor latent;
    if (motionFrameLatent_.Count() > 0) {
        latent = Tensor::Empty(motionFrameLatent_.dims, DTYPE_FLOAT32, DEVICE_CUDA, devId);
        latent.CopyFrom(motionFrameLatent_);
    } else {
        // Default latent shape for Wan 14B: 16 channels, typical chunk size
        latent = Tensor::Empty({1, 16, 33, 56, 96}, DTYPE_FLOAT32, DEVICE_CUDA, devId);
    }

    for (int i = 0; i < numSteps; i++) {
        float tCur = timesteps[i];
        float tNext = timesteps[i + 1];

        Tensor noisePred;
        model_.Forward(latent, (int)tCur, context_, audioEmb, refLatent_, mask_, noisePred);

        Tensor nextLatent;
        SampleEuler(latent, noisePred, tCur, tNext, currentSeed_, nextLatent);
        latent = std::move(nextLatent);
    }

    motionFrameLatent_ = Tensor::Empty(latent.dims, DTYPE_FLOAT32, DEVICE_CUDA, devId);
    motionFrameLatent_.CopyFrom(latent);

    Tensor videoOut;
    vae_.Decode(latent, videoOut);

    videoOut.ToDevice(DEVICE_CPU, 0, true);
    size_t outBytes = videoOut.GetBytes();
    if (outBytes > (size_t)maxFrameBytes) {
        outBytes = (size_t)maxFrameBytes;
    }
    if (videoOut.cpuData && outputFrames) {
        memcpy(outputFrames, videoOut.cpuData, outBytes);
    }
}

void FastDiffusionPipeline::SetSeed(uint64_t seed) {
    currentSeed_ = seed;
}

void FastDiffusionPipeline::SetMotionFrames(const float *data, int c, int t, int h, int w) {
    motionFrameLatent_ = Tensor::FromCPU({1, c, t, h, w}, data);
    motionFrameLatent_.ToDevice(DEVICE_CUDA, 0, true);
}

void FastDiffusionPipeline::GetMotionFrames(float *data, int maxBytes) {
    if (motionFrameLatent_.Count() == 0) return;
    motionFrameLatent_.ToDevice(DEVICE_CPU, 0, true);
    size_t bytes = motionFrameLatent_.GetBytes();
    if (bytes > (size_t)maxBytes) {
        bytes = (size_t)maxBytes;
    }
    if (motionFrameLatent_.cpuData && data) {
        memcpy(data, motionFrameLatent_.cpuData, bytes);
    }
}

} // namespace fastdiffusion

// --- C API ---
extern "C" {

void *fastdiffusion_create_pipeline(const char *modelDir, const int *gpuIds, int numGpus) {
    fastdiffusion::FastDiffusionPipeline *pipe = new fastdiffusion::FastDiffusionPipeline();
    std::vector<int> gpus(gpuIds, gpuIds + numGpus);
    if (!pipe->Init(modelDir, gpus)) {
        delete pipe;
        return nullptr;
    }
    return pipe;
}

void fastdiffusion_destroy_pipeline(void *handle) {
    if (handle) {
        delete static_cast<fastdiffusion::FastDiffusionPipeline*>(handle);
    }
}

void fastdiffusion_prepare(void *handle,
                      const float *contextData, int ctxTokens, int ctxDim,
                      const float *refData, int refC, int refT, int refH, int refW,
                      const float *maskData, int maskC, int maskT, int maskH, int maskW) {
    auto *pipe = static_cast<fastdiffusion::FastDiffusionPipeline*>(handle);
    pipe->Prepare(contextData, ctxTokens, ctxDim,
                  refData, refC, refT, refH, refW,
                  maskData, maskC, maskT, maskH, maskW);
}

void fastdiffusion_generate_chunk(void *handle,
                             const float *audioData, int audioT, int audioCtxTokens, int audioDim,
                             float *outputFrames, int maxFrameBytes) {
    auto *pipe = static_cast<fastdiffusion::FastDiffusionPipeline*>(handle);
    pipe->GenerateChunk(audioData, audioT, audioCtxTokens, audioDim,
                        outputFrames, maxFrameBytes);
}

void fastdiffusion_set_seed(void *handle, uint64_t seed) {
    auto *pipe = static_cast<fastdiffusion::FastDiffusionPipeline*>(handle);
    pipe->SetSeed(seed);
}

void fastdiffusion_set_motion_frames(void *handle, const float *data, int c, int t, int h, int w) {
    auto *pipe = static_cast<fastdiffusion::FastDiffusionPipeline*>(handle);
    pipe->SetMotionFrames(data, c, t, h, w);
}

void fastdiffusion_get_motion_frames(void *handle, float *data, int maxBytes) {
    auto *pipe = static_cast<fastdiffusion::FastDiffusionPipeline*>(handle);
    pipe->GetMotionFrames(data, maxBytes);
}

} // extern "C"
