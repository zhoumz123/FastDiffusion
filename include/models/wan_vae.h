#pragma once
#include "base_diffusion.h"
#include <vector>
#include <functional>

namespace fastdiffusion {

struct VAEConfig {
    int zDim = 16;           // Latent channels
    int inChannels = 3;       // Input RGB channels
    int outChannels = 3;      // Output RGB channels
    int channels = 128;       // Base channels
    std::vector<int> channelMult = {1, 2, 4, 4}; // Channel multiplier per stage
    int numResBlocks = 2;     // ResNet blocks per stage
    int temporalCompression = 4;  // Temporal compression (T -> T/4)
    int spatialCompression = 8;   // Spatial compression (HxW -> H/8 x W/8)
};

class WanVAE : public BaseDiffusionModel {
    VAEConfig config_;
    std::vector<Tensor> decodeCache_;
    std::vector<Tensor> encodeCache_;

public:
    WanVAE() { modelType = "wan_vae"; }

    void LoadFromHF(const std::string &modelDir) override;
    void Encode(Tensor &video, Tensor &output);
    void Decode(Tensor &latent, Tensor &output);
    void ResetStreamCache();

private:
    // Residual block with 2 convolutions
    void ResBlock3D(Tensor &x, const std::string &prefix, int outCh);

    // Attention block (spatial attention on each frame)
    void AttnBlock(Tensor &x, const std::string &prefix, int numHeads);

    // Downsample block
    void Downsample(Tensor &x, const std::string &prefix, int outCh);

    // Upsample block
    void Upsample(Tensor &x, const std::string &prefix, int outCh);

    // Helper: GroupNorm for 3D tensors
    void GroupNorm3D(Tensor &x, Tensor &weight, Tensor &bias, int numGroups, Tensor &output);

    // Helper: 3D attention (spatial only, applied per frame)
    void SpatialAttention(Tensor &x, Tensor &weight, Tensor &bias,
                          int numHeads, Tensor &output);
};

} // namespace fastdiffusion
