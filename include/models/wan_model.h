#pragma once
#include "base_diffusion.h"
#include <vector>

namespace fastdiffusion {

struct WanConfig {
    int dim = 5120;
    int ffnDim = 13824;
    int numHeads = 40;
    int headDim = 128;
    int numLayers = 40;
    int inDim = 16;
    int outDim = 16;
    int freqDim = 256;
    int textDim = 4096;
    int textLen = 512;
    int patchT = 1, patchH = 2, patchW = 2;
    int audioWindow = 5;
    float ropeTheta = 10000.0f;
};

class WanModel : public BaseDiffusionModel {
    WanConfig config_;
    int dimT_ = 1, dimH_ = 1, dimW_ = 1;
    int seqLenT_ = 1, seqLenH_ = 1, seqLenW_ = 1;

public:
    WanModel() { modelType = "wan_multitalk_14B"; }

    void LoadFromHF(const std::string &modelDir) override;
    void InitFromConfig(const WanConfig &config);

    void Forward(Tensor &latent, int timestep,
                 Tensor &context, Tensor &audioEmb,
                 Tensor &refLatent, Tensor &mask,
                 Tensor &output);

private:
    void ForwardBlock(int layerIdx, Tensor &x, Tensor &contextImg,
                      Tensor &contextText, Tensor &contextLens,
                      Tensor &audioEmb, Tensor &timeProj);
    void ComputeTimeEmbedding(int timestep, Tensor &emb, Tensor &proj);
};

} // namespace fastdiffusion
