#include "models/wan_model.h"
#include "executor.h"
#include "safetensors.h"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace fastdiffusion {

void WanModel::InitFromConfig(const WanConfig &config) {
    config_ = config;
}

void WanModel::LoadFromHF(const std::string &modelDir) {
    fprintf(stderr, "WanModel::LoadFromHF from %s\n", modelDir.c_str());

    // Try to load model.safetensors
    std::string modelFile = modelDir + "/model.safetensors";
    SafeTensors st;
    if (!st.Load(modelFile)) {
        fprintf(stderr, "Failed to load safetensors from %s\n", modelFile.c_str());
        return;
    }

    // Load all tensors to weight map
    auto tensorNames = st.GetTensorNames();
    int devId = 0;
    for (const auto &name : tensorNames) {
        std::string fastdiffName = name;
        // Convert naming conventions if needed
        // HF format: model.* -> FastDiff format: remove "model." prefix
        if (fastdiffName.find("model.") == 0) {
            fastdiffName = fastdiffName.substr(6);
        }

        // Load tensor to CUDA
        Tensor tensor = st.LoadTensor(name, DEVICE_CUDA, devId);
        weight[fastdiffName] = std::move(tensor);
    }

    fprintf(stderr, "Loaded %zu tensors from safetensors\n", weight.weight.size());

    // Initialize config with defaults (could read from config.json in the future)
    WanConfig defaultConfig;
    InitFromConfig(defaultConfig);
}

void WanModel::ComputeTimeEmbedding(int timestep, Tensor &emb, Tensor &proj) {
    int freqDim = config_.freqDim;
    int dim = config_.dim;

    // Build sinusoidal embedding: for freqDim=256, compute sin/cos
    int half = freqDim / 2;
    std::vector<float> freqData(half);
    for (int i = 0; i < half; i++) {
        freqData[i] = std::exp(-std::log(10000.0f) * (float)i / (float)half);
    }

    std::vector<float> embData(freqDim);
    float t = (float)timestep;
    for (int i = 0; i < half; i++) {
        float val = t * freqData[i];
        embData[i] = std::sin(val);
        embData[i + half] = std::cos(val);
    }

    Tensor sinusoidal = Tensor::FromCPU({1, freqDim}, embData.data());

    // time_embed MLP: Linear(freqDim, dim) -> SiLU -> Linear(dim, dim) -> emb
    Tensor hidden;
    Linear(sinusoidal, weight["time_embed.0.weight"], weight["time_embed.0.bias"], hidden);
    Tensor hiddenSilu;
    SiLU(hidden, hiddenSilu);
    Linear(hiddenSilu, weight["time_embed.2.weight"], weight["time_embed.2.bias"], emb);

    // time_projection: SiLU -> Linear(dim, 6*dim) -> reshape to [1, 6, dim]
    Tensor embSilu;
    SiLU(emb, embSilu);
    Tensor projFlat;
    Linear(embSilu, weight["time_projection.1.weight"], weight["time_projection.1.bias"], projFlat);
    ReshapeOp(projFlat, proj, {1, 6, dim});
}

void WanModel::ForwardBlock(int layerIdx, Tensor &x, Tensor &contextImg,
                             Tensor &contextText, Tensor & /*contextLens*/,
                             Tensor &audioEmb, Tensor &timeProj) {
    int numHeads = config_.numHeads;
    int headDim = config_.headDim;
    float scale = 1.0f / std::sqrt((float)headDim);
    float epsilon = 1e-6f;
    int dim = config_.dim;

    std::string prefix = "blocks." + std::to_string(layerIdx);

    // Extract adaLN modulation parameters from timeProj [1, 6, dim]
    // Row mapping: 0=shift1, 1=scale1, 2=gate1, 3=shift2, 4=scale2, 5=gate2
    Tensor tpView;
    ReshapeOp(timeProj, tpView, {6, dim});

    auto makeSlice = [&](Tensor &src, int row) -> Tensor {
        Tensor s({1, dim}, src.dtype);
        s.Allocate(src.device, src.deviceId);
        if (src.device == DEVICE_CPU && src.cpuData) {
            size_t rowBytes = (size_t)dim * DataTypeSize(src.dtype);
            memcpy(s.cpuData, src.cpuData + (size_t)row * rowBytes, rowBytes);
        }
        return s;
    };

    Tensor shift1T = makeSlice(tpView, 0);
    Tensor scale1T = makeSlice(tpView, 1);
    Tensor gate1T  = makeSlice(tpView, 2);
    Tensor shift2T = makeSlice(tpView, 3);
    Tensor scale2T = makeSlice(tpView, 4);
    Tensor gate2T  = makeSlice(tpView, 5);

    // ==== Stage 1: Self-Attention with AdaLN ====
    Tensor xNorm;
    AdaLNFused(x, shift1T, scale1T, weight[prefix + ".norm1.weight"], xNorm, epsilon);

    Tensor q, k, v;
    QKVRoPE3D(xNorm,
              weight[prefix + ".self_attn.q.weight"],
              weight[prefix + ".self_attn.k.weight"],
              weight[prefix + ".self_attn.v.weight"],
              weight[prefix + ".self_attn.norm_q.weight"],
              weight[prefix + ".self_attn.norm_k.weight"],
              numHeads, headDim,
              dimT_, dimH_, dimW_,
              seqLenT_, seqLenH_, seqLenW_,
              config_.ropeTheta,
              q, k, v);

    Tensor attnOut;
    Attention(q, k, v, attnOut, numHeads, numHeads, scale);

    Tensor attnProj;
    Linear(attnOut, weight[prefix + ".self_attn.o.weight"],
           weight[prefix + ".self_attn.o.bias"], attnProj);

    // Gate residual: x = x + gate1 * attnProj
    Tensor gated;
    Mul(gate1T, attnProj, gated);
    Add(x, gated, x);

    // ==== Stage 2: Text Cross-Attention (dual-stream: image + text) ====
    AdaLNFused(x, shift2T, scale2T, weight[prefix + ".norm2.weight"], xNorm, epsilon);

    Tensor qText;
    Linear(xNorm, weight[prefix + ".cross_attn.q.weight"],
           weight[prefix + ".cross_attn.q.bias"], qText);

    // Image context cross-attention
    Tensor kImg, vImg;
    Linear(contextImg, weight[prefix + ".cross_attn.k_img.weight"],
           weight[prefix + ".cross_attn.k_img.bias"], kImg);
    Linear(contextImg, weight[prefix + ".cross_attn.v_img.weight"],
           weight[prefix + ".cross_attn.v_img.bias"], vImg);

    Tensor imgOut;
    Attention(qText, kImg, vImg, imgOut, numHeads, numHeads, scale);

    // Text context cross-attention
    Tensor kText, vText;
    Linear(contextText, weight[prefix + ".cross_attn.k_text.weight"],
           weight[prefix + ".cross_attn.k_text.bias"], kText);
    Linear(contextText, weight[prefix + ".cross_attn.v_text.weight"],
           weight[prefix + ".cross_attn.v_text.bias"], vText);

    Tensor textOut;
    Attention(qText, kText, vText, textOut, numHeads, numHeads, scale);

    // Merge image + text cross-attention outputs
    Tensor crossOut;
    Add(imgOut, textOut, crossOut);

    Tensor crossProj;
    Linear(crossOut, weight[prefix + ".cross_attn.o.weight"],
           weight[prefix + ".cross_attn.o.bias"], crossProj);

    Add(x, crossProj, x);

    // ==== Stage 3: Audio Cross-Attention ====
    // Reshape x from [B, N_t*S, C] to [B*N_t, S, C] for per-frame audio attention
    int Nt = seqLenT_;
    int S = seqLenH_ * seqLenW_;
    int B = 1;
    Tensor xFrames;
    ReshapeOp(x, xFrames, {B * Nt, S, dim});

    Tensor qAudio;
    Linear(xFrames, weight[prefix + ".audio_attn.q.weight"],
           weight[prefix + ".audio_attn.q.bias"], qAudio);

    Tensor kAudio, vAudio;
    Linear(audioEmb, weight[prefix + ".audio_attn.k.weight"],
           weight[prefix + ".audio_attn.k.bias"], kAudio);
    Linear(audioEmb, weight[prefix + ".audio_attn.v.weight"],
           weight[prefix + ".audio_attn.v.bias"], vAudio);

    Tensor audioOut;
    Attention(qAudio, kAudio, vAudio, audioOut, numHeads, numHeads, scale);

    Tensor audioProj;
    Linear(audioOut, weight[prefix + ".audio_attn.o.weight"],
           weight[prefix + ".audio_attn.o.bias"], audioProj);

    // Reshape back to [B, N_t*S, C]
    ReshapeOp(audioProj, x, {B, Nt * S, dim});

    // ==== Stage 4: FFN ====
    RMSNorm(x, weight[prefix + ".norm3.weight"], xNorm, epsilon);

    Tensor gateAct;
    LinearGelu(xNorm, weight[prefix + ".ffn.w1.weight"],
               weight[prefix + ".ffn.w1.bias"], gateAct);

    Tensor ffnOut;
    Linear(gateAct, weight[prefix + ".ffn.w2.weight"],
           weight[prefix + ".ffn.w2.bias"], ffnOut);

    // Gate the FFN output with gate2 (from time modulation)
    Mul(gate2T, ffnOut, gated);
    Add(x, gated, x);
}

void WanModel::Forward(Tensor &latent, int timestep,
                        Tensor &context, Tensor &audioEmb,
                        Tensor &refLatent, Tensor &mask,
                        Tensor &output) {
    int dim = config_.dim;
    int numLayers = config_.numLayers;
    int outDim = config_.outDim;
    int patchT = config_.patchT;
    int patchH = config_.patchH;
    int patchW = config_.patchW;

    // ==== 1. Concatenate refLatent + mask with latent along channel axis ====
    Tensor refMask;
    Cat(refLatent, mask, refMask, 1);
    Tensor catLatent;
    Cat(refMask, latent, catLatent, 1);

    // ==== 2. Patch embedding: Conv3d kernel=(1,2,2), stride=(1,2,2) ====
    Tensor patchEmb;
    Conv3d(catLatent, weight["patch_embed.weight"], weight["patch_embed.bias"],
           patchEmb, 1, 2, 2, 0, 0, 0);

    // ==== 3. Reshape to [1, seqLen, dim] ====
    int Tp = patchEmb.dims[2];
    int Hp = patchEmb.dims[3];
    int Wp = patchEmb.dims[4];
    int seqLen = Tp * Hp * Wp;

    // Store spatial dims for RoPE3D in ForwardBlock
    dimT_ = Tp; dimH_ = Hp; dimW_ = Wp;
    seqLenT_ = Tp; seqLenH_ = Hp; seqLenW_ = Wp;

    Tensor x;
    ReshapeOp(patchEmb, x, {1, seqLen, dim});

    // ==== 4. Compute time embedding ====
    Tensor timeEmb, timeProj;
    ComputeTimeEmbedding(timestep, timeEmb, timeProj);

    // ==== 5. Text projection: project context to model dim, then split ====
    Tensor contextEmb;
    Linear(context, weight["text_proj.weight"], weight["text_proj.bias"], contextEmb);

    // Split into CLIP image context (first 257 tokens) and text context (remaining)
    int contextLen = contextEmb.dims[1];
    int clipLen = 257;
    int textLen = contextLen - clipLen;
    int contextDim = contextEmb.dims[2];

    Tensor contextImg({1, clipLen, contextDim}, contextEmb.dtype);
    contextImg.Allocate(contextEmb.device, contextEmb.deviceId);
    if (contextEmb.device == DEVICE_CPU && contextEmb.cpuData) {
        size_t elemBytes = DataTypeSize(contextEmb.dtype);
        memcpy(contextImg.cpuData, contextEmb.cpuData,
               (size_t)clipLen * contextDim * elemBytes);
    }

    Tensor contextText({1, textLen, contextDim}, contextEmb.dtype);
    contextText.Allocate(contextEmb.device, contextEmb.deviceId);
    if (contextEmb.device == DEVICE_CPU && contextEmb.cpuData) {
        size_t elemBytes = DataTypeSize(contextEmb.dtype);
        size_t offset = (size_t)clipLen * contextDim * elemBytes;
        memcpy(contextText.cpuData, contextEmb.cpuData + offset,
               (size_t)textLen * contextDim * elemBytes);
    }

    Tensor contextLens;

    // ==== 6. Transformer blocks ====
    for (int i = 0; i < numLayers; i++) {
        ForwardBlock(i, x, contextImg, contextText, contextLens, audioEmb, timeProj);
    }

    // ==== 7. Head: LayerNorm -> Linear -> unpatchify ====
    Tensor xNorm;
    LayerNorm(x, weight["head.norm.weight"], weight["head.norm.bias"], xNorm, 1e-6f);

    int headOutDim = outDim * patchT * patchH * patchW;
    Tensor headOut;
    Linear(xNorm, weight["head.weight"], weight["head.bias"], headOut);

    // headOut: [1, seqLen, outDim * patchT * patchH * patchW]
    // -> [1, seqLen, outDim, patchT, patchH, patchW]
    // -> permute to [1, outDim, seqLen, patchT, patchH, patchW]
    // -> reshape to [1, outDim, Tp*patchT, Hp*patchH, Wp*patchW]
    Tensor reshaped;
    ReshapeOp(headOut, reshaped, {1, seqLen, outDim, patchT, patchH, patchW});

    Tensor permOut;
    PermuteOp(reshaped, permOut, {0, 2, 1, 3, 4, 5});

    int outT = Tp * patchT;
    int outH = Hp * patchH;
    int outW = Wp * patchW;
    ReshapeOp(permOut, output, {1, outDim, outT, outH, outW});
}

} // namespace fastdiffusion
