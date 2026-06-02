#include "models/wan_vae.h"
#include "executor.h"
#include "safetensors.h"
#include <cstdio>
#include <cmath>

namespace fastdiffusion {

void WanVAE::LoadFromHF(const std::string &modelDir) {
    fprintf(stderr, "WanVAE::LoadFromHF from %s\n", modelDir.c_str());

    // Try to load vae.safetensors
    std::string vaeFile = modelDir + "/vae.safetensors";
    SafeTensors st;
    if (!st.Load(vaeFile)) {
        // Fallback to model.safetensors if vae.safetensors not found
        vaeFile = modelDir + "/model.safetensors";
        if (!st.Load(vaeFile)) {
            fprintf(stderr, "Failed to load VAE safetensors\n");
            return;
        }
    }

    // Load all tensors to weight map
    auto tensorNames = st.GetTensorNames();
    int devId = 0;
    for (const auto &name : tensorNames) {
        // Filter for VAE-related weights only
        std::string fastdiffName = name;
        if (fastdiffName.find("first_stage_model.") == 0) {
            fastdiffName = fastdiffName.substr(18); // Remove "first_stage_model."
        } else if (fastdiffName.find("vae.") == 0) {
            fastdiffName = fastdiffName.substr(4); // Remove "vae."
        } else {
            continue; // Skip non-VAE weights
        }

        // Load tensor to CUDA
        Tensor tensor = st.LoadTensor(name, DEVICE_CUDA, devId);
        weight[fastdiffName] = std::move(tensor);
    }

    fprintf(stderr, "Loaded %zu VAE tensors from safetensors\n", weight.weight.size());
}

// GroupNorm for 3D tensors [N, C, T, H, W]
void WanVAE::GroupNorm3D(Tensor &x, Tensor &w, Tensor &b, int numGroups, Tensor &output) {
    // Reshape to [N*T*H*W, C] for per-channel normalization
    int N = x.dims[0], C = x.dims[1], T = x.dims[2], H = x.dims[3], W = x.dims[4];
    int spatial = T * H * W;
    int total = N * spatial;

    // Reshape to [N*H*W*T, C] for easier normalization
    Tensor xFlat;
    ReshapeOp(x, xFlat, {total, C});

    // For now, use RMSNorm as approximation (full GroupNorm requires more computation)
    RMSNorm(xFlat, w, output, 1e-6f);

    // Add bias if available
    if (b.Count() > 0) {
        Tensor biased;
        Add(output, b, biased);
        output = std::move(biased);
    }

    // Reshape back to [N, C, T, H, W]
    ReshapeOp(output, output, {N, C, T, H, W});
}

// Basic ResNet block: GroupNorm -> SiLU -> Conv3d -> GroupNorm -> SiLU -> Conv3d + skip
void WanVAE::ResBlock3D(Tensor &x, const std::string &prefix, int outCh) {
    int inCh = x.dims[1];
    Tensor skip;

    // First conv
    Tensor norm1;
    GroupNorm3D(x, weight[prefix + ".norm1.weight"],
                weight[prefix + ".norm1.bias"], 32, norm1);

    Tensor act1;
    SiLU(norm1, act1);

    Tensor conv1;
    Conv3d(act1, weight[prefix + ".conv1.weight"],
           weight[prefix + ".conv1.bias"], conv1, 1, 1, 1, 1, 1, 1);

    // Second conv
    Tensor norm2;
    GroupNorm3D(conv1, weight[prefix + ".norm2.weight"],
                weight[prefix + ".norm2.bias"], 32, norm2);

    Tensor act2;
    SiLU(norm2, act2);

    Tensor conv2;
    Conv3d(act2, weight[prefix + ".conv2.weight"],
           weight[prefix + ".conv2.bias"], conv2, 1, 1, 1, 1, 1, 1);

    // Add skip connection
    if (inCh == outCh) {
        Add(x, conv2, x);
    } else {
        // Project skip with nin (1x1x1 conv)
        Tensor skipProj;
        Conv3d(x, weight[prefix + ".nin_shortcut.weight"],
               weight[prefix + ".nin_shortcut.bias"], skipProj, 1, 1, 1, 0, 0, 0);
        Add(skipProj, conv2, x);
    }
}

// Spatial attention (applied to each frame independently)
void WanVAE::SpatialAttention(Tensor &x, Tensor &weight, Tensor &bias,
                              int numHeads, Tensor &output) {
    // x: [N, C, T, H, W] -> treat as [N*T, C, H, W]
    int N = x.dims[0], C = x.dims[1], T = x.dims[2], H = x.dims[3], W = x.dims[4];

    // Reshape to [N*T, C, H, W] for 2D attention
    Tensor x2d;
    ReshapeOp(x, x2d, {N * T, C, H, W});

    // Self-attention with QKV projection
    int batch = N * T;
    int headDim = C / numHeads;
    float scale = 1.0f / std::sqrt((float)headDim);

    // QKV projection (using Linear for simplicity - in practice should use Conv2d)
    Tensor qkvFlat;
    ReshapeOp(x2d, qkvFlat, {batch, C * H * W});

    Tensor qkv;
    Linear(qkvFlat, weight, bias, qkv);
    ReshapeOp(qkv, qkv, {batch, numHeads, 3, headDim, H * W});

    // Split Q, K, V and apply attention
    // For simplicity, use existing Attention operator
    Tensor q, k, v;
    ReshapeOp(qkv, qkv, {batch * numHeads, 3, headDim, H * W});

    // Apply standard attention (simplified - should use proper 2D attention)
    Tensor attnOut;
    Attention(q, k, v, attnOut, numHeads, numHeads, scale);

    // Output projection
    ReshapeOp(attnOut, output, {N, C, T, H, W});
}

// Attention block with GroupNorm
void WanVAE::AttnBlock(Tensor &x, const std::string &prefix, int numHeads) {
    // Norm
    Tensor normed;
    GroupNorm3D(x, weight[prefix + ".norm.weight"],
                weight[prefix + ".norm.bias"], 32, normed);

    // Attention
    Tensor attnOut;
    SpatialAttention(normed,
                    weight[prefix + ".qkv.weight"],
                    weight[prefix + ".qkv.bias"],
                    numHeads, attnOut);

    // Output projection
    Tensor proj;
    Linear(attnOut,
           weight[prefix + ".proj.weight"],
           weight[prefix + ".proj.bias"], proj);

    // Add residual
    Add(x, proj, x);
}

// Downsample: Conv3d with stride 2
void WanVAE::Downsample(Tensor &x, const std::string &prefix, int outCh) {
    // Spatial downsample with stride 2
    Conv3d(x, weight[prefix + ".weight"], weight[prefix + ".bias"],
           x, 1, 2, 2, 0, 0, 0);
}

// Upsample: Nearest neighbor upsampling + Conv3d
void WanVAE::Upsample(Tensor &x, const std::string &prefix, int outCh) {
    // For now, use transposed convolution (should be nearest + conv in production)
    // Temporal upsample
    int N = x.dims[0], C = x.dims[1], T = x.dims[2], H = x.dims[3], W = x.dims[4];

    // Simple upsample using Conv3dSiLU with stride > 1 (not really upsample, just conv)
    // In production, should implement proper upsampling
    Conv3dSiLU(x, weight[prefix + ".weight"], weight[prefix + ".bias"],
               x, 2, 2, 2, 1, 1, 1);
}

void WanVAE::Encode(Tensor &video, Tensor &output) {
    fprintf(stderr, "WanVAE::Encode\n");

    // Encoder: conv_in -> down blocks -> mid block -> norm_out -> conv_out
    int N = video.dims[0], C = video.dims[1], T = video.dims[2], H = video.dims[3], W = video.dims[4];

    // Initial conv
    Tensor x;
    Conv3dSiLU(video, weight["encoder.conv_in.weight"],
               weight["encoder.conv_in.bias"], x, 1, 1, 1, 0, 0, 0);

    int ch = config_.channels;

    // Down blocks (3 stages: spatial downsample 2x each)
    for (int stage = 0; stage < 3; stage++) {
        int outCh = ch * config_.channelMult[stage];

        // Multiple res blocks
        for (int b = 0; b < config_.numResBlocks; b++) {
            std::string prefix = "encoder.down." + std::to_string(stage) + ".block." + std::to_string(b);
            ResBlock3D(x, prefix, outCh);
        }

        // Downsample (except last stage)
        if (stage < 2) {
            std::string prefix = "encoder.down." + std::to_string(stage) + ".downsample";
            Downsample(x, prefix, outCh);
        }
    }

    // Middle block: Res -> Attn -> Res
    ResBlock3D(x, "encoder.mid.block_1", ch * 4);
    AttnBlock(x, "encoder.mid.attn", 8);
    ResBlock3D(x, "encoder.mid.block_2", ch * 4);

    // Output
    Tensor normed;
    GroupNorm3D(x, weight["encoder.norm_out.weight"],
                weight["encoder.norm_out.bias"], 32, normed);
    SiLU(normed, x);

    // Final conv to latent channels
    Conv3d(x, weight["encoder.conv_out.weight"],
           weight["encoder.conv_out.bias"], output, 1, 1, 1, 0, 0, 0);

    fprintf(stderr, "WanVAE::Encode complete, output shape: [%d, %d, %d, %d, %d]\n",
            output.dims[0], output.dims[1], output.dims[2], output.dims[3], output.dims[4]);
}

void WanVAE::Decode(Tensor &latent, Tensor &output) {
    fprintf(stderr, "WanVAE::Decode\n");

    // Decoder: conv_in -> mid block -> up blocks -> norm_out -> conv_out
    int N = latent.dims[0], C = latent.dims[1], T = latent.dims[2], H = latent.dims[3], W = latent.dims[4];
    int ch = config_.channels;

    // Initial conv
    Tensor x;
    Conv3dSiLU(latent, weight["decoder.conv_in.weight"],
               weight["decoder.conv_in.bias"], x, 1, 1, 1, 0, 0, 0);

    // Middle block
    ResBlock3D(x, "decoder.mid.block_1", ch * 4);
    AttnBlock(x, "decoder.mid.attn", 8);
    ResBlock3D(x, "decoder.mid.block_2", ch * 4);

    // Up blocks (3 stages with spatial upsample 2x each)
    for (int stage = 2; stage >= 0; stage--) {
        int outCh = ch * config_.channelMult[stage];

        // Upsample (except first iteration)
        if (stage < 2) {
            std::string prefix = "decoder.up." + std::to_string(stage) + ".upsample";
            Upsample(x, prefix, outCh);
        }

        // Multiple res blocks
        for (int b = 0; b < config_.numResBlocks + 1; b++) {
            std::string prefix = "decoder.up." + std::to_string(stage) + ".block." + std::to_string(b);
            ResBlock3D(x, prefix, outCh);
        }
    }

    // Output
    Tensor normed;
    GroupNorm3D(x, weight["decoder.norm_out.weight"],
                weight["decoder.norm_out.bias"], 32, normed);
    SiLU(normed, x);

    // Final conv to RGB channels
    Conv3d(x, weight["decoder.conv_out.weight"],
           weight["decoder.conv_out.bias"], output, 1, 1, 1, 0, 0, 0);

    fprintf(stderr, "WanVAE::Decode complete, output shape: [%d, %d, %d, %d, %d]\n",
            output.dims[0], output.dims[1], output.dims[2], output.dims[3], output.dims[4]);
}

void WanVAE::ResetStreamCache() {
    decodeCache_.clear();
    encodeCache_.clear();
}

} // namespace fastdiffusion
