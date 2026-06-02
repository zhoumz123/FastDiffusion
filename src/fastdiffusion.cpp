#include "fastdiffusion.h"
#include "executor.h"

namespace fastdiffusion {

static FloatDict emptyFloat;
static IntDict emptyInt;

void Linear(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output) {
    TensorDict td = {{"input", &input}, {"weight", &weight},
                     {"bias", (Tensor*)&bias}, {"output", &output}};
    GetExecutor()->Run("Linear", td, emptyFloat, emptyInt);
}

void Attention(Tensor &q, Tensor &k, Tensor &v, Tensor &output,
               int numQoHeads, int numKvHeads, float scale) {
    TensorDict td = {{"q", &q}, {"k", &k}, {"v", &v}, {"output", &output}};
    FloatDict fp = {{"scale", scale}};
    IntDict ip = {{"numQoHeads", numQoHeads}, {"numKvHeads", numKvHeads}};
    GetExecutor()->Run("Attention", td, fp, ip);
}

void Conv3d(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output,
            int strideT, int strideH, int strideW, int padT, int padH, int padW) {
    TensorDict td = {{"input", &input}, {"weight", &weight},
                     {"bias", (Tensor*)&bias}, {"output", &output}};
    IntDict ip = {{"strideT", strideT}, {"strideH", strideH}, {"strideW", strideW},
                  {"padT", padT}, {"padH", padH}, {"padW", padW}};
    GetExecutor()->Run("Conv3d", td, emptyFloat, ip);
}

void Conv2d(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output,
            int strideH, int strideW, int padH, int padW) {
    TensorDict td = {{"input", &input}, {"weight", &weight},
                     {"bias", (Tensor*)&bias}, {"output", &output}};
    IntDict ip = {{"strideH", strideH}, {"strideW", strideW},
                  {"padH", padH}, {"padW", padW}};
    GetExecutor()->Run("Conv2d", td, emptyFloat, ip);
}

void RMSNorm(Tensor &input, Tensor &weight, Tensor &output, float epsilon) {
    TensorDict td = {{"input", &input}, {"weight", &weight}, {"output", &output}};
    FloatDict fp = {{"epsilon", epsilon}};
    GetExecutor()->Run("RMSNorm", td, fp, emptyInt);
}

void LayerNorm(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output, float epsilon) {
    TensorDict td = {{"input", &input}, {"weight", &weight},
                     {"bias", (Tensor*)&bias}, {"output", &output}};
    FloatDict fp = {{"epsilon", epsilon}};
    GetExecutor()->Run("LayerNorm", td, fp, emptyInt);
}

void GELU(Tensor &input, Tensor &output) {
    TensorDict td = {{"input", &input}, {"output", &output}};
    GetExecutor()->Run("GELU", td, emptyFloat, emptyInt);
}

void SiLU(Tensor &input, Tensor &output) {
    TensorDict td = {{"input", &input}, {"output", &output}};
    GetExecutor()->Run("SiLU", td, emptyFloat, emptyInt);
}

void ReLU(Tensor &input, Tensor &output) {
    TensorDict td = {{"input", &input}, {"output", &output}};
    GetExecutor()->Run("ReLU", td, emptyFloat, emptyInt);
}

void Sigmoid(Tensor &input, Tensor &output) {
    TensorDict td = {{"input", &input}, {"output", &output}};
    GetExecutor()->Run("Sigmoid", td, emptyFloat, emptyInt);
}

void Cat(Tensor &a, Tensor &b, Tensor &output, int axis) {
    TensorDict td = {{"a", &a}, {"b", &b}, {"output", &output}};
    IntDict ip = {{"axis", axis}};
    GetExecutor()->Run("Cat", td, emptyFloat, ip);
}

void Mul(Tensor &a, Tensor &b, Tensor &output) {
    TensorDict td = {{"a", &a}, {"b", &b}, {"output", &output}};
    GetExecutor()->Run("Mul", td, emptyFloat, emptyInt);
}

void Add(Tensor &a, Tensor &b, Tensor &output) {
    TensorDict td = {{"a", &a}, {"b", &b}, {"output", &output}};
    GetExecutor()->Run("Add", td, emptyFloat, emptyInt);
}

void ReshapeOp(Tensor &input, Tensor &output, const std::vector<int> &newDims) {
    output.dtype = input.dtype;
    output.dims = newDims;
    if (&output != &input) {
        output.device = input.device;
        output.deviceId = input.deviceId;
        output.cpuData = input.cpuData;
        output.cudaData = input.cudaData;
        output.isQuantized = input.isQuantized;
        output.blockK = input.blockK;
        output.scales = input.scales;
        output.mins = input.mins;
        input.cpuData = nullptr;
        input.cudaData = nullptr;
    }
}

void PermuteOp(Tensor &input, Tensor &output, const std::vector<int> &perm) {
    TensorDict td = {{"input", &input}, {"output", &output}};
    IntDict ip;
    for (size_t i = 0; i < perm.size(); i++) {
        ip["perm_" + std::to_string(i)] = perm[i];
    }
    ip["perm_size"] = (int)perm.size();
    GetExecutor()->Run("Permute", td, emptyFloat, ip);
}

void Embedding(Tensor &input, Tensor &weight, Tensor &output) {
    TensorDict td = {{"input", &input}, {"weight", &weight}, {"output", &output}};
    GetExecutor()->Run("Embedding", td, emptyFloat, emptyInt);
}

void RoPE3D(Tensor &q, Tensor &k, int dimT, int dimH, int dimW,
            int seqLenT, int seqLenH, int seqLenW, float theta) {
    TensorDict td = {{"q", &q}, {"k", &k}};
    FloatDict fp = {{"theta", theta}};
    IntDict ip = {{"dimT", dimT}, {"dimH", dimH}, {"dimW", dimW},
                  {"seqLenT", seqLenT}, {"seqLenH", seqLenH}, {"seqLenW", seqLenW}};
    GetExecutor()->Run("RoPE3D", td, fp, ip);
}

void RoPE1D(Tensor &q, Tensor &k, int pos, int dim, float theta) {
    TensorDict td = {{"q", &q}, {"k", &k}};
    FloatDict fp = {{"theta", theta}};
    IntDict ip = {{"pos", pos}, {"dim", dim}};
    GetExecutor()->Run("RoPE1D", td, fp, ip);
}

void LinearGelu(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output) {
    TensorDict td = {{"input", &input}, {"weight", &weight},
                     {"bias", (Tensor*)&bias}, {"output", &output}};
    GetExecutor()->Run("LinearGelu", td, emptyFloat, emptyInt);
}

void AdaLNFused(Tensor &input, Tensor &shift, Tensor &scale, Tensor &weight, Tensor &output, float epsilon) {
    TensorDict td = {{"input", &input}, {"shift", &shift}, {"scale", &scale},
                     {"weight", &weight}, {"output", &output}};
    FloatDict fp = {{"epsilon", epsilon}};
    GetExecutor()->Run("AdaLNFused", td, fp, emptyInt);
}

void GateUpSilu(Tensor &gate, Tensor &up, Tensor &output) {
    TensorDict td = {{"gate", &gate}, {"up", &up}, {"output", &output}};
    GetExecutor()->Run("GateUpSilu", td, emptyFloat, emptyInt);
}

void QKVRoPE3D(Tensor &input, Tensor &wq, Tensor &wk, Tensor &wv,
               Tensor &rqNorm, Tensor &rkNorm,
               int numHeads, int headDim,
               int dimT, int dimH, int dimW,
               int seqLenT, int seqLenH, int seqLenW, float theta,
               Tensor &qOut, Tensor &kOut, Tensor &vOut) {
    TensorDict td = {{"input", &input}, {"wq", &wq}, {"wk", &wk}, {"wv", &wv},
                     {"rqNorm", &rqNorm}, {"rkNorm", &rkNorm},
                     {"qOut", &qOut}, {"kOut", &kOut}, {"vOut", &vOut}};
    FloatDict fp = {{"theta", theta}};
    IntDict ip = {{"numHeads", numHeads}, {"headDim", headDim},
                  {"dimT", dimT}, {"dimH", dimH}, {"dimW", dimW},
                  {"seqLenT", seqLenT}, {"seqLenH", seqLenH}, {"seqLenW", seqLenW}};
    GetExecutor()->Run("QKVRoPE3D", td, fp, ip);
}

void Conv3dSiLU(Tensor &input, Tensor &weight, const Tensor &bias, Tensor &output,
                int strideT, int strideH, int strideW, int padT, int padH, int padW) {
    TensorDict td = {{"input", &input}, {"weight", &weight},
                     {"bias", (Tensor*)&bias}, {"output", &output}};
    IntDict ip = {{"strideT", strideT}, {"strideH", strideH}, {"strideW", strideW},
                  {"padT", padT}, {"padH", padH}, {"padW", padW}};
    GetExecutor()->Run("Conv3dSiLU", td, emptyFloat, ip);
}

void SampleEuler(Tensor &latent, Tensor &noisePred, float tCur, float tNext,
                 uint64_t seed, Tensor &output) {
    TensorDict td = {{"latent", &latent}, {"noisePred", &noisePred}, {"output", &output}};
    FloatDict fp = {{"tCur", tCur}, {"tNext", tNext}};
    IntDict ip = {{"seed_high", (int)(seed >> 32)}, {"seed_low", (int)(seed & 0xFFFFFFFF)}};
    GetExecutor()->Run("SampleEuler", td, fp, ip);
}

} // namespace fastdiffusion
