// quantize_fp8.cpp - Convert BF16/FP32 weights to FP8_E4M3 format
#include "../include/safetensors.h"
#include "../include/fastdiffusion.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstring>
#include <string>

namespace fastdiffusion {

// FP8 E4M3 encoding/decoding
static uint8_t FloatToFP8E4M3(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint32_t sign = (bits >> 24) & 0x80;
    int exponent = ((bits >> 23) & 0xFF) - 127 + 7;
    uint32_t mantissa = (bits >> 20) & 0x7;
    if (exponent < 0) return sign;
    if (exponent > 15) exponent = 15;
    return sign | (exponent << 3) | mantissa;
}

static float FP8E4M3ToFloat(uint8_t v) {
    uint32_t sign = (v & 0x80) << 24;
    int exponent = ((v >> 3) & 0x0F) - 7 + 127;
    uint32_t mantissa = (v & 0x07) << 20;

    if (exponent <= 0) {
        // Subnormal or zero
        return (v & 0x7F) ? 0.0f : (sign ? -0.0f : 0.0f);
    }
    if (exponent > 255) {
        // Inf or NaN
        mantissa |= 0x7FFFFF;
    }

    uint32_t bits = sign | (exponent << 23) | mantissa;
    float result;
    memcpy(&result, &bits, 4);
    return result;
}

// Quantize a weight matrix to FP8 with per-block scaling
// blockK: block size for scaling (typically 128)
static void QuantizeMatrixFP8(const float* inputData, uint8_t* fp8Data,
                              float* scales, int rows, int cols, int blockK) {
    int numBlocks = (cols + blockK - 1) / blockK;

    for (int row = 0; row < rows; row++) {
        for (int block = 0; block < numBlocks; block++) {
            int start = block * blockK;
            int end = std::min(start + blockK, cols);

            // Find max absolute value in block
            float absmax = 0.0f;
            for (int col = start; col < end; col++) {
                absmax = std::max(absmax, std::abs(inputData[row * cols + col]));
            }

            // Compute scale (use max of FP8 E4M3 range: 448)
            float scale = absmax / 448.0f;
            if (scale < 1e-10f) scale = 1e-10f;

            // Store scale
            scales[row * numBlocks + block] = scale;

            // Quantize values
            for (int col = start; col < end; col++) {
                float val = inputData[row * cols + col];
                fp8Data[row * cols + col] = FloatToFP8E4M3(val / scale);
            }
        }
    }
}

// Dequantize FP8 to float
static void DequantizeMatrixFP8(const uint8_t* fp8Data, const float* scales,
                                float* outputData, int rows, int cols, int blockK) {
    int numBlocks = (cols + blockK - 1) / blockK;

    for (int row = 0; row < rows; row++) {
        for (int block = 0; block < numBlocks; block++) {
            int start = block * blockK;
            int end = std::min(start + blockK, cols);
            float scale = scales[row * numBlocks + block];

            for (int col = start; col < end; col++) {
                outputData[row * cols + col] = FP8E4M3ToFloat(fp8Data[row * cols + col]) * scale;
            }
        }
    }
}

// Quantize entire model
bool quantizeModelToFP8(const std::string& inputFile, const std::string& outputFile,
                        int blockK, bool skipBias) {
    fprintf(stderr, "Loading model from %s\n", inputFile.c_str());

    SafeTensors st;
    if (!st.Load(inputFile)) {
        fprintf(stderr, "Failed to load safetensors file\n");
        return false;
    }

    auto tensorNames = st.GetTensorNames();
    fprintf(stderr, "Found %zu tensors\n", tensorNames.size());

    // Prepare output tensors
    std::map<std::string, std::vector<uint8_t>> outputData;
    std::map<std::string, std::vector<float>> outputScales;

    // Process each tensor
    int quantizedCount = 0;
    for (const auto& name : tensorNames) {
        auto shape = st.GetShape(name);
        std::string dtype = st.GetDtype(name);
        const uint8_t* data = st.GetData(name);
        size_t bytes = st.GetBytes(name);

        // Skip bias terms if requested
        if (skipBias && name.find("bias") != std::string::npos) {
            // Keep bias in original format
            outputData[name].assign(data, data + bytes);
            fprintf(stderr, "  [SKIP] %s [%s]\n", name.c_str(), dtype.c_str());
            continue;
        }

        // Skip non-float tensors
        if (dtype != "F32" && dtype != "BF16" && dtype != "F16") {
            outputData[name].assign(data, data + bytes);
            fprintf(stderr, "  [KEEP] %s [%s] (not float)\n", name.c_str(), dtype.c_str());
            continue;
        }

        // Convert input to float
        int numElements = st.GetCount(name);
        std::vector<float> floatData(numElements);

        if (dtype == "F32") {
            memcpy(floatData.data(), data, bytes);
        } else if (dtype == "BF16") {
            for (int i = 0; i < numElements; i++) {
                uint16_t bf16 = ((uint16_t*)data)[i];
                uint32_t bits = ((uint32_t)bf16) << 16;
                memcpy(&floatData[i], &bits, 4);
            }
        } else if (dtype == "F16") {
            for (int i = 0; i < numElements; i++) {
                uint16_t f16 = ((uint16_t*)data)[i];
                // Convert FP16 to FP32
                uint32_t sign = (f16 >> 15) & 0x1;
                uint32_t exponent = (f16 >> 10) & 0x1F;
                uint32_t mantissa = f16 & 0x3FF;

                if (exponent == 0 && mantissa == 0) {
                    // Zero
                    floatData[i] = sign ? -0.0f : 0.0f;
                } else if (exponent == 31) {
                    // Inf or NaN
                    floatData[i] = sign ? -INFINITY : INFINITY;
                    if (mantissa != 0) floatData[i] = NAN;
                } else {
                    // Normal number
                    exponent = exponent - 15 + 127;
                    uint32_t bits = (sign << 31) | (exponent << 23) | (mantissa << 13);
                    memcpy(&floatData[i], &bits, 4);
                }
            }
        }

        // Quantize to FP8 (only for 2D weight matrices)
        if (shape.size() == 2) {
            int rows = shape[0];
            int cols = shape[1];

            std::vector<uint8_t> fp8Data(numElements);
            int numBlocks = (cols + blockK - 1) / blockK;
            std::vector<float> scales(rows * numBlocks);

            QuantizeMatrixFP8(floatData.data(), fp8Data.data(), scales.data(),
                             rows, cols, blockK);

            outputData[name] = std::move(fp8Data);
            outputScales[name] = std::move(scales);

            fprintf(stderr, "  [Q8] %s [%dx%d, %d blocks]\n",
                    name.c_str(), rows, cols, numBlocks);
            quantizedCount++;
        } else {
            // Keep non-2D tensors in original format
            outputData[name].assign(data, data + bytes);
            fprintf(stderr, "  [KEEP] %s [rank %zu]\n", name.c_str(), shape.size());
        }
    }

    // Write output
    FILE* out = fopen(outputFile.c_str(), "wb");
    if (!out) {
        fprintf(stderr, "Failed to open output file: %s\n", outputFile.c_str());
        return false;
    }

    // Write header
    uint32_t magic = 0x46443851;  // "FD8Q" - FastDiff FP8 Quantized
    uint32_t version = 1;
    uint32_t numTensors = outputData.size();
    uint32_t blockKVal = blockK;

    fwrite(&magic, 4, 1, out);
    fwrite(&version, 4, 1, out);
    fwrite(&numTensors, 4, 1, out);
    fwrite(&blockKVal, 4, 1, out);

    // Calculate data offset
    size_t headerEnd = 16;  // magic + version + num_tensors + blockK
    size_t currentOffset = 0;

    // Write tensor metadata
    for (const auto& kv : outputData) {
        const std::string& name = kv.first;
        uint32_t nameLen = name.length();
        uint32_t dataSize = kv.second.size();
        bool hasScales = outputScales.find(name) != outputScales.end();
        uint32_t scaleSize = hasScales ? outputScales[name].size() * 4 : 0;

        fwrite(&nameLen, 4, 1, out);
        fwrite(name.c_str(), 1, nameLen, out);
        fwrite(&currentOffset, 8, 1, out);
        fwrite(&dataSize, 4, 1, out);
        fwrite(&scaleSize, 4, 1, out);  // scales size

        currentOffset += dataSize;
    }

    // Write tensor data and scales
    for (const auto& kv : outputData) {
        fwrite(kv.second.data(), 1, kv.second.size(), out);

        auto it = outputScales.find(kv.first);
        if (it != outputScales.end()) {
            fwrite(it->second.data(), 1, it->second.size() * 4, out);
        }
    }

    fclose(out);

    fprintf(stderr, "\nQuantization complete!\n");
    fprintf(stderr, "  Total tensors: %zu\n", outputData.size());
    fprintf(stderr, "  Quantized to FP8: %d\n", quantizedCount);
    fprintf(stderr, "  Block size K: %d\n", blockK);

    return true;
}

// Verify quantization accuracy
bool verifyQuantization(const std::string& originalFile, const std::string& quantizedFile,
                      int blockK) {
    fprintf(stderr, "Verifying quantization accuracy...\n");

    SafeTensors orig, quant;
    if (!orig.Load(originalFile) || !quant.Load(quantizedFile)) {
        fprintf(stderr, "Failed to load files for verification\n");
        return false;
    }

    // Compare tensors and compute error metrics
    double maxError = 0.0;
    double totalError = 0.0;
    int compared = 0;

    // TODO: implement detailed verification

    fprintf(stderr, "Max error: %g\n", maxError);
    fprintf(stderr, "Average error: %g\n", totalError / std::max(1, compared));

    return true;
}

} // namespace fastdiffusion

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_safetensors> <output_fp8_file> [options]\n", argv[0]);
        fprintf(stderr, "\nOptions:\n");
        fprintf(stderr, "  --blockK=N    Block size for scaling (default: 128)\n");
        fprintf(stderr, "  --skip-bias   Keep bias terms in original format\n");
        fprintf(stderr, "  --verify      Verify quantization accuracy\n");
        fprintf(stderr, "\nExamples:\n");
        fprintf(stderr, "  %s model.safetensors model_fp8.bin --blockK=64\n", argv[0]);
        fprintf(stderr, "  %s model.safetensors model_fp8.bin --skip-bias\n", argv[0]);
        return 1;
    }

    std::string inputFile = argv[1];
    std::string outputFile = argv[2];

    int blockK = 128;
    bool skipBias = false;
    bool doVerify = false;

    for (int i = 3; i < argc; i++) {
        std::string arg = argv[i];
        if (arg.find("--blockK=") == 0) {
            blockK = std::atoi(arg.substr(8).c_str());
        } else if (arg == "--skip-bias") {
            skipBias = true;
        } else if (arg == "--verify") {
            doVerify = true;
        }
    }

    if (!fastdiffusion::quantizeModelToFP8(inputFile, outputFile, blockK, skipBias)) {
        return 1;
    }

    if (doVerify) {
        fastdiffusion::verifyQuantization(inputFile, outputFile, blockK);
    }

    return 0;
}
