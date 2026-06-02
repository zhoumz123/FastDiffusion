// convert_weights.cpp - HF safetensors to FastDiff format converter
#include "../include/safetensors.h"
#include "../include/fastdiffusion.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>

namespace fastdiffusion {

// Simple JSON writer
class JsonWriter {
    FILE* f;
    int indent;
    bool needComma;

    void writeIndent() {
        for (int i = 0; i < indent; i++) fprintf(f, "  ");
    }

public:
    JsonWriter(FILE* file) : f(file), indent(0), needComma(false) {}

    void startObject() {
        if (needComma) fprintf(f, ",\n");
        writeIndent();
        fprintf(f, "{");
        indent++;
        needComma = false;
    }

    void endObject() {
        indent--;
        fprintf(f, "\n");
        writeIndent();
        fprintf(f, "}");
        needComma = true;
    }

    void startArray() {
        if (needComma) fprintf(f, ",\n");
        writeIndent();
        fprintf(f, "[");
        indent++;
        needComma = false;
    }

    void endArray() {
        indent--;
        fprintf(f, "\n");
        writeIndent();
        fprintf(f, "]");
        needComma = true;
    }

    void writeKey(const char* key) {
        if (needComma) fprintf(f, ",\n");
        writeIndent();
        fprintf(f, "\"%s\": ", key);
        needComma = false;
    }

    void writeString(const char* val) {
        fprintf(f, "\"%s\"", val);
        needComma = true;
    }

    void writeInt(int64_t val) {
        fprintf(f, "%lld", (long long)val);
        needComma = true;
    }

    void writeFloat(double val) {
        fprintf(f, "%g", val);
        needComma = true;
    }
};

// Model type detection
enum ModelType {
    MODEL_WAN_VAE,
    MODEL_WAN_DIFFUSION,
    MODEL_UNKNOWN
};

ModelType detectModelType(const SafeTensors& st) {
    auto tensorNames = st.GetTensorNames();
    for (const auto& name : tensorNames) {
        if (name.find("encoder.") == 0 || name.find("decoder.") == 0 ||
            name.find("first_stage_model.") == 0) {
            return MODEL_WAN_VAE;
        }
        if (name.find("blocks.") == 0 || name.find("time_embed") == 0) {
            return MODEL_WAN_DIFFUSION;
        }
    }
    return MODEL_UNKNOWN;
}

// Convert weight name from HF to FastDiff format
std::string convertWeightName(const std::string& hfName, ModelType modelType) {
    std::string name = hfName;

    if (modelType == MODEL_WAN_VAE) {
        // VAE name conversion
        if (name.find("first_stage_model.") == 0) {
            name = name.substr(18);  // Remove "first_stage_model."
        } else if (name.find("vae.") == 0) {
            name = name.substr(4);   // Remove "vae."
        }
        // Convert "down_blocks.0" to "down.0"
        size_t pos = 0;
        while ((pos = name.find("down_blocks.", pos)) != std::string::npos) {
            name.replace(pos, 11, "down.");
            pos += 5;
        }
        // Convert "up_blocks.0" to "up.0"
        pos = 0;
        while ((pos = name.find("up_blocks.", pos)) != std::string::npos) {
            name.replace(pos, 10, "up.");
            pos += 4;
        }
        // Convert "mid_blocks" to "mid"
        pos = 0;
        while ((pos = name.find("mid_blocks.", pos)) != std::string::npos) {
            name.replace(pos, 11, "mid.");
            pos += 5;
        }
    } else if (modelType == MODEL_WAN_DIFFUSION) {
        // Diffusion model name conversion
        // Most names should be the same
        // Just remove any prefix like "model."
        if (name.find("model.") == 0) {
            name = name.substr(6);
        }
    }

    return name;
}

// Convert model and save as FastDiff format
bool convertModel(const std::string& inputFile, const std::string& outputFile) {
    fprintf(stderr, "Loading model from %s\n", inputFile.c_str());

    SafeTensors st;
    if (!st.Load(inputFile)) {
        fprintf(stderr, "Failed to load safetensors file\n");
        return false;
    }

    auto tensorNames = st.GetTensorNames();
    fprintf(stderr, "Found %zu tensors\n", tensorNames.size());

    // Detect model type
    ModelType modelType = detectModelType(st);
    const char* typeStr = (modelType == MODEL_WAN_VAE) ? "VAE" :
                          (modelType == MODEL_WAN_DIFFUSION) ? "Diffusion" : "Unknown";
    fprintf(stderr, "Detected model type: %s\n", typeStr);

    // Prepare output data structure
    std::map<std::string, std::pair<size_t, size_t>> tensorOffsets;  // name -> (offset, size)
    std::vector<uint8_t> allData;
    size_t currentOffset = 0;

    // Process each tensor
    for (const auto& name : tensorNames) {
        std::string fastdiffName = convertWeightName(name, modelType);

        // Get tensor info
        auto shape = st.GetShape(name);
        std::string dtype = st.GetDtype(name);
        const uint8_t* data = st.GetData(name);
        size_t bytes = st.GetBytes(name);

        fprintf(stderr, "  %s [%s] -> %s\n", name.c_str(), dtype.c_str(), fastdiffName.c_str());

        // Align to 16 bytes
        while (currentOffset % 16 != 0) {
            allData.push_back(0);
            currentOffset++;
        }

        // Store offset
        tensorOffsets[fastdiffName] = {currentOffset, bytes};

        // Copy data
        allData.resize(currentOffset + bytes);
        memcpy(allData.data() + currentOffset, data, bytes);
        currentOffset += bytes;
    }

    // Write output file
    FILE* out = fopen(outputFile.c_str(), "wb");
    if (!out) {
        fprintf(stderr, "Failed to open output file: %s\n", outputFile.c_str());
        return false;
    }

    // Write header (magic + version + num_tensors)
    uint32_t magic = 0x46444946;  // "FDIF"
    uint32_t version = 1;
    uint32_t numTensors = tensorOffsets.size();

    fwrite(&magic, 4, 1, out);
    fwrite(&version, 4, 1, out);
    fwrite(&numTensors, 4, 1, out);

    // Write tensor metadata (name_length + name + offset + size)
    for (const auto& kv : tensorOffsets) {
        const std::string& name = kv.first;
        uint32_t nameLen = name.length();
        uint64_t offset = kv.second.first;
        uint64_t size = kv.second.second;

        fwrite(&nameLen, 4, 1, out);
        fwrite(name.c_str(), 1, nameLen, out);
        fwrite(&offset, 8, 1, out);
        fwrite(&size, 8, 1, out);
    }

    // Write tensor data
    fwrite(allData.data(), 1, allData.size(), out);

    fclose(out);
    fprintf(stderr, "Saved %zu tensors to %s\n", tensorOffsets.size(), outputFile.c_str());

    return true;
}

// Split combined model into separate VAE and diffusion models
bool splitCombinedModel(const std::string& inputFile, const std::string& outputDir) {
    fprintf(stderr, "Loading combined model from %s\n", inputFile.c_str());

    SafeTensors st;
    if (!st.Load(inputFile)) {
        fprintf(stderr, "Failed to load safetensors file\n");
        return false;
    }

    // Collect tensor names by type
    std::vector<std::string> vaeTensorNames;
    std::vector<std::string> diffTensorNames;

    auto tensorNames = st.GetTensorNames();
    for (const auto& name : tensorNames) {
        if (name.find("first_stage_model.") == 0 || name.find("vae.") == 0 ||
            name.find("encoder.") == 0 || name.find("decoder.") == 0) {
            vaeTensorNames.push_back(name);
        } else {
            diffTensorNames.push_back(name);
        }
    }

    fprintf(stderr, "Found %zu VAE tensors, %zu diffusion tensors\n",
            vaeTensorNames.size(), diffTensorNames.size());

    // Write VAE model
    if (!vaeTensorNames.empty()) {
        std::string vaeOutput = outputDir + "/vae.safetensors";
        // TODO: implement writeSafetensors to write VAE tensors
        fprintf(stderr, "Would write VAE to %s (%zu tensors)\n", vaeOutput.c_str(), vaeTensorNames.size());
    }

    // Write diffusion model
    if (!diffTensorNames.empty()) {
        std::string diffOutput = outputDir + "/diffusion.safetensors";
        // TODO: implement writeSafetensors to write diffusion tensors
        fprintf(stderr, "Would write diffusion to %s (%zu tensors)\n", diffOutput.c_str(), diffTensorNames.size());
    }

    return true;
}

} // namespace fastdiffusion

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_safetensors> <output_file> [options]\n", argv[0]);
        fprintf(stderr, "\nOptions:\n");
        fprintf(stderr, "  --split      Split combined model into VAE and diffusion\n");
        fprintf(stderr, "  --format=FMT Output format (fastdiff, safetensors)\n");
        fprintf(stderr, "\nExamples:\n");
        fprintf(stderr, "  %s model.safetensors wan.fastdiff\n", argv[0]);
        fprintf(stderr, "  %s combined.safetensors ./output --split\n", argv[0]);
        return 1;
    }

    std::string inputFile = argv[1];
    std::string outputFile = argv[2];

    bool doSplit = false;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--split") == 0) {
            doSplit = true;
        }
    }

    if (doSplit) {
        fastdiffusion::splitCombinedModel(inputFile, outputFile);
    } else {
        if (!fastdiffusion::convertModel(inputFile, outputFile)) {
            return 1;
        }
    }

    fprintf(stderr, "Conversion complete!\n");
    return 0;
}
