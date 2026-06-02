#include "safetensors.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#include <string>

// Simple JSON parser for safetensors metadata
namespace {

struct JsonValue {
    enum Type { OBJECT, ARRAY, STRING, NUMBER, BOOL, NULL_TYPE };
    Type type;
    std::string str_val;
    double num_val;
    bool bool_val;
    std::map<std::string, JsonValue> obj_val;
    std::vector<JsonValue> arr_val;

    JsonValue() : type(NULL_TYPE), num_val(0), bool_val(false) {}
};

std::string parseJsonString(const char *s, int &pos) {
    pos++; // skip opening quote
    std::string result;
    while (s[pos] && s[pos] != '"') {
        if (s[pos] == '\\') {
            pos++;
            if (s[pos] == 'n') result += '\n';
            else if (s[pos] == 't') result += '\t';
            else if (s[pos] == 'r') result += '\r';
            else if (s[pos] == 'b') result += '\b';
            else if (s[pos] == 'f') result += '\f';
            else if (s[pos] == 'u') {
                // unicode escape, skip 4 hex digits
                pos += 4;
                result += '?'; // placeholder
            }
            else result += s[pos];
        } else {
            result += s[pos];
        }
        pos++;
    }
    pos++; // skip closing quote
    return result;
}

double parseJsonNumber(const char *s, int &pos) {
    char *end;
    double result = strtod(s + pos, &end);
    pos = end - s;
    return result;
}

JsonValue parseJsonValue(const char *s, int &pos);

JsonValue parseJsonArray(const char *s, int &pos) {
    JsonValue result;
    result.type = JsonValue::ARRAY;
    pos++; // skip '['
    while (s[pos] && s[pos] != ']') {
        while (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\t' || s[pos] == '\r') pos++;
        if (s[pos] == ']') break;
        result.arr_val.push_back(parseJsonValue(s, pos));
        while (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\t' || s[pos] == '\r') pos++;
        if (s[pos] == ',') pos++;
    }
    pos++; // skip ']'
    return result;
}

JsonValue parseJsonObject(const char *s, int &pos) {
    JsonValue result;
    result.type = JsonValue::OBJECT;
    pos++; // skip '{'
    while (s[pos] && s[pos] != '}') {
        while (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\t' || s[pos] == '\r') pos++;
        if (s[pos] == '}') break;
        std::string key = parseJsonString(s, pos);
        while (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\t' || s[pos] == '\r') pos++;
        if (s[pos] == ':') pos++;
        while (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\t' || s[pos] == '\r') pos++;
        result.obj_val[key] = parseJsonValue(s, pos);
        while (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\t' || s[pos] == '\r') pos++;
        if (s[pos] == ',') pos++;
    }
    pos++; // skip '}'
    return result;
}

JsonValue parseJsonValue(const char *s, int &pos) {
    while (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\t' || s[pos] == '\r') pos++;
    if (s[pos] == '{') return parseJsonObject(s, pos);
    if (s[pos] == '[') return parseJsonArray(s, pos);
    if (s[pos] == '"') {
        JsonValue result;
        result.type = JsonValue::STRING;
        result.str_val = parseJsonString(s, pos);
        return result;
    }
    if (s[pos] == 't' || s[pos] == 'f') {
        JsonValue result;
        result.type = JsonValue::BOOL;
        if (strncmp(s + pos, "true", 4) == 0) {
            result.bool_val = true;
            pos += 4;
        } else {
            result.bool_val = false;
            pos += 5;
        }
        return result;
    }
    if (s[pos] == 'n') {
        pos += 4;
        JsonValue result;
        result.type = JsonValue::NULL_TYPE;
        return result;
    }
    JsonValue result;
    result.type = JsonValue::NUMBER;
    result.num_val = parseJsonNumber(s, pos);
    return result;
}

} // anonymous namespace

namespace fastdiffusion {

struct SafeTensorItem {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset;
    size_t bytes;

    SafeTensorItem() : offset(0), bytes(0) {}

    size_t count() const {
        size_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

struct SafeTensors::Impl {
    std::map<std::string, SafeTensorItem> tensors;
    std::vector<uint8_t> data;
};

SafeTensors::SafeTensors() : impl(new Impl()) {}

SafeTensors::~SafeTensors() {
    delete impl;
}

bool SafeTensors::Load(const std::string &filepath) {
    FILE *f = fopen(filepath.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "Failed to open safetensors file: %s\n", filepath.c_str());
        return false;
    }

    // Read header length (8 bytes little endian)
    uint64_t header_len;
    if (fread(&header_len, 8, 1, f) != 1) {
        fclose(f);
        return false;
    }

    // Read JSON header
    std::vector<char> header(header_len + 1);
    if (fread(header.data(), 1, header_len, f) != header_len) {
        fclose(f);
        return false;
    }
    header[header_len] = '\0';

    // Parse JSON
    int pos = 0;
    JsonValue json = parseJsonObject(header.data(), pos);

    // Extract tensor metadata
    if (json.type == JsonValue::OBJECT) {
        for (const auto &kv : json.obj_val) {
            if (kv.first == "__metadata__") continue;

            const JsonValue &tensor_info = kv.second;
            SafeTensorItem item;
            item.name = kv.first;

            if (tensor_info.obj_val.count("type"))
                item.dtype = tensor_info.obj_val.at("type").str_val;
            if (tensor_info.obj_val.count("dtype"))
                item.dtype = tensor_info.obj_val.at("dtype").str_val;

            if (tensor_info.obj_val.count("shape")) {
                const JsonValue &shape = tensor_info.obj_val.at("shape");
                if (shape.type == JsonValue::ARRAY) {
                    for (const auto &dim : shape.arr_val) {
                        item.shape.push_back((size_t)dim.num_val);
                    }
                }
            }

            if (tensor_info.obj_val.count("data_offsets")) {
                const JsonValue &offsets = tensor_info.obj_val.at("data_offsets");
                if (offsets.type == JsonValue::ARRAY && offsets.arr_val.size() >= 2) {
                    item.offset = 8 + header_len + (size_t)offsets.arr_val[0].num_val;
                    size_t end = (size_t)offsets.arr_val[1].num_val;
                    item.bytes = end - (size_t)offsets.arr_val[0].num_val;
                }
            }

            impl->tensors[item.name] = item;
        }
    }

    // Read tensor data
    fseek(f, 0, SEEK_END);
    size_t file_size = ftell(f);
    fseek(f, 8 + header_len, SEEK_SET);
    impl->data.resize(file_size - 8 - header_len);
    size_t ret = fread(impl->data.data(), 1, impl->data.size(), f);
    (void)ret; // Suppress unused warning
    fclose(f);

    return true;
}

std::vector<std::string> SafeTensors::GetTensorNames() const {
    std::vector<std::string> names;
    for (const auto &kv : impl->tensors) {
        names.push_back(kv.first);
    }
    return names;
}

bool SafeTensors::HasTensor(const std::string &name) const {
    return impl->tensors.find(name) != impl->tensors.end();
}

std::vector<size_t> SafeTensors::GetShape(const std::string &name) const {
    auto it = impl->tensors.find(name);
    if (it != impl->tensors.end()) {
        return it->second.shape;
    }
    return {};
}

std::string SafeTensors::GetDtype(const std::string &name) const {
    auto it = impl->tensors.find(name);
    if (it != impl->tensors.end()) {
        return it->second.dtype;
    }
    return "";
}

const uint8_t* SafeTensors::GetData(const std::string &name) const {
    auto it = impl->tensors.find(name);
    if (it != impl->tensors.end()) {
        size_t data_offset = it->second.offset - (8 + GetHeaderSize());
        return impl->data.data() + data_offset;
    }
    return nullptr;
}

size_t SafeTensors::GetBytes(const std::string &name) const {
    auto it = impl->tensors.find(name);
    if (it != impl->tensors.end()) {
        return it->second.bytes;
    }
    return 0;
}

size_t SafeTensors::GetCount(const std::string &name) const {
    auto it = impl->tensors.find(name);
    if (it != impl->tensors.end()) {
        return it->second.count();
    }
    return 0;
}

DataType SafeTensors::GetFastDiffDtype(const std::string &name) const {
    std::string dtype = GetDtype(name);
    if (dtype == "F32" || dtype == "float32") return DTYPE_FLOAT32;
    if (dtype == "F16" || dtype == "float16") return DTYPE_FLOAT16;
    if (dtype == "BF16" || dtype == "bfloat16") return DTYPE_BFLOAT16;
    if (dtype == "F8_E4M3" || dtype == "float8_e4m3fn") return DTYPE_FP8_E4M3;
    if (dtype == "I8" || dtype == "int8") return DTYPE_INT8;
    return DTYPE_FLOAT32; // default
}

size_t SafeTensors::GetHeaderSize() const {
    size_t total = 8; // header_len field
    for (const auto &kv : impl->tensors) {
        total += kv.second.bytes;
    }
    return impl->data.size(); // approximation
}

Tensor SafeTensors::LoadTensor(const std::string &name, DataDevice device, int deviceId) const {
    Tensor result;
    if (!HasTensor(name)) {
        fprintf(stderr, "Tensor not found: %s\n", name.c_str());
        return result;
    }

    auto it = impl->tensors.find(name);
    result.dims.clear();
    for (size_t d : it->second.shape) {
        result.dims.push_back((int)d);
    }
    result.dtype = GetFastDiffDtype(name);

    const uint8_t *data = GetData(name);
    size_t bytes = GetBytes(name);

    if (device == DEVICE_CPU) {
        result.Allocate(DEVICE_CPU, 0);
        memcpy(result.cpuData, data, bytes);
    } else {
        result.Allocate(device, deviceId);
        CudaCopyToDevice(result.cudaData, data, bytes, deviceId);
    }

    return result;
}

} // namespace fastdiffusion
