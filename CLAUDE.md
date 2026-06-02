# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FastDiffusion is a pure C++ inference engine for video diffusion models, specifically the Wan multitalk video generation model. It provides CUDA-accelerated kernels for high-performance video generation with Python bindings via ctypes.

The architecture follows a similar pattern to FastLLM:
- **Tensor System**: Multi-device tensors supporting CPU/CUDA with BF16/FP8/FP32 data types
- **Operator Dispatch**: Device-agnostic operator calls dispatched to CUDA devices via `Executor`
- **Pipeline**: Complete inference pipeline from model loading to frame generation

## Build Commands

```bash
# Configure and build with CUDA support
mkdir -p build && cd build
cmake .. -DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
make -j8

# Build with unit tests
cmake .. -DUSE_CUDA=ON -DUNIT_TEST=ON
make -j8

# Run unit tests
./op_test

# Run integration tests (Python)
python test/test_integration.py
```

### Build Outputs
- `libfastdiffusion.so` - Shared library (loaded by Python bindings)
- `libfastdiffusion_static.a` - Static library
- `quantize` - FP8 quantization tool (`tools/quantize_fp8.cpp`)
- `convert_weights` - Weight converter tool (`tools/convert_weights.cpp`)

## Architecture

### Core Components

**Tensor (`fastdiffusion.h`)**: Multi-dimensional array with device placement (CPU/CUDA) and various data types (FLOAT32, BFLOAT16, FP8_E4M3, etc). Supports quantization with block-wise scaling.

**Executor (`executor.h/cpp`)**: Device-agnostic operator dispatcher. Maintains a registry of `BaseDevice` implementations and routes operator calls to the appropriate device.

**Device Abstraction (`device.h/cpp`)**:
- `BaseDevice` - Abstract base with virtual methods for memory management and operator execution
- `BaseOperator` - Abstract base for operator implementations
- CUDA implementation in `src/devices/cuda/cudadevice.cpp`

**Models (`models/`)**:
- `BaseDiffusionModel` - Base class with `WeightMap` and load methods
- `WanModel` - 40-layer transformer with 3D RoPE, cross-attention (text/image/audio), AdaLN, gated FFN
- `WanVAE` - 3D convolutional encoder/decoder with spatial attention

**Pipeline (`pipeline.h/cpp`)**:
- `FastDiffusionPipeline` - High-level API combining model, VAE, and scheduler
- C API exported for ctypes Python bindings (see `pipeline.cpp`)

**Scheduler (`scheduler.h/cpp`)**:
- `EulerScheduler` - Euler diffusion scheduler with timestep transformation

### CUDA Kernels (`src/devices/cuda/kernels/`)

Each `.cu` file implements specific operators called via the CUDA device:
- `linear.cu` - Linear layers (BF16/FP8) via cuBLAS
- `attention.cu` - Flash attention with GQA (grouped-query attention) support
- `conv.cu` - 3D/2D convolution kernels
- `norm.cu` - RMSNorm, LayerNorm
- `activation.cu` - GELU, SiLU, ReLU, Sigmoid
- `fused.cu` - Fused operators (LinearGelu, AdaLNFused, GateUpSilu, QKVRoPE3D, Conv3dSiLU)
- `elementwise.cu` - Elementwise operations (Cat, Mul, Add)
- `cuda_utils.cu` - CUDA utility functions

## Key Design Patterns

**Operator Dispatch**: Operators are declared as free functions in `fastdiffusion.h` (e.g., `Linear`, `Attention`). The implementation in `fastdiffusion.cpp` calls `GetExecutor()->Run()`, which dispatches to the appropriate device backend.

**Model Configuration**: Models use config structs (`WanConfig`, `VAEConfig`) to define architecture parameters. The config is used during weight loading and forward pass initialization.

**Weight Loading**: Models load from HuggingFace-style safetensors directories via `LoadFromHF()`. Weights are stored in a `WeightMap` (string → Tensor mapping).

**C API for Python**: The pipeline exports C functions (`fastdiffusion_*`) that are called via ctypes in `tools/scripts/fastdiffusion.py`. This avoids Python C extension complexity.

## Testing

**C++ Unit Tests** (`test/test_tensor.cpp`):
- Test Tensor operations: allocation, reshape, move semantics, WeightMap
- Build with `-DUNIT_TEST=ON` to enable
- Run with `./op_test` from build directory

**Python Integration Tests** (`test/test_integration.py`):
- Tests require compiled `libfastdiffusion.so` and CUDA
- Validates pipeline creation and (optionally) compares against PyTorch

## Adding New Operators

1. Add free function declaration in `include/fastdiffusion.h`
2. Add wrapper implementation in `src/fastdiffusion.cpp` calling `GetExecutor()->Run()`
3. Implement operator in `src/devices/cuda/cudadevice.cpp` (switch case in `Run()`)
4. Add CUDA kernel in `src/devices/cuda/kernels/` if needed
5. Update `CMakeLists.txt` if adding new source files

## Adding New Models

1. Create config struct in `include/models/my_model.h`
2. Extend `BaseDiffusionModel` in `include/models/my_model.h`
3. Implement `LoadFromHF()` and forward pass in `src/models/my_model.cpp`
4. Register weight keys matching safetensors file structure
