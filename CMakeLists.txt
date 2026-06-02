cmake_minimum_required(VERSION 3.22)

project(fastdiffusion LANGUAGES CXX)

option(USE_CUDA "Enable CUDA support" ON)
option(UNIT_TEST "Build unit tests" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -O2")

# Core sources
set(FASTDIFFUSION_CORE_SOURCES
    src/fastdiffusion.cpp
    src/executor.cpp
    src/device.cpp
    src/scheduler.cpp
    src/safetensors.cpp
    src/models/wan_model.cpp
    src/models/wan_vae.cpp
    src/pipeline.cpp
)

# CUDA sources
set(FASTDIFFUSION_CUDA_SOURCES
    src/devices/cuda/cudadevice.cpp
    src/devices/cuda/kernels/cuda_utils.cu
    src/devices/cuda/kernels/linear.cu
    src/devices/cuda/kernels/attention.cu
    src/devices/cuda/kernels/norm.cu
    src/devices/cuda/kernels/activation.cu
    src/devices/cuda/kernels/elementwise.cu
    src/devices/cuda/kernels/conv.cu
    src/devices/cuda/kernels/fused.cu
)

# Include directories
include_directories(include)
include_directories(src/devices/cuda/include)

if(USE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    # Find CUDA toolkit and set include directories
    find_package(CUDAToolkit REQUIRED)
    include_directories(${CUDA_INCLUDE_DIRS})
    # Set proper CUDA architecture for RTX 5090 (compute capability 10.0)
    set(CMAKE_CUDA_ARCHITECTURES 90-real)
    add_compile_definitions(USE_CUDA)
endif()

# Core object library
add_library(fastdiffusion_core OBJECT ${FASTDIFFUSION_CORE_SOURCES})
set_target_properties(fastdiffusion_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# CUDA object library
if(USE_CUDA)
    add_library(fastdiffusion_cuda OBJECT ${FASTDIFFUSION_CUDA_SOURCES})
    set_target_properties(fastdiffusion_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # Link CUDA runtime
    target_link_libraries(fastdiffusion_cuda PUBLIC CUDA::cudart)
endif()

# Shared library
if(USE_CUDA)
    add_library(fastdiffusion SHARED $<TARGET_OBJECTS:fastdiffusion_core> $<TARGET_OBJECTS:fastdiffusion_cuda>)
    target_link_libraries(fastdiffusion PUBLIC CUDA::cudart CUDA::cublas)
else()
    add_library(fastdiffusion SHARED $<TARGET_OBJECTS:fastdiffusion_core>)
endif()

# Static library
if(USE_CUDA)
    add_library(fastdiffusion_static STATIC $<TARGET_OBJECTS:fastdiffusion_core> $<TARGET_OBJECTS:fastdiffusion_cuda>)
    target_link_libraries(fastdiffusion_static PUBLIC CUDA::cudart CUDA::cublas)
else()
    add_library(fastdiffusion_static STATIC $<TARGET_OBJECTS:fastdiffusion_core>)
endif()

# Weight conversion tools
add_executable(quantize_fp8 tools/quantize_fp8.cpp)
target_link_libraries(quantize_fp8 fastdiffusion)

add_executable(convert_weights tools/convert_weights.cpp)
target_link_libraries(convert_weights fastdiffusion)

# Unit test
if(UNIT_TEST)
    add_executable(op_test test/test_tensor.cpp)
    target_link_libraries(op_test fastdiffusion)
endif()

message(STATUS "FastDiffusion Build Configuration:")
message(STATUS "  USE_CUDA: ${USE_CUDA}")
message(STATUS "  UNIT_TEST: ${UNIT_TEST}")
message(STATUS "  CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")
