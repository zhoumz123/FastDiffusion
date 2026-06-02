#include <cuda_runtime.h>
#include <cstdio>

extern "C" {

void *CudaMalloc(size_t bytes, int deviceId) {
    void *ptr = nullptr;
    cudaError_t err = cudaSetDevice(deviceId);
    if (err != cudaSuccess) {
        fprintf(stderr, "CudaMalloc: cudaSetDevice(%d) failed: %s\n", deviceId, cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "CudaMalloc: cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
        return nullptr;
    }
    return ptr;
}

void CudaFree(void *ptr) {
    if (ptr) {
        cudaError_t err = cudaFree(ptr);
        if (err != cudaSuccess) {
            fprintf(stderr, "CudaFree: cudaFree failed: %s\n", cudaGetErrorString(err));
        }
    }
}

void CudaCopyToDevice(void *dst, const void *src, size_t bytes, int deviceId) {
    cudaError_t err = cudaSetDevice(deviceId);
    if (err != cudaSuccess) {
        fprintf(stderr, "CudaCopyToDevice: cudaSetDevice(%d) failed: %s\n", deviceId, cudaGetErrorString(err));
        return;
    }
    err = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "CudaCopyToDevice: cudaMemcpy H2D failed: %s\n", cudaGetErrorString(err));
    }
}

void CudaCopyToHost(void *dst, const void *src, size_t bytes, int deviceId) {
    cudaError_t err = cudaSetDevice(deviceId);
    if (err != cudaSuccess) {
        fprintf(stderr, "CudaCopyToHost: cudaSetDevice(%d) failed: %s\n", deviceId, cudaGetErrorString(err));
        return;
    }
    err = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "CudaCopyToHost: cudaMemcpy D2H failed: %s\n", cudaGetErrorString(err));
    }
}

} // extern "C"
