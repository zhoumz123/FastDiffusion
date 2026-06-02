#include "fastdiffusion.h"
#include <cstdio>
#include <cstring>

using namespace fastdiffusion;

int main() {
    // Test 1: CPU allocation and count/bytes check
    {
        Tensor t({2, 3, 4}, DTYPE_FLOAT32);
        t.Allocate(DEVICE_CPU, 0);
        assert(t.Count() == 24);
        assert(t.GetBytes() == 24 * 4);
        assert(t.cpuData != nullptr);
        assert(t.cudaData == nullptr);
        printf("Test 1 passed: CPU allocation and count/bytes check\n");
    }

    // Test 2: Reshape preserves count
    {
        Tensor t({2, 3, 4}, DTYPE_FLOAT32);
        t.Allocate(DEVICE_CPU, 0);
        int origCount = t.Count();
        t.Reshape({6, 4});
        assert(t.Count() == origCount);
        assert(t.dims.size() == 2);
        assert(t.dims[0] == 6);
        assert(t.dims[1] == 4);
        printf("Test 2 passed: Reshape preserves count\n");
    }

    // Test 3: Empty factory
    {
        auto t = Tensor::Empty({5, 10}, DTYPE_FLOAT32, DEVICE_CPU, 0);
        assert(t.Count() == 50);
        assert(t.GetBytes() == 50 * 4);
        assert(t.cpuData != nullptr);
        assert(t.device == DEVICE_CPU);
        printf("Test 3 passed: Empty factory\n");
    }

    // Test 4: FromCPU with value verification
    {
        float data[] = {1.0f, 2.0f, 3.0f, 4.0f};
        auto t = Tensor::FromCPU({2, 2}, data, DTYPE_FLOAT32);
        assert(t.Count() == 4);
        assert(t.cpuData != nullptr);
        float *ptr = reinterpret_cast<float *>(t.cpuData);
        assert(ptr[0] == 1.0f);
        assert(ptr[1] == 2.0f);
        assert(ptr[2] == 3.0f);
        assert(ptr[3] == 4.0f);
        printf("Test 4 passed: FromCPU with value verification\n");
    }

    // Test 5: Move semantics
    {
        auto t1 = Tensor::Empty({3, 3}, DTYPE_FLOAT32, DEVICE_CPU, 0);
        uint8_t *dataPtr = t1.cpuData;
        assert(dataPtr != nullptr);

        Tensor t2(std::move(t1));
        assert(t2.cpuData == dataPtr);
        assert(t1.cpuData == nullptr);
        assert(t1.cudaData == nullptr);

        auto t3 = Tensor::Empty({1, 1}, DTYPE_FLOAT32, DEVICE_CPU, 0);
        uint8_t *oldT3Data = t3.cpuData;
        t3 = std::move(t2);
        assert(t3.cpuData == dataPtr);
        assert(t2.cpuData == nullptr);
        (void)oldT3Data;
        printf("Test 5 passed: Move semantics\n");
    }

    // Test 6: WeightMap Contains check
    {
        WeightMap wm;
        assert(!wm.Contains("layer0.weight"));
        float data[] = {1.0f};
        wm.weight.emplace("layer0.weight", Tensor::FromCPU({1}, data, DTYPE_FLOAT32));
        assert(wm.Contains("layer0.weight"));
        assert(wm["layer0.weight"].Count() == 1);
        printf("Test 6 passed: WeightMap Contains check\n");
    }

    printf("All 6 tests passed.\n");
    return 0;
}
