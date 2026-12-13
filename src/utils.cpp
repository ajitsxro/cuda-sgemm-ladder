// Host helpers: random matrix init, copying to the GPU, and comparing results.

#include "utils.h"

#include <cmath>

void fill_random(std::vector<float>& data) {
    for (size_t i = 0; i < data.size(); i++) {
        float zeroToOne = (float)rand() / (float)RAND_MAX;
        data[i] = 2.0f * zeroToOne - 1.0f;
    }
}

float* copy_to_device(const std::vector<float>& host) {
    float* device = nullptr;
    size_t bytes = host.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&device, bytes));
    CUDA_CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float maxDiff = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float diff = fabsf(a[i] - b[i]);
        if (diff > maxDiff) {
            maxDiff = diff;
        }
    }
    return maxDiff;
}
