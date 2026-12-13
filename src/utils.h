// Error-checking macros and host helpers for creating, uploading, and comparing matrices.

#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            fprintf(stderr, "CUDA error: %s at %s:%d\n",                \
                    cudaGetErrorString(err), __FILE__, __LINE__);       \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

#define CUBLAS_CHECK(call)                                              \
    do {                                                                \
        cublasStatus_t status = (call);                                 \
        if (status != CUBLAS_STATUS_SUCCESS) {                          \
            fprintf(stderr, "cuBLAS error: %d at %s:%d\n",              \
                    (int)status, __FILE__, __LINE__);                   \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

void fill_random(std::vector<float>& data);
float* copy_to_device(const std::vector<float>& host);
float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b);
