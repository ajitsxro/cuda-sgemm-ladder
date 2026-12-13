// Runs an SGEMM by kernel id (0 = cuBLAS, 1-5 = hand-written kernels) and times it.

#pragma once

#include <cublas_v2.h>

const int NUM_KERNELS = 6;
extern const char* KERNEL_NAMES[NUM_KERNELS];

void run_sgemm(int kernelId, int M, int N, int K,
               const float* dA, const float* dB, float* dC,
               cublasHandle_t handle);

float time_sgemm_ms(int kernelId, int M, int N, int K,
                    const float* dA, const float* dB, float* dC,
                    cublasHandle_t handle, int warmupRuns, int timedRuns);
