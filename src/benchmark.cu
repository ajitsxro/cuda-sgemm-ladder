// Dispatches an SGEMM by kernel id and times it with CUDA events.
// cuBLAS is column-major, so the reference computes C^T = B^T * A^T,
// which is exactly row-major C in memory.

#include "benchmark.h"

#include "kernels/kernels.h"
#include "utils.h"

const char* KERNEL_NAMES[NUM_KERNELS] = {
    "0_cuBLAS",
    "1_naive",
    "2_coalesced",
    "3_shared_mem",
    "4_1d_blocktile",
    "5_2d_blocktile",
};

static void run_cublas(int M, int N, int K,
                       const float* dA, const float* dB, float* dC,
                       cublasHandle_t handle) {
    float alpha = 1.0f;
    float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             dB, N,
                             dA, K,
                             &beta,
                             dC, N));
}

void run_sgemm(int kernelId, int M, int N, int K,
               const float* dA, const float* dB, float* dC,
               cublasHandle_t handle) {
    switch (kernelId) {
        case 0: run_cublas(M, N, K, dA, dB, dC, handle); break;
        case 1: launch_naive(M, N, K, dA, dB, dC); break;
        case 2: launch_coalesced(M, N, K, dA, dB, dC); break;
        case 3: launch_shared_mem(M, N, K, dA, dB, dC); break;
        case 4: launch_1d_blocktile(M, N, K, dA, dB, dC); break;
        case 5: launch_2d_blocktile(M, N, K, dA, dB, dC); break;
        default:
            fprintf(stderr, "Unknown kernel id %d\n", kernelId);
            exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaGetLastError());
}

float time_sgemm_ms(int kernelId, int M, int N, int K,
                    const float* dA, const float* dB, float* dC,
                    cublasHandle_t handle, int warmupRuns, int timedRuns) {
    for (int i = 0; i < warmupRuns; i++) {
        run_sgemm(kernelId, M, N, K, dA, dB, dC, handle);
    }

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < timedRuns; i++) {
        run_sgemm(kernelId, M, N, K, dA, dB, dC, handle);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return totalMs / timedRuns;
}
