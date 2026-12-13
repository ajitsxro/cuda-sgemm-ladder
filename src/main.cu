// Entry point. With no arguments, checks every kernel against cuBLAS and benchmarks
// them at sizes 512 to 4096, writing results/results.csv.
// With "<kernel_id> <size>", runs that one kernel once so Nsight Compute can profile it.

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "benchmark.h"
#include "utils.h"

const int WARMUP_RUNS = 1;
const int TIMED_RUNS = 5;
const float TOLERANCE = 1e-2f;

static void print_gpu_info() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf("  SMs: %d | max threads/SM: %d | regs/SM: %d | smem/block: %zu KB\n\n",
           prop.multiProcessorCount,
           prop.maxThreadsPerMultiProcessor,
           prop.regsPerMultiprocessor,
           prop.sharedMemPerBlock / 1024);
}

static void profile_one(int kernelId, int size, cublasHandle_t handle) {
    std::vector<float> hA((size_t)size * size);
    std::vector<float> hB((size_t)size * size);
    srand(42);
    fill_random(hA);
    fill_random(hB);

    float* dA = copy_to_device(hA);
    float* dB = copy_to_device(hB);
    float* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dC, hA.size() * sizeof(float)));

    run_sgemm(kernelId, size, size, size, dA, dB, dC, handle);
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Ran %s once at %d x %d x %d\n", KERNEL_NAMES[kernelId], size, size, size);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}

static void benchmark_size(int size, cublasHandle_t handle, FILE* csv) {
    int M = size;
    int N = size;
    int K = size;
    size_t countC = (size_t)M * N;

    std::vector<float> hA((size_t)M * K);
    std::vector<float> hB((size_t)K * N);
    std::vector<float> hRef(countC);
    std::vector<float> hOut(countC);
    srand(42);
    fill_random(hA);
    fill_random(hB);

    float* dA = copy_to_device(hA);
    float* dB = copy_to_device(hB);
    float* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dC, countC * sizeof(float)));

    run_sgemm(0, M, N, K, dA, dB, dC, handle);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hRef.data(), dC, countC * sizeof(float), cudaMemcpyDeviceToHost));

    double flops = 2.0 * M * N * K;
    double cublasGflops = 0.0;

    printf("=== M = N = K = %d ===\n", size);
    printf("%-16s %10s %10s %10s %11s %6s\n",
           "kernel", "time(ms)", "GFLOPS", "%cuBLAS", "max_err", "check");

    for (int kernelId = 0; kernelId < NUM_KERNELS; kernelId++) {
        CUDA_CHECK(cudaMemset(dC, 0, countC * sizeof(float)));
        run_sgemm(kernelId, M, N, K, dA, dB, dC, handle);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hOut.data(), dC, countC * sizeof(float), cudaMemcpyDeviceToHost));
        float maxErr = max_abs_diff(hOut, hRef);
        bool passed = maxErr < TOLERANCE;

        float ms = time_sgemm_ms(kernelId, M, N, K, dA, dB, dC, handle,
                                 WARMUP_RUNS, TIMED_RUNS);
        double gflops = flops / (ms * 1.0e6);
        if (kernelId == 0) {
            cublasGflops = gflops;
        }
        double pctOfCublas = 100.0 * gflops / cublasGflops;

        printf("%-16s %10.3f %10.1f %9.1f%% %11.2e %6s\n",
               KERNEL_NAMES[kernelId], ms, gflops, pctOfCublas, maxErr,
               passed ? "PASS" : "FAIL");
        fprintf(csv, "%d,%s,%.4f,%.2f,%.2f,%.3e,%d\n",
                size, KERNEL_NAMES[kernelId], ms, gflops, pctOfCublas, maxErr,
                passed ? 1 : 0);
    }
    printf("\n");

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}

int main(int argc, char** argv) {
    print_gpu_info();

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    if (argc == 3) {
        int kernelId = atoi(argv[1]);
        int size = atoi(argv[2]);
        if (kernelId < 0 || kernelId >= NUM_KERNELS || size <= 0 || size % 128 != 0) {
            fprintf(stderr, "Usage: %s <kernel_id 0-5> <size, multiple of 128>\n", argv[0]);
            return 1;
        }
        profile_one(kernelId, size, handle);
        CUBLAS_CHECK(cublasDestroy(handle));
        return 0;
    }

    FILE* csv = fopen("results/results.csv", "w");
    if (csv == nullptr) {
        fprintf(stderr, "Could not open results/results.csv (run: mkdir -p results)\n");
        return 1;
    }
    fprintf(csv, "size,kernel,time_ms,gflops,pct_of_cublas,max_abs_error,passed\n");

    std::vector<int> sizes = {512, 1024, 2048, 4096};
    for (size_t i = 0; i < sizes.size(); i++) {
        benchmark_size(sizes[i], handle, csv);
    }

    fclose(csv);
    CUBLAS_CHECK(cublasDestroy(handle));
    printf("Wrote results/results.csv\n");
    return 0;
}
