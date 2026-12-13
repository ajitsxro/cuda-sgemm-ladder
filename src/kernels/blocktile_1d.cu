// Kernel 4: 1D block tiling. Each block computes a 64x64 tile of C and each
// thread computes 8 outputs in one column, reusing each B value from a register.
// Requires M and N to be multiples of 64 and K a multiple of 8.

#include "kernels/kernels.h"

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int NUM_THREADS = (BM * BN) / TM;

__global__ void sgemm_1d_blocktile(int M, int N, int K,
                                   const float* A, const float* B, float* C) {
    __shared__ float tileA[BM * BK];
    __shared__ float tileB[BK * BN];

    int blockRowStart = blockIdx.y * BM;
    int blockColStart = blockIdx.x * BN;

    int threadCol = threadIdx.x % BN;
    int threadRow = threadIdx.x / BN;

    int loadRowA = threadIdx.x / BK;
    int loadColA = threadIdx.x % BK;
    int loadRowB = threadIdx.x / BN;
    int loadColB = threadIdx.x % BN;

    float results[TM];
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        results[i] = 0.0f;
    }

    for (int tileStart = 0; tileStart < K; tileStart += BK) {
        tileA[loadRowA * BK + loadColA] =
            A[(blockRowStart + loadRowA) * K + (tileStart + loadColA)];
        tileB[loadRowB * BN + loadColB] =
            B[(tileStart + loadRowB) * N + (blockColStart + loadColB)];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float bValue = tileB[k * BN + threadCol];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                float aValue = tileA[(threadRow * TM + i) * BK + k];
                results[i] += aValue * bValue;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int row = blockRowStart + threadRow * TM + i;
        int col = blockColStart + threadCol;
        C[row * N + col] = results[i];
    }
}

void launch_1d_blocktile(int M, int N, int K, const float* A, const float* B, float* C) {
    dim3 block(NUM_THREADS);
    dim3 grid(N / BN, M / BM);
    sgemm_1d_blocktile<<<grid, block>>>(M, N, K, A, B, C);
}
