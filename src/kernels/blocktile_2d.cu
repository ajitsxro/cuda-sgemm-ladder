// Kernel 5: 2D block tiling. Each block computes a 128x128 tile of C and each
// thread computes an 8x8 patch as an outer product of register-cached A and B values.
// Requires M and N to be multiples of 128 and K a multiple of 8.

#include "kernels/kernels.h"

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int NUM_THREADS = (BM * BN) / (TM * TN);

__global__ void sgemm_2d_blocktile(int M, int N, int K,
                                   const float* A, const float* B, float* C) {
    __shared__ float tileA[BM * BK];
    __shared__ float tileB[BK * BN];

    int blockRowStart = blockIdx.y * BM;
    int blockColStart = blockIdx.x * BN;

    int threadCol = threadIdx.x % (BN / TN);
    int threadRow = threadIdx.x / (BN / TN);

    int loadRowA = threadIdx.x / BK;
    int loadColA = threadIdx.x % BK;
    int strideA = NUM_THREADS / BK;
    int loadRowB = threadIdx.x / BN;
    int loadColB = threadIdx.x % BN;
    int strideB = NUM_THREADS / BN;

    float results[TM * TN];
    float regA[TM];
    float regB[TN];
    #pragma unroll
    for (int i = 0; i < TM * TN; i++) {
        results[i] = 0.0f;
    }

    for (int tileStart = 0; tileStart < K; tileStart += BK) {
        for (int offset = 0; offset < BM; offset += strideA) {
            int r = loadRowA + offset;
            tileA[r * BK + loadColA] = A[(blockRowStart + r) * K + (tileStart + loadColA)];
        }
        for (int offset = 0; offset < BK; offset += strideB) {
            int r = loadRowB + offset;
            tileB[r * BN + loadColB] = B[(tileStart + r) * N + (blockColStart + loadColB)];
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                regA[i] = tileA[(threadRow * TM + i) * BK + k];
            }
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                regB[j] = tileB[k * BN + threadCol * TN + j];
            }
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                #pragma unroll
                for (int j = 0; j < TN; j++) {
                    results[i * TN + j] += regA[i] * regB[j];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int row = blockRowStart + threadRow * TM + i;
            int col = blockColStart + threadCol * TN + j;
            C[row * N + col] = results[i * TN + j];
        }
    }
}

void launch_2d_blocktile(int M, int N, int K, const float* A, const float* B, float* C) {
    dim3 block(NUM_THREADS);
    dim3 grid(N / BN, M / BM);
    sgemm_2d_blocktile<<<grid, block>>>(M, N, K, A, B, C);
}
