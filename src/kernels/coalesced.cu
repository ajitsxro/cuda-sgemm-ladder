// Kernel 2: same math as the naive kernel, but threadIdx.x maps to columns,
// so each warp reads B and writes C at consecutive addresses.

#include "kernels/kernels.h"

__global__ void sgemm_coalesced(int M, int N, int K,
                                const float* A, const float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

void launch_coalesced(int M, int N, int K, const float* A, const float* B, float* C) {
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    sgemm_coalesced<<<grid, block>>>(M, N, K, A, B, C);
}
