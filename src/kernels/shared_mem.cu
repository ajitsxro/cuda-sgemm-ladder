// Kernel 3: shared memory tiling. Each 32x32 block stages 32x32 tiles of A and B
// in shared memory and reuses every loaded value 32 times.
// Requires M, N, K to be multiples of 32.

#include "kernels/kernels.h"

constexpr int TILE = 32;

__global__ void sgemm_shared_mem(int M, int N, int K,
                                 const float* A, const float* B, float* C) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = 0.0f;

    for (int tileStart = 0; tileStart < K; tileStart += TILE) {
        tileA[ty][tx] = A[row * K + (tileStart + tx)];
        tileB[ty][tx] = B[(tileStart + ty) * N + col];
        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }
        __syncthreads();
    }

    C[row * N + col] = sum;
}

void launch_shared_mem(int M, int N, int K, const float* A, const float* B, float* C) {
    dim3 block(TILE, TILE);
    dim3 grid(N / TILE, M / TILE);
    sgemm_shared_mem<<<grid, block>>>(M, N, K, A, B, C);
}
