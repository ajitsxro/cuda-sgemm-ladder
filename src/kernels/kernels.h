// Launch functions for the five hand-written SGEMM kernels.
// All matrices are row-major: A is M x K, B is K x N, C is M x N.

#pragma once

void launch_naive(int M, int N, int K, const float* A, const float* B, float* C);
void launch_coalesced(int M, int N, int K, const float* A, const float* B, float* C);
void launch_shared_mem(int M, int N, int K, const float* A, const float* B, float* C);
void launch_1d_blocktile(int M, int N, int K, const float* A, const float* B, float* C);
void launch_2d_blocktile(int M, int N, int K, const float* A, const float* B, float* C);
