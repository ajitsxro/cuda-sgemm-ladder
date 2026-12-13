# CUDA SGEMM: naive to near-cuBLAS, one bottleneck at a time

Hand-written FP32 matrix multiply (C = A x B) in CUDA. Five kernels, each fixing the main bottleneck of the one before it, all checked for correctness against cuBLAS and benchmarked on the same inputs. Nsight Compute was used to confirm what each step changed.

## Results

GPU: NVIDIA Tesla T4 (Google Colab), FP32, M = N = K = 4096. All kernels pass the correctness check against cuBLAS at every size.

| Kernel | Time (ms) | GFLOPS | % of cuBLAS (benchmark) | % of cuBLAS (locked clocks) |
|---|---:|---:|---:|---:|
| 0_cuBLAS | 34.193 | 4019.6 | 100.0% | 100.0% |
| 1_naive | 2217.329 | 62.0 | 1.5% | 0.8% |
| 2_coalesced | 242.228 | 567.4 | 14.1% | 11.1% |
| 3_shared_mem | 158.825 | 865.4 | 21.5% | 14.3% |
| 4_1d_blocktile | 77.573 | 1771.7 | 44.1% | 31.0% |
| 5_2d_blocktile | 41.157 | 3339.4 | 83.1% | 66.5% |

The naive to 2D-tiled speedup is about 54x.

![Percent of cuBLAS](results/pct_of_cublas.png)
![GFLOPS vs size](results/gflops_vs_size.png)

### Why two "% of cuBLAS" columns

The benchmark column uses wall-clock time with the GPU picking its own clocks. The locked-clock column uses kernel durations from Nsight Compute, which locks the SM clock to base (585 MHz) for every kernel.

They differ because the T4 is a 70 W card and lowers its clock under heavy load. Dividing each Nsight duration by its benchmark time gives the effective clock during the benchmark: about 1600 MHz for the naive kernel, about 1000 MHz for kernel 5, and about 810 MHz for cuBLAS. cuBLAS keeps the FMA units busiest, draws the most power, and gets throttled the most. That makes my kernels look closer to cuBLAS than they are at equal clocks. **66.5% at locked clocks is the fair comparison.**

The same effect shows across sizes: cuBLAS hits 7.2 TFLOPS at 2048 (short runs, still at boost clock) but 4.0 TFLOPS at 4096.

### Other observations

1. **Small sizes:** at 512, kernel 5 (37.1%) barely beats kernel 4 (35.5%). A 512 x 512 output is only 16 blocks of 128 x 128, which can't fill the T4's 40 SMs. Kernel 4's 64 x 64 tiles give 64 blocks. This is why cuBLAS picks different kernels for different shapes.
2. **Correctness:** all 5 kernels accumulate over k in the same order with FMA, so they produce bitwise-identical outputs. At 512 and 4096 they also match cuBLAS exactly (max error 0), which suggests its kernel (`volta_sgemm_128x64_nn`) uses the same accumulation order. At 1024 and 2048 the max error is about 1e-4, likely because cuBLAS picked a kernel with a different summation order.

## The kernels

One file per kernel in `src/kernels/`. Row-major A (M x K), B (K x N), C (M x N).

| # | Kernel | Idea | Bottleneck it removes |
|---|---|---|---|
| 1 | `naive` | 1 thread = 1 element of C, threadIdx.x walks rows | (baseline) |
| 2 | `coalesced` | threadIdx.x walks columns instead | uncoalesced global loads and stores |
| 3 | `shared_mem` | 32x32 tiles of A and B staged in shared memory | redundant global memory traffic |
| 4 | `1d_blocktile` | 64x64 block tile, each thread computes 8 outputs | shared memory loads per FMA |
| 5 | `2d_blocktile` | 128x128 block tile, each thread computes an 8x8 patch | shared memory loads per FMA (again) |

### 1. Naive
One thread per output. Because threadIdx.x maps to the row, the 32 threads in a warp read A from 32 different rows (addresses K floats apart) and write C with a stride of N. Every warp-level load turns into many separate memory transactions.

### 2. Coalesced
Same math, one change: threadIdx.x maps to the column. Now a warp shares one row of A (a broadcast) and reads 32 consecutive floats of B (one 128-byte transaction). Only the thread-to-data mapping changed, and that alone gives a large speedup.

### 3. Shared memory tiling
A 32x32 thread block loads a 32x32 tile of A and of B into shared memory, syncs, and does 32 multiply-adds per thread from shared memory. Each global value is now reused 32 times. Two `__syncthreads()` per tile: one so the tile is fully loaded before anyone reads it, one so nobody overwrites it while others still read.

Still slow because the inner loop does 2 shared memory loads for every FMA, so it is limited by shared memory / load-store throughput, not math.

### 4. 1D block tiling
Each thread computes 8 outputs in a column. For each k it loads one B value into a register and reuses it 8 times. About 1.1 shared loads per FMA instead of 2.

### 5. 2D block tiling
Each thread computes an 8x8 patch. For each k it loads 8 values of A and 8 of B into registers and does the 8x8 outer product: 16 loads for 64 FMAs (0.25 loads per FMA). The loops over the 8x8 patch are fully unrolled so the 64 accumulators stay in registers.

### Data reuse per kernel

| Kernel | Block tile | FMAs per float loaded from global | Shared loads per FMA |
|---|---|---:|---:|
| 3 | 32 x 32, BK = 32 | 16 | 2.0 |
| 4 | 64 x 64, BK = 8 | 32 | 1.125 |
| 5 | 128 x 128, BK = 8 | 64 | 0.25 |

### Resource usage (measured on T4)

From Nsight Compute launch stats (`make info` shows the same register counts from ptxas).

| Kernel | Threads/block | Registers/thread | Shared mem/block | Spills | Blocks/SM | Achieved occupancy |
|---|---:|---:|---:|---:|---:|---:|
| 1, 2 | 1024 | 52 | 0 | 0 | 1 | 98% |
| 3 | 1024 | 41 | 8 KB | 0 | 1 | 100% |
| 4 | 512 | 70 | 4 KB | 0 | 1 | 50% |
| 5 | 256 | 127 | 8 KB | 0 | 2 | 49% |
| cuBLAS | 128 | 122 | | 0 | | 49% |

T4 (Turing) allows 1024 threads and 64K registers per SM. Kernel 5 runs at half the occupancy of kernel 3 but is about 3.9x faster, because each thread has 64 independent FMAs to issue. That hides latency with instruction-level parallelism instead of more warps.

## Build and run

Needs an NVIDIA GPU, the CUDA toolkit (nvcc, cuBLAS), and Python 3 with matplotlib.

```bash
make                 # builds ./sgemm (default ARCH=sm_75 for T4)
make run             # correctness + benchmark, writes results/results.csv
make plot            # charts + results/table.md
make info            # registers / shared memory / spills per kernel
make profile         # Nsight Compute report per kernel
```

Other GPUs: `make ARCH=sm_80` (A100), `sm_86` (RTX 30xx), `sm_89` (L4, RTX 40xx).

### Google Colab (free T4)

1. Runtime > Change runtime type > T4 GPU
2. Upload this folder (or `git clone` your repo), then in a cell:

```
!nvidia-smi
%cd cuda-sgemm-ladder
!make run
!make plot
!make info
```

## Correctness

Every kernel's output is compared element by element against cuBLAS on random inputs in [-1, 1]. C is zeroed before each check so a kernel that writes nothing fails. Tolerance is 1e-2 absolute; real differences are far smaller and come only from a different floating-point summation order.

cuBLAS is column-major, so the reference is computed as C^T = B^T * A^T, which lands in memory as row-major C without any transposes.

## Profiling

`scripts/profile.sh` runs Nsight Compute on one launch of each kernel at 4096 (SM clock locked to 585 MHz).

| Kernel | SM throughput | L1/shared throughput | DRAM throughput | IPC | Duration (ms) |
|---|---:|---:|---:|---:|---:|
| 0_cuBLAS | 96.6% | 77.2% | 14.7% | 2.28 | 47.5 |
| 1_naive | 6.1% | 99.9% | 0.9% | 0.07 | 6060 |
| 2_coalesced | 86.2% | 86.3% | 9.7% | 1.00 | 426.1 |
| 3_shared_mem | 76.1% | 90.2% | 12.4% | 0.73 | 331.9 |
| 4_1d_blocktile | 52.5% | 88.8% | 12.5% | 0.95 | 153.1 |
| 5_2d_blocktile | 65.6% | 95.3% | 13.3% | 1.48 | 71.4 |

What the profiles show:

1. **Nothing is DRAM-bound.** DRAM throughput stays under 15% for every kernel. L1 and L2 absorb the reuse, so the limits are on-chip.
2. **Naive:** the L1 pipe is 99.9% busy but IPC is 0.07. Each uncoalesced warp load splits into many L1 transactions, so warps mostly sit waiting on memory.
3. **Kernels 3 to 5:** the L1/shared memory pipe is the limiter (88 to 95% busy). Each step cuts shared loads per FMA, so IPC rises from 0.73 to 0.95 to 1.48.
4. **Kernel 5 vs cuBLAS:** both run at about 50% occupancy, limited by registers (127 vs 122 per thread). cuBLAS still reaches 96.6% SM throughput and 2.28 IPC vs 65.6% and 1.48. The gap is in the inner loop's instructions (shared memory pipe at 95%, bank conflicts, scalar loads), not occupancy.

## Known limits and next steps

1. Kernel 5 is shared-memory bound (L1/shared pipe at 95%) and has bank conflicts: each thread reads 8 consecutive B floats, so threads 8 floats apart map to the same bank (4-way), and the A reads hit a 2-way conflict. Fix: transpose the A tile when storing it and use `float4` vectorized loads (LDS.128).
2. Vectorized global loads (`float4`) to cut load instruction count.
3. Double buffering: load tile k+1 while computing tile k (with `cp.async` on Ampere and newer).
4. Warp tiling: an extra level of tiling so each warp owns a sub-tile, for better register and shared memory locality.
5. `__launch_bounds__(512, 2)` on kernel 4 to cap registers at 64 and fit 2 blocks per SM, then measure whether higher occupancy actually helps.
6. Tensor cores (WMMA / `mma.sync`) with FP16 or TF32 inputs, which is where cuBLAS gets most of its speed on newer GPUs.
7. Bounds checks so sizes do not need to be multiples of 128.

## Key takeaways

1. Mapping threads to data is the first and cheapest win: kernel 1 to 2 is a two-line change.
2. GEMM is compute-bound in theory (arithmetic intensity grows with N), but only if the kernel actually reuses data. Each step here raises reuse: global -> shared -> registers.
3. Occupancy is not the goal. Kernel 5 has half the occupancy of kernel 3 and is about 3.9x faster.
4. Profile before and after each change. Guessing the bottleneck is often wrong.
5. Benchmark with clocks in mind. On a power-limited GPU like the T4, wall-clock comparisons flatter slower kernels, because the fastest kernel gets throttled the most.

## Layout

```
src/
  main.cu              entry point: benchmark mode and single-kernel profiling mode
  benchmark.cu/.h      runs a kernel by id (including cuBLAS) and times it
  utils.cpp/.h         error-check macros, random init, upload, compare
  kernels/
    kernels.h          launch function declarations
    naive.cu           kernel 1
    coalesced.cu       kernel 2
    shared_mem.cu      kernel 3
    blocktile_1d.cu    kernel 4
    blocktile_2d.cu    kernel 5
scripts/
  plot.py              charts + markdown table from results/results.csv
  profile.sh           Nsight Compute run for every kernel
results/               benchmark output, charts, and Nsight reports from a T4
Makefile
```
