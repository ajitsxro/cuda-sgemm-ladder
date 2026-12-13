Results at M = N = K = 4096:

| Kernel | Time (ms) | GFLOPS | % of cuBLAS | Max abs error |
|---|---:|---:|---:|---:|
| 0_cuBLAS | 34.193 | 4019.6 | 100.0% | 0.0e+00 |
| 1_naive | 2217.329 | 62.0 | 1.5% | 0.0e+00 |
| 2_coalesced | 242.228 | 567.4 | 14.1% | 0.0e+00 |
| 3_shared_mem | 158.825 | 865.4 | 21.5% | 0.0e+00 |
| 4_1d_blocktile | 77.573 | 1771.7 | 44.1% | 0.0e+00 |
| 5_2d_blocktile | 41.157 | 3339.4 | 83.1% | 0.0e+00 |
