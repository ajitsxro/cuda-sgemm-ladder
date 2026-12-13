#!/usr/bin/env bash
# Profiles one launch of each kernel (0 = cuBLAS, 1-5 = hand-written) with Nsight Compute.
# Usage: bash scripts/profile.sh [size]. Reports are written to results/profile_k<id>.{ncu-rep,txt}.

set -e

SIZE=${1:-4096}
mkdir -p results

for KERNEL in 0 1 2 3 4 5; do
    echo "=== kernel $KERNEL at $SIZE ==="

    ncu --kernel-name regex:gemm \
        --launch-count 1 \
        --section SpeedOfLight \
        --section ComputeWorkloadAnalysis \
        --section MemoryWorkloadAnalysis \
        --section Occupancy \
        --section LaunchStats \
        --export "results/profile_k${KERNEL}" \
        --force-overwrite \
        ./sgemm "$KERNEL" "$SIZE"

    ncu --import "results/profile_k${KERNEL}.ncu-rep" --page details \
        > "results/profile_k${KERNEL}.txt"
done
