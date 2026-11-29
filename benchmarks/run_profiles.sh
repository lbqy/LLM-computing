#!/usr/bin/env bash
# Run on an idle GPU, from the repository root; override PYTHON/NSYS as needed.
set -euo pipefail
PYTHON=${PYTHON:-python}
NSYS=${NSYS:-/opt/nvidia/nsight-compute/2025.1.1/host/target-linux-x64/nsys}
mkdir -p results
for stage in prefill decode; do
    shape=4,32,1024,64
    if [ "$stage" = decode ]; then shape=1,1,16384,64; fi
    for backend in triton_baseline triton; do
        output="results/${stage}_${backend}"
        "$NSYS" profile --force-overwrite=true --trace=cuda,nvtx --sample=none \
            --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
            -o "$output" "$PYTHON" benchmarks/profile_attention.py \
            --stage "$stage" --backend "$backend" --shape "$shape" --iterations 5 \
            > "${output}_profile.log" 2>&1
        "$NSYS" stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv \
            "${output}.nsys-rep" > "${output}_nsys.csv" 2>&1
        echo "Captured $stage $backend"
    done
done
