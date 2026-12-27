#!/usr/bin/env bash
# needs real hardware counters (usually not available in WSL / VMs)
set -e
size=${1:-1024}
dir=build/O3_novec_OFF
mkdir -p results
kernels="naive ikj blocked packed $(grep -qi avx2 /proc/cpuinfo && echo avx2 || echo neon)"
for k in $kernels; do
  taskset -c 2 perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses -o results/perf_${k}_${size}.txt $dir/bench_gemm $k $size > /dev/null
done
