#!/usr/bin/env bash
# run from the repo root
set -e
export OPENBLAS_NUM_THREADS=1
mkdir -p results
{ lscpu; uname -srm; date; } > results/machine.txt

for opt in O2 O3 O3_native; do
  for vec in OFF ON; do
    flags="-${opt%%_*} -DNDEBUG"
    [[ $opt == *native ]] && flags="$flags -march=native"
    dir=build/${opt}_novec_${vec}
    cmake -S . -B $dir -DBUILD_TESTS=OFF -DNO_AUTOVEC=$vec -DCMAKE_CXX_FLAGS_RELEASE="$flags" "$@"
    cmake --build $dir -j
    taskset -c 2 $dir/bench_gemm > results/gemm_${opt}_novec_${vec}.csv
    taskset -c 2 $dir/bench_gemv > results/gemv_${opt}_novec_${vec}.csv
  done
done
