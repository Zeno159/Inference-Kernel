# inference-kernels

fp32 matrix multiply (GEMM) and matrix-vector (GEMV) kernels in C++, going from a naive loop to SIMD.
AVX2 + FMA on x86-64, NEON on Arm64. Single thread for now.

## kernels
- `naive` : textbook i-j-k loop
- `ikj` : loops reordered so memory is read in order
- `blocked` : tiling
- `packed` : tiles copied into contiguous buffers, 4x4 scalar micro kernel
- `avx2` / `neon` : 6x16 and 8x12 micro kernels

## results
Measured on a shared 1 vCPU cloud VM (Intel Xeon @ 2.60GHz), GCC 13.3, -O3, one thread.
Full details in `results/sandbox/`. Block sizes are not tuned.

GEMM, 512x512

| kernel | GFLOP/s | vs naive | vs naive, auto-vectorisation off |
|---|---|---|---|
| naive | 1.65 | 1x | 1x |
| ikj | 12.4 | 7.5x | 2.0x |
| blocked | 13.7 | 8.3x | 2.0x |
| packed | 20.2 | 12x | not run |
| avx2 | 52.0 | 31x | not run |
| OpenBLAS | 112.8 | 68x | - |

![gflops by size](results/sandbox/gemm_O3.png)

GEMV (GFLOP/s)

| n | scalar | avx2 |
|---|---|---|
| 1024 | 1.70 | 15.5 |
| 4096 | 1.53 | 4.40 |

## build and test
    cmake -S . -B build
    cmake --build build -j
    ctest --test-dir build

Tests compare every GEMM kernel against a double precision reference, including odd sizes.

## benchmarks
    bash scripts/run_all_benchmarks.sh -DUSE_OPENBLAS=ON
    bash scripts/run_perf.sh 1024

## limits
- NEON code is only tested under QEMU emulation, no Arm timings yet
- no perf counter / cache miss data yet
- MC, KC, NC are fixed in the code
- pack buffers are allocated on every call

## next (v2)
- [ ] run benchmarks on own hardware and real Arm hardware
- [ ] perf / cachegrind tables, tune block sizes
- [ ] OpenMP multithreading, check scaling and false sharing
- [ ] int8 path (SDOT on Arm, AVX2 / VNNI on x86) with accuracy check
- [ ] plug into microGPT, compare tokens/s with PyTorch CPU
- [ ] compare with KleidiAI and MKL

## later (v3)
FFT, OpenCL through PoCL, a small hand written assembly kernel, SVE.
