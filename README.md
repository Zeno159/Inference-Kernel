<div align="center">

# inference-kernels

**From a triple loop to SIMD, one optimisation at a time.**

From-scratch fp32 matrix multiplication (GEMM) and matrix-vector (GEMV) kernels in C++17 for x86-64 and Arm64.

[![CI](https://github.com/Zeno159/Inference-Kernel/actions/workflows/ci.yml/badge.svg)](https://github.com/Zeno159/Inference-Kernel/actions/workflows/ci.yml) ![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white) ![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%7C%20NEON-334155) ![Status](https://img.shields.io/badge/Status-v1-blue)

[Results](#results) · [Design](#design) · [Build](#build-and-test) · [Roadmap](#roadmap)

</div>

## Overview

Matrix multiplication dominates the compute cost of neural network inference. This project shows where CPU performance for it comes from, by building the same operation in successive stages (memory access order, tiling, packing and vector instructions) and measuring each one against OpenBLAS.

## Results

GEMM at 512×512, one thread, GCC 13.3, `-O3`:

| Kernel | GFLOP/s | vs naive | vs naive, auto-vectorisation off |
| :--- | ---: | ---: | ---: |
| `naive` | 1.65 | 1× | 1× |
| `ikj` | 12.4 | 7.5× | 2.0× |
| `blocked` | 13.7 | 8.3× | 2.0× |
| `packed` | 20.2 | 12× | not run |
| `avx2` | **52.0** | **31×** | not run |
| OpenBLAS (reference) | 112.8 | 68× | n/a |

![GEMM throughput by matrix size](results/sandbox/gemm_O3.png)

> **Measurement context:** a shared 1 vCPU cloud VM (Intel Xeon @ 2.60 GHz), not dedicated hardware. Times are the median of 11 timed runs after warm-up. Raw CSVs and machine details are in [`results/sandbox/`](results/sandbox/).

### What the numbers show

- **Loop order matters before any intrinsics.** With auto-vectorisation off, `ikj` is still 2.0× faster than `naive` at 512×512. With it on, the gap grows to 7.5×.
- **Naive degrades with size.** It falls from 1.65 GFLOP/s at 512 to 0.59 at 1024, while `ikj` holds about 12.
- **There is a clear gap to close.** The AVX2 kernel reaches about 46% of OpenBLAS at 512×512. This CPU also supports AVX-512, which these kernels do not use.

### GEMV

| n (square) | Scalar GFLOP/s | AVX2 GFLOP/s |
| ---: | ---: | ---: |
| 256 | 2.04 | 22.4 |
| 1,024 | 1.70 | 15.5 |
| 4,096 | 1.53 | 4.40 |

The SIMD advantage shrinks at large sizes. GEMV uses each matrix element once, so memory bandwidth is the likely limit; this has not yet been confirmed with hardware counters.

## Design

```mermaid
flowchart LR
    A[naive i-j-k] --> B[ikj reordering] --> C[blocked tiling] --> D[packed buffers + 4×4 kernel] --> E{SIMD micro-kernel}
    E --> F[AVX2 + FMA 6×16]
    E --> G[NEON 8×12]
```

| Kernel | Idea it isolates |
| :--- | :--- |
| `naive` | Textbook baseline; reads B with a stride of n |
| `ikj` | Contiguous inner loop for spatial locality |
| `blocked` | Reuse data while it is still in cache |
| `packed` | Copy tiles into contiguous buffers |
| `avx2` / `neon` | Register-sized micro-kernel using fused multiply-add |

The packed and SIMD versions share the same outer loops; only the micro-kernel changes. `kernels::gemm` uses SIMD when the CPU supports it and falls back to `packed` otherwise. SIMD flags apply only to the SIMD source file.

Matrices are row-major `float*`, matching PyTorch's default layout. See [design decisions](docs/design-decisions.md) for the alternatives considered.

## Correctness

- Every GEMM kernel is compared with a double-precision reference, using an error bound scaled by the magnitude of the terms.
- Sizes include 1×1, primes, shapes around tile and block edges, and large matrices.
- GEMV is checked on sizes on both sides of the vector width.
- CI builds with GCC and Clang, with and without AddressSanitizer and UndefinedBehaviorSanitizer.

## Build and test

Requires CMake 3.18+ and a C++17 compiler. GoogleTest is downloaded at configure time.

```bash
git clone https://github.com/Zeno159/Inference-Kernel.git
cd Inference-Kernel
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Benchmarks

```bash
./build/bench_gemm              # all kernels and sizes
./build/bench_gemm ikj 512      # one kernel, one size
bash scripts/run_all_benchmarks.sh -DUSE_OPENBLAS=ON
bash scripts/run_perf.sh 1024   # after the script above; needs hardware counters
```

The full benchmark script needs OpenBLAS for the comparison, and pins runs to CPU core 2, so edit that line on machines with fewer than three cores.

## Limitations

- Single-threaded, fp32 only.
- NEON code has been tested only under QEMU emulation; there are no Arm timings.
- No cache-miss or hardware-counter data yet.
- Block sizes are fixed and untuned.
- Packing buffers are allocated on every call, which penalises small matrices.

## Roadmap

Planned, not yet implemented:

- [ ] `perf` / cachegrind analysis and block-size tuning
- [ ] OpenMP multithreading, with scaling and false-sharing checks
- [ ] int8 path (SDOT on Arm, AVX2 / VNNI on x86) with accuracy checks
- [ ] Integration with [microGPT](https://github.com/Zeno159/Microgpt) and tokens/s comparison against PyTorch CPU
- [ ] Comparison with KleidiAI and MKL
- [ ] Later: FFT, OpenCL through PoCL, a hand-written assembly kernel, SVE

## Author

**Prajit Mandowara** · [GitHub](https://github.com/Zeno159)

---

<div align="center">
Change one thing. Measure it. Explain it.
</div>
