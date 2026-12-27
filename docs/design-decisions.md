# Design decisions

| Choice | Why | Alternative and why not (for now) |
|---|---|---|
| C++17 | Supported by GCC and Clang, enough for this project | C++20: nothing here needs it yet |
| CMake | Common, and can set flags per file for AVX2 and NEON later | Plain Makefile: more manual work across two architectures |
| Raw `float*` | Matches the BLAS style, no hidden cost | `std::vector` parameters: ties callers to one container |
| Row-major | The default layout in C++ and PyTorch | Column-major: classic BLAS/Fortran, would complicate microGPT integration |
| No stride (`lda`) arguments | Simpler to explain | BLAS-style strides: needed only to operate on submatrices through this API |
| Overwrite `C` | Easy to test | `C = alpha*A*B + beta*C`: full BLAS form, not needed here |
| Static library | Tests and benchmarks share one build of the kernels | Header-only: harder to give files their own ISA flags |
