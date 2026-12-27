#pragma once
#include <cstddef>

namespace kernels {

// a micro kernel does one small tile: C += (packed A) * (packed B)
// ldc = length of one full row of C
using MicroKernel = void (*)(std::size_t kc, const float* pa, const float* pb, float* c, std::size_t ldc);

void gemm_with_kernel(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c, std::size_t mr, std::size_t nr, MicroKernel kernel);

#if defined(HAVE_AVX2) || defined(HAVE_NEON)
void gemm_tile_simd(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c);
void gemv_tile_simd(std::size_t m, std::size_t n, const float* a, const float* x, float* y);
#endif

}
