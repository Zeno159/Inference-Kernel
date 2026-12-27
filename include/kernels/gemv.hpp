#pragma once
#include <cstddef>

namespace kernels {

// y = A * x, A is m x n row major
void gemv_scalar(std::size_t m, std::size_t n, const float* a, const float* x, float* y);
void gemv_simd(std::size_t m, std::size_t n, const float* a, const float* x, float* y);
void gemv(std::size_t m, std::size_t n, const float* a, const float* x, float* y);

}
