#pragma once
#include <cstddef>

namespace kernels {

// C = A * B, floats, row major. A is m x k, B is k x n, C is m x n.
// C gets overwritten and should not overlap A or B.
void gemm_naive(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c);
void gemm_reordered_ikj(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c);
void gemm_blocked(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c);
void gemm_packed(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c);

// only call this if has_simd() is true
void gemm_simd(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c);

// picks simd if the cpu has it, else packed
void gemm(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c);

}
