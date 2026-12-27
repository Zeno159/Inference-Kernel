// built with -mavx2 -mfma, don't call without checking the cpu first
#include <immintrin.h>
#include "micro_kernel.hpp"

namespace kernels {
namespace {

// 6x16 tile. 6 rows x 2 ymm = 12 registers for the answer, +2 for B, +1 for A
void kernel_6x16(std::size_t kc, const float* pa, const float* pb, float* c, std::size_t ldc) {
    __m256 acc[6][2];
    for (int i = 0; i < 6; i++) acc[i][0] = acc[i][1] = _mm256_setzero_ps();

    for (std::size_t p = 0; p < kc; p++) {
        __m256 b0 = _mm256_loadu_ps(pb);
        __m256 b1 = _mm256_loadu_ps(pb + 8);
        for (int i = 0; i < 6; i++) {
            __m256 av = _mm256_broadcast_ss(pa + i);
            acc[i][0] = _mm256_fmadd_ps(av, b0, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(av, b1, acc[i][1]);
        }
        pa += 6;
        pb += 16;
    }

    for (int i = 0; i < 6; i++) {
        float* row = c + i * ldc;
        _mm256_storeu_ps(row, _mm256_add_ps(_mm256_loadu_ps(row), acc[i][0]));
        _mm256_storeu_ps(row + 8, _mm256_add_ps(_mm256_loadu_ps(row + 8), acc[i][1]));
    }
}

}  // namespace

void gemm_tile_simd(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    gemm_with_kernel(m, k, n, a, b, c, 6, 16, kernel_6x16);
}

// one dot product per row, 4 sums so the fma units stay busy
void gemv_tile_simd(std::size_t m, std::size_t n, const float* a, const float* x, float* y) {
    for (std::size_t i = 0; i < m; i++) {
        const float* row = a + i * n;
        __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        std::size_t j = 0;
        for (; j + 32 <= n; j += 32)
            for (int u = 0; u < 4; u++) s[u] = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 8 * u), _mm256_loadu_ps(x + j + 8 * u), s[u]);

        float tmp[8];
        _mm256_storeu_ps(tmp, _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
        float total = 0.0f;
        for (int t = 0; t < 8; t++) total += tmp[t];
        for (; j < n; j++) total += row[j] * x[j];   // leftover
        y[i] = total;
    }
}

}
