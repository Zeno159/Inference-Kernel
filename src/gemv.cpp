#include "kernels/cpu_features.hpp"
#include "kernels/gemv.hpp"
#include "micro_kernel.hpp"

namespace kernels {

void gemv_scalar(std::size_t m, std::size_t n, const float* a, const float* x, float* y) {
    for (std::size_t i = 0; i < m; i++) {
        float s = 0;
        for (std::size_t j = 0; j < n; j++) s += a[i * n + j] * x[j];
        y[i] = s;
    }
}

void gemv_simd(std::size_t m, std::size_t n, const float* a, const float* x, float* y) {
#if defined(HAVE_AVX2) || defined(HAVE_NEON)
    gemv_tile_simd(m, n, a, x, y);
#else
    gemv_scalar(m, n, a, x, y);
#endif
}

void gemv(std::size_t m, std::size_t n, const float* a, const float* x, float* y) {
    if (has_simd()) gemv_simd(m, n, a, x, y);
    else gemv_scalar(m, n, a, x, y);
}

}
