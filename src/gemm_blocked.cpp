#include <algorithm>
#include "kernels/gemm.hpp"

// block sizes. tune these per machine (cmake passes them in)
#ifndef BLOCK_I
#define BLOCK_I 64
#endif
#ifndef BLOCK_K
#define BLOCK_K 64
#endif
#ifndef BLOCK_J
#define BLOCK_J 256
#endif

namespace kernels {

/* same as ikj but in small pieces, so the part of B we are using
   stays in cache while we reuse it */
void gemm_blocked(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    std::fill(c, c + m * n, 0.0f);

    for (std::size_t ii = 0; ii < m; ii += BLOCK_I) {
        std::size_t i_end = std::min<std::size_t>(ii + BLOCK_I, m);
        for (std::size_t pp = 0; pp < k; pp += BLOCK_K) {
            std::size_t p_end = std::min<std::size_t>(pp + BLOCK_K, k);
            for (std::size_t jj = 0; jj < n; jj += BLOCK_J) {
                std::size_t j_end = std::min<std::size_t>(jj + BLOCK_J, n);

                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t p = pp; p < p_end; ++p) {
                        float v = a[i * k + p];
                        for (std::size_t j = jj; j < j_end; ++j) c[i * n + j] += v * b[p * n + j];
                    }
                }
            }
        }
    }
}

}
