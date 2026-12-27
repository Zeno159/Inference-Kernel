#include <algorithm>
#include "kernels/gemm.hpp"

namespace kernels {

// j and p swapped, so b and c are read one after the other
void gemm_reordered_ikj(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    std::fill(c, c + m * n, 0.0f);   // we do += below
    for (std::size_t i = 0; i < m; i++) {
        for (std::size_t p = 0; p < k; p++) {
            float a_ip = a[i * k + p];
            for (std::size_t j = 0; j < n; j++) c[i * n + j] += a_ip * b[p * n + j];
        }
    }
}

}
