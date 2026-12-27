#include "kernels/gemm.hpp"

namespace kernels {

// basic 3 loops. reading b jumps n floats every time so cache is not happy
void gemm_naive(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p) sum += a[i * k + p] * b[p * n + j];
            c[i * n + j] = sum;
        }
    }
}

}
