#include <algorithm>
#include <vector>
#include "kernels/gemm.hpp"
#include "micro_kernel.hpp"

namespace kernels {
namespace {

const std::size_t MC = 96, KC = 256, NC = 1024;

// copy a block of A into strips of mr rows. missing rows become 0
void pack_a(const float* a, std::size_t lda, std::size_t rows, std::size_t kc, std::size_t mr, float* out) {
    for (std::size_t r0 = 0; r0 < rows; r0 += mr)
        for (std::size_t p = 0; p < kc; p++)
            for (std::size_t r = 0; r < mr; r++) *out++ = (r0 + r < rows) ? a[(r0 + r) * lda + p] : 0.0f;
}

// same for B but strips of nr columns
void pack_b(const float* b, std::size_t ldb, std::size_t kc, std::size_t cols, std::size_t nr, float* out) {
    for (std::size_t c0 = 0; c0 < cols; c0 += nr)
        for (std::size_t p = 0; p < kc; p++)
            for (std::size_t j = 0; j < nr; j++) *out++ = (c0 + j < cols) ? b[p * ldb + c0 + j] : 0.0f;
}

// plain 4x4 kernel, no intrinsics
void kernel_4x4(std::size_t kc, const float* pa, const float* pb, float* c, std::size_t ldc) {
    float t[4][4] = {};
    for (std::size_t p = 0; p < kc; p++, pa += 4, pb += 4)
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) t[i][j] += pa[i] * pb[j];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) c[i * ldc + j] += t[i][j];
}

}  // namespace

// outer loops shared by packed and simd versions, only the micro kernel changes
void gemm_with_kernel(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c, std::size_t mr, std::size_t nr, MicroKernel kernel) {
    std::fill(c, c + m * n, 0.0f);

    // sizes rounded up because of the zero padding
    std::vector<float> abuf((MC + mr) * KC), bbuf((NC + nr) * KC), tile(mr * nr);

    for (std::size_t jc = 0; jc < n; jc += NC) {
        std::size_t nc = std::min(NC, n - jc);
        for (std::size_t pc = 0; pc < k; pc += KC) {
            std::size_t kc = std::min(KC, k - pc);
            pack_b(b + pc * n + jc, n, kc, nc, nr, bbuf.data());

            for (std::size_t ic = 0; ic < m; ic += MC) {
                std::size_t mc = std::min(MC, m - ic);
                pack_a(a + ic * k + pc, k, mc, kc, mr, abuf.data());

                for (std::size_t jr = 0; jr < nc; jr += nr) {
                    for (std::size_t ir = 0; ir < mc; ir += mr) {
                        const float* pa = abuf.data() + ir * kc;
                        const float* pb = bbuf.data() + jr * kc;
                        float* dst = c + (ic + ir) * n + jc + jr;

                        if (ir + mr <= mc && jr + nr <= nc) {
                            kernel(kc, pa, pb, dst, n);
                        } else {
                            // edge tile: compute in a temp and copy only the valid part
                            std::fill(tile.begin(), tile.end(), 0.0f);
                            kernel(kc, pa, pb, tile.data(), nr);
                            for (std::size_t i = 0; i < std::min(mr, mc - ir); i++)
                                for (std::size_t j = 0; j < std::min(nr, nc - jr); j++) dst[i * n + j] += tile[i * nr + j];
                        }
                    }
                }
            }
        }
    }
}

void gemm_packed(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    gemm_with_kernel(m, k, n, a, b, c, 4, 4, kernel_4x4);
}

}
