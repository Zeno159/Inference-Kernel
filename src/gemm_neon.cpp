// arm64 version
#include <arm_neon.h>
#include "micro_kernel.hpp"

namespace kernels {
namespace {

// 8x12 tile: 24 registers for the answer, 3 for B, 2 for A
void kernel_8x12(std::size_t kc, const float* pa, const float* pb, float* c, std::size_t ldc) {
    float32x4_t acc[8][3];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 3; j++) acc[i][j] = vdupq_n_f32(0.0f);

    for (std::size_t p = 0; p < kc; p++) {
        float32x4_t a0 = vld1q_f32(pa), a1 = vld1q_f32(pa + 4);
        float32x4_t bv[3] = {vld1q_f32(pb), vld1q_f32(pb + 4), vld1q_f32(pb + 8)};
        for (int j = 0; j < 3; j++) {
            // laneq = multiply the whole B vector by one element of A
            acc[0][j] = vfmaq_laneq_f32(acc[0][j], bv[j], a0, 0);
            acc[1][j] = vfmaq_laneq_f32(acc[1][j], bv[j], a0, 1);
            acc[2][j] = vfmaq_laneq_f32(acc[2][j], bv[j], a0, 2);
            acc[3][j] = vfmaq_laneq_f32(acc[3][j], bv[j], a0, 3);
            acc[4][j] = vfmaq_laneq_f32(acc[4][j], bv[j], a1, 0);
            acc[5][j] = vfmaq_laneq_f32(acc[5][j], bv[j], a1, 1);
            acc[6][j] = vfmaq_laneq_f32(acc[6][j], bv[j], a1, 2);
            acc[7][j] = vfmaq_laneq_f32(acc[7][j], bv[j], a1, 3);
        }
        pa += 8;
        pb += 12;
    }

    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 3; j++) {
            float* dst = c + i * ldc + 4 * j;
            vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc[i][j]));
        }
}

}  // namespace

void gemm_tile_simd(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    gemm_with_kernel(m, k, n, a, b, c, 8, 12, kernel_8x12);
}

void gemv_tile_simd(std::size_t m, std::size_t n, const float* a, const float* x, float* y) {
    for (std::size_t i = 0; i < m; i++) {
        const float* row = a + i * n;
        float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
        std::size_t j = 0;
        for (; j + 16 <= n; j += 16)
            for (int u = 0; u < 4; u++) s[u] = vfmaq_f32(s[u], vld1q_f32(row + j + 4 * u), vld1q_f32(x + j + 4 * u));

        float total = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
        for (; j < n; j++) total += row[j] * x[j];
        y[i] = total;
    }
}

}
