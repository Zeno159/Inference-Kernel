#include "kernels/cpu_features.hpp"
#include "kernels/gemm.hpp"
#include "micro_kernel.hpp"

namespace kernels {

bool has_simd() {
#if defined(HAVE_AVX2)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif defined(HAVE_NEON)
    return true;   // every arm64 cpu we target has neon
#else
    return false;
#endif
}

const char* simd_name() {
#if defined(HAVE_AVX2)
    return "avx2";
#elif defined(HAVE_NEON)
    return "neon";
#else
    return "none";
#endif
}

void gemm_simd(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
#if defined(HAVE_AVX2) || defined(HAVE_NEON)
    gemm_tile_simd(m, k, n, a, b, c);
#else
    gemm_packed(m, k, n, a, b, c);
#endif
}

void gemm(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    if (has_simd()) gemm_simd(m, k, n, a, b, c);
    else gemm_packed(m, k, n, a, b, c);
}

}
