#include <gtest/gtest.h>
#include "helpers.hpp"
#include "kernels/cpu_features.hpp"
#include "kernels/gemm.hpp"

using Fn = void (*)(std::size_t, std::size_t, std::size_t, const float*, const float*, float*);

// reference in double. error is compared with |A|*|B| so that cancellation doesn't cause false fails
static void check(Fn fn, std::size_t m, std::size_t k, std::size_t n) {
    auto a = random_vec(m * k, 1), b = random_vec(k * n, 2);
    std::vector<float> c(m * n, 123.0f);   // junk, kernel must overwrite it
    fn(m, k, n, a.data(), b.data(), c.data());

    for (std::size_t i = 0; i < m; i++) {
        for (std::size_t j = 0; j < n; j++) {
            double ref = 0, mag = 0;
            for (std::size_t p = 0; p < k; p++) {
                double t = double(a[i * k + p]) * b[p * n + j];
                ref += t;
                mag += std::fabs(t);
            }
            ASSERT_NEAR(c[i * n + j], ref, 1e-4 * mag + 1e-6) << m << "x" << k << "x" << n;
        }
    }
}

static void check_all_sizes(Fn fn) {
    // {m, k, n}: tiny, primes, around tile and block edges, then big
    const std::size_t sizes[][3] = {{1,1,1}, {1,64,64}, {64,64,1}, {64,1,64}, {17,31,97}, {97,17,31}, {5,7,11}, {7,9,17}, {9,9,13}, {63,65,257}, {97,257,1025}, {512,512,512}, {1024,64,64}};
    for (auto& s : sizes) check(fn, s[0], s[1], s[2]);
}

TEST(Gemm, Naive) { check_all_sizes(kernels::gemm_naive); }
TEST(Gemm, Reordered) { check_all_sizes(kernels::gemm_reordered_ikj); }
TEST(Gemm, Blocked) { check_all_sizes(kernels::gemm_blocked); }
TEST(Gemm, Packed) { check_all_sizes(kernels::gemm_packed); }
TEST(Gemm, Simd) {
    if (!kernels::has_simd()) GTEST_SKIP();
    check_all_sizes(kernels::gemm_simd);
}

// A * identity = A, and zeros give zeros
TEST(Gemm, IdentityAndZero) {
    const std::size_t n = 33;
    auto a = random_vec(n * n, 3);
    std::vector<float> id(n * n, 0), zero(n * n, 0), c(n * n);
    for (std::size_t i = 0; i < n; i++) id[i * n + i] = 1;
    kernels::gemm(n, n, n, a.data(), id.data(), c.data());
    EXPECT_EQ(c, a);
    kernels::gemm(n, n, n, a.data(), zero.data(), c.data());
    EXPECT_EQ(c, zero);
}
