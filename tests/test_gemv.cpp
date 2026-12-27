#include <gtest/gtest.h>
#include "helpers.hpp"
#include "kernels/cpu_features.hpp"
#include "kernels/gemv.hpp"

TEST(Gemv, MatchesDouble) {
    for (std::size_t m : {1, 7, 97}) {
        for (std::size_t n : {1, 15, 16, 17, 31, 32, 33, 1025}) {
            auto a = random_vec(m * n, 4), x = random_vec(n, 5);
            std::vector<float> y1(m, 9), y2(m, 9);
            kernels::gemv_scalar(m, n, a.data(), x.data(), y1.data());
            kernels::gemv(m, n, a.data(), x.data(), y2.data());
            for (std::size_t i = 0; i < m; i++) {
                double ref = 0, mag = 0;
                for (std::size_t j = 0; j < n; j++) {
                    double t = double(a[i * n + j]) * x[j];
                    ref += t;
                    mag += std::fabs(t);
                }
                ASSERT_NEAR(y1[i], ref, 1e-4 * mag + 1e-6);
                ASSERT_NEAR(y2[i], ref, 1e-4 * mag + 1e-6);
            }
        }
    }
}
