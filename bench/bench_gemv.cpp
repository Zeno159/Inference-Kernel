#include <cstdio>
#include <vector>
#include "kernels/gemv.hpp"
#include "timing.hpp"

int main() {
    std::printf("# compiler=%s flags=%s\n", __VERSION__, BUILD_FLAGS);
    std::printf("kernel,n,gflops,checksum\n");
    for (std::size_t n : {64, 256, 1024, 4096, 8192}) {
        std::vector<float> a(n * n, 0.5f), x(n, 0.25f), y(n);
        double t1 = median_seconds([&] { kernels::gemv_scalar(n, n, a.data(), x.data(), y.data()); });
        std::printf("scalar,%zu,%.3f,%.1f\n", n, 2.0 * n * n / t1 / 1e9, y[n - 1]);
        double t2 = median_seconds([&] { kernels::gemv(n, n, a.data(), x.data(), y.data()); });
        std::printf("dispatch,%zu,%.3f,%.1f\n", n, 2.0 * n * n / t2 / 1e9, y[n - 1]);
    }
}
