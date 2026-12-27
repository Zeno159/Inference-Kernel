#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include "kernels/cpu_features.hpp"
#include "kernels/gemm.hpp"
#include "timing.hpp"
#ifdef HAVE_OPENBLAS
#include <cblas.h>
static void openblas(std::size_t m, std::size_t k, std::size_t n, const float* a, const float* b, float* c) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f, a, k, b, n, 0.0f, c, n);
}
#endif

using Fn = void (*)(std::size_t, std::size_t, std::size_t, const float*, const float*, float*);
struct Kernel { const char* name; Fn fn; };

// usage: bench_gemm [kernel] [size]   (no args = everything)
int main(int argc, char** argv) {
    std::vector<Kernel> list = {{"naive", kernels::gemm_naive}, {"ikj", kernels::gemm_reordered_ikj}, {"blocked", kernels::gemm_blocked}, {"packed", kernels::gemm_packed}};
    if (kernels::has_simd()) list.push_back({kernels::simd_name(), kernels::gemm_simd});
#ifdef HAVE_OPENBLAS
    list.push_back({"openblas", openblas});
#endif

    std::vector<std::vector<std::size_t>> shapes;
    for (std::size_t s : {64, 128, 256, 512, 1000, 1024, 2048}) shapes.push_back({s, s, s});
    shapes.push_back({1, 512, 512});
    if (argc > 2) {
        std::size_t s = std::stoul(argv[2]);
        shapes = {{s, s, s}};
    }

    std::time_t now = std::time(nullptr);
    char date[32];
    std::strftime(date, sizeof date, "%F", std::localtime(&now));
    std::printf("# date=%s compiler=%s flags=%s\n", date, __VERSION__, BUILD_FLAGS);
    std::printf("kernel,m,k,n,seconds,gflops,checksum\n");

    for (auto& s : shapes) {
        std::size_t m = s[0], k = s[1], n = s[2];
        std::vector<float> a(m * k, 0.5f), b(k * n, 0.25f), c(m * n);
        for (auto& kr : list) {
            if (argc > 1 && std::strcmp(argv[1], kr.name) != 0) continue;
            double t = median_seconds([&] { kr.fn(m, k, n, a.data(), b.data(), c.data()); });
            double sum = 0;
            for (float x : c) sum += x;   // stops the compiler removing the work
            std::printf("%s,%zu,%zu,%zu,%.9f,%.3f,%.1f\n", kr.name, m, k, n, t, 2.0 * m * n * k / t / 1e9, sum);
            std::fflush(stdout);
        }
    }
}
