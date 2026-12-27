#pragma once
#include <cmath>
#include <random>
#include <vector>

inline std::vector<float> random_vec(std::size_t size, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(size);
    for (auto& x : v) x = dist(gen);
    return v;
}
