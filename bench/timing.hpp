#pragma once
#include <algorithm>
#include <chrono>
#include <vector>

// median time of one call, in seconds
template <class F>
double median_seconds(F f) {
    using clock = std::chrono::steady_clock;
    auto timed = [&](int reps) {
        auto t0 = clock::now();
        for (int r = 0; r < reps; r++) f();
        return std::chrono::duration<double>(clock::now() - t0).count();
    };
    timed(1);   // warm up
    int reps = 1;
    while (timed(reps) < 0.02) reps *= 2;   // small sizes are too quick to time once
    std::vector<double> v;
    for (int i = 0; i < 11; i++) v.push_back(timed(reps) / reps);
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
