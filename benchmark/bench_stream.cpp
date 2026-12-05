#include <optforge/host_buffer.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <omp.h>

int main() {
    constexpr std::size_t n = 16'000'000;
    constexpr int warmup_runs = 3;
    constexpr int timed_runs = 10;
    constexpr float scalar = 3.0f;

    optforge::HostBuffer<float> a(n);
    optforge::HostBuffer<float> b(n);
    optforge::HostBuffer<float> c(n);

    // 初始化数据
    std::fill_n(a.data(), n, 1.0f);
    std::fill_n(b.data(), n, 2.0f);

    auto run_triad = [&]() {
        const float* a_ptr = a.data();
        const float* b_ptr = b.data();
        float* c_ptr = c.data();
        #pragma omp parallel for
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            c_ptr[i] = a_ptr[i] + scalar * b_ptr[i];
        }
    };

    // Warmup
    for (int r = 0; r < warmup_runs; ++r) {
        run_triad();
    }

    // Timed
    double best_seconds = 1e9;
    for (int r = 0; r < timed_runs; ++r) {
        const auto start = std::chrono::steady_clock::now();
        run_triad();
        const auto end = std::chrono::steady_clock::now();

        const double seconds = std::chrono::duration<double>(end - start).count();
        if (seconds < best_seconds) {
            best_seconds = seconds;
        }
    }

    const double total_bytes = 3.0 * static_cast<double>(n) * sizeof(float);
    const double bandwidth_gb_s = (total_bytes / best_seconds) / 1e9;

    std::cout << "N = " << n << " (" << (total_bytes / 1e6) << " MB/iter)\n";
    std::cout << "Best time: " << (best_seconds * 1e3) << " ms\n";
    std::cout << "Effective bandwidth (" << omp_get_max_threads() << "threads): " << bandwidth_gb_s << " GB/s\n";
    std::cout << "Checksum c[0] = " << c.data()[0] << "\n";
    return 0;
}