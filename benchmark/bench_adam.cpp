#include <optforge/adam_solver.hpp>
#include <optforge/host_buffer.hpp>

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <span>

namespace {

template <std::floating_point Real>
class LargeDiagonalQuadratic {
public:
    explicit LargeDiagonalQuadratic(std::size_t n) : coeff_(n) {
        auto c = coeff_.span();
        for (std::size_t i = 0; i < n; ++i) {
            c[i] = static_cast<Real>(1.0 + static_cast<double>(i % 16) * 0.125);
        }
    }

    Real value(std::span<const Real> x) const {
        const Real* c = coeff_.data();
        double sum = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double xi = static_cast<double>(x[i]);
            sum += 0.5 * static_cast<double>(c[i]) * xi * xi;
        }
        return static_cast<Real>(sum);
    }

    void gradient(std::span<const Real> x, std::span<Real> grad) const {
        const Real* c = coeff_.data();
        const Real* x_ptr = x.data();
        Real* g_ptr = grad.data();
        const std::size_t n = x.size();
        #pragma omp parallel for
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            g_ptr[i] = c[i] * x_ptr[i];
        }
    }

private:
    optforge::HostBuffer<Real> coeff_;
};

void run_benchmark(std::size_t n, std::size_t iters) {
    LargeDiagonalQuadratic<float> objective(n);
    optforge::HostBuffer<float> x(n);

    auto reset_x = [&]() {
        float* x_ptr = x.data();
        for (std::size_t i = 0; i < n; ++i) {
            x_ptr[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f + 1.0f;
        }
    };

    optforge::AdamSolverOptions<float> options;
    options.learning_rate = 1e-2f;
    options.gradient_tolerance = 0.0f; // Force exact iteration count
    options.max_iterations = iters;

    optforge::AdamSolver<float> timed_solver(options);
    // Warmup: allocate workspace and fault memory pages
    reset_x();
    timed_solver.solve(objective, x.span());

    constexpr int repeats = 3;
    double best_seconds = 1e9;
    float checksum = 0.0f;
    for (int r = 0; r < repeats; ++r) {
        reset_x();
        const auto start = std::chrono::steady_clock::now();
        const auto result = timed_solver.solve(objective, x.span());
        const auto end = std::chrono::steady_clock::now();

        const double seconds = std::chrono::duration<double>(end - start).count();
        if (seconds < best_seconds) {
            best_seconds = seconds;
            checksum = x.data()[0] + static_cast<float>(result.final_gradient_norm * 0.0);
        }
    }

    const double ms_per_iter = (best_seconds / static_cast<double>(iters)) * 1e3;
    // Working set: coeff, x, grad, m, v (5 buffers of float)
    const double working_set_mb = (5.0 * static_cast<double>(n) * sizeof(float)) / 1e6;
    // Algorithmic minimum DRAM traffic per iteration (separate gradient + Adam):
    //   gradient: read coeff, read x, write grad = 3 floats
    //   adam:     read grad, read/write m, read/write v, read/write x = 7 floats
    // Total = 10 floats = 40 bytes/elem
    const double logical_bytes_per_iter = 10.0 * static_cast<double>(n) * sizeof(float);
    const double effective_bw_gb_s =
        (logical_bytes_per_iter * static_cast<double>(iters) / best_seconds) / 1e9;

    std::cout << std::setw(10) << n
              << std::setw(14) << std::fixed << std::setprecision(1) << working_set_mb
              << std::setw(14) << std::setprecision(3) << ms_per_iter
              << std::setw(16) << std::setprecision(2) << effective_bw_gb_s
              << std::setw(14) << std::setprecision(5) << checksum << '\n';
}

} // namespace

int main() {
    std::cout << "AdamSolver<float> CPU OpenMP (" << omp_get_max_threads()
              << " threads, DiagonalQuadratic)\n";
    std::cout << std::setw(10) << "N"
              << std::setw(14) << "WorkSet(MB)"
              << std::setw(14) << "ms/iter"
              << std::setw(16) << "EffBW(GB/s)"
              << std::setw(14) << "x[0]\n";
    std::cout << std::string(68, '-') << '\n';

    run_benchmark(100'000, 200);
    run_benchmark(1'000'000, 40);
    run_benchmark(8'000'000, 10);
    return 0;
}
