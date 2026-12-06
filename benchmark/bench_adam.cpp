#include <optforge/adam_solver.hpp>
#include <optforge/backends.hpp>
#include <optforge/host_buffer.hpp>

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <span>
#include <string>

namespace {

template <std::floating_point Real, bool ParallelGradient>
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
        if constexpr (ParallelGradient) {
            #pragma omp parallel for
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                g_ptr[i] = c[i] * x_ptr[i];
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                g_ptr[i] = c[i] * x_ptr[i];
            }
        }
    }

private:
    optforge::HostBuffer<Real> coeff_;
};

struct BenchMetrics {
    double ms_per_iter = 0.0;
    double eff_bw_gb_s = 0.0;
    float checksum = 0.0f;
};

template <typename Backend>
BenchMetrics run_backend(std::size_t n, std::size_t iters) {
    LargeDiagonalQuadratic<float, Backend::is_parallel> objective(n);
    optforge::HostBuffer<float> x(n);

    auto reset_x = [&]() {
        float* x_ptr = x.data();
        for (std::size_t i = 0; i < n; ++i) {
            x_ptr[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f + 1.0f;
        }
    };

    optforge::AdamSolverOptions<float> options;
    options.learning_rate = 1e-2f;
    options.gradient_tolerance = 0.0f;
    options.max_iterations = iters;

    optforge::AdamSolver<float, Backend> solver(options);

    // Warmup: allocate workspace and fault pages
    reset_x();
    solver.solve(objective, x.span());

    constexpr int repeats = 3;
    double best_seconds = 1e9;
    float checksum = 0.0f;
    for (int r = 0; r < repeats; ++r) {
        reset_x();
        const auto start = std::chrono::steady_clock::now();
        const auto result = solver.solve(objective, x.span());
        const auto end = std::chrono::steady_clock::now();

        const double seconds = std::chrono::duration<double>(end - start).count();
        if (seconds < best_seconds) {
            best_seconds = seconds;
            checksum = x.data()[0] + static_cast<float>(result.final_gradient_norm * 0.0);
        }
    }

    const double ms_per_iter = (best_seconds / static_cast<double>(iters)) * 1e3;
    const double logical_bytes_per_iter = 10.0 * static_cast<double>(n) * sizeof(float);
    const double eff_bw_gb_s =
        (logical_bytes_per_iter * static_cast<double>(iters) / best_seconds) / 1e9;

    return {ms_per_iter, eff_bw_gb_s, checksum};
}

void print_row(
    std::size_t n,
    const char* backend_name,
    const BenchMetrics& m,
    double baseline_ms
) {
    const double speedup = baseline_ms / m.ms_per_iter;
    std::cout << std::setw(10) << n
              << "  " << std::left << std::setw(20) << backend_name << std::right
              << std::setw(11) << std::fixed << std::setprecision(3) << m.ms_per_iter
              << std::setw(14) << std::setprecision(2) << m.eff_bw_gb_s
              << std::setw(10) << std::setprecision(2) << speedup << "x"
              << std::setw(12) << std::setprecision(5) << m.checksum << '\n';
}

void benchmark_size(std::size_t n, std::size_t iters) {
    const auto scalar = run_backend<optforge::CpuScalarBackend>(n, iters);
    const auto omp = run_backend<optforge::CpuOpenMpBackend>(n, iters);
    const auto avx2 = run_backend<optforge::CpuAvx2Backend>(n, iters);

    print_row(n, optforge::CpuScalarBackend::name, scalar, scalar.ms_per_iter);
    print_row(n, optforge::CpuOpenMpBackend::name, omp, scalar.ms_per_iter);
    print_row(n, optforge::CpuAvx2Backend::name, avx2, scalar.ms_per_iter);
    std::cout << std::string(80, '-') << '\n';
}

} // namespace

int main() {
    std::cout << "OptForge AdamSolver<float> CPU Backend Comparison ("
              << omp_get_max_threads() << " hardware threads)\n";
    std::cout << std::setw(10) << "N"
              << "  " << std::left << std::setw(20) << "Backend" << std::right
              << std::setw(11) << "ms/iter"
              << std::setw(14) << "EffBW(GB/s)"
              << std::setw(11) << "Speedup"
              << std::setw(12) << "x[0]\n";
    std::cout << std::string(80, '=') << '\n';

    benchmark_size(100'000, 200);
    benchmark_size(1'000'000, 40);
    benchmark_size(8'000'000, 10);
    return 0;
}
