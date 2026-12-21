#include <optforge/adam_solver.hpp>
#include <optforge/backends.hpp>
#include <optforge/cuda/adam_solver_cuda.cuh>
#include <optforge/host_buffer.hpp>

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <span>
#include <string>

namespace {

__global__ void diag_quad_grad_kernel(
    const float* __restrict__ coeff,
    const float* __restrict__ x,
    float* __restrict__ grad,
    std::size_t n
) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        grad[i] = coeff[i] * x[i];
    }
}

template <bool Parallel>
struct CpuDiagQuad {
    const float* coeff;
    float value(std::span<const float>) const { return 0.0f; }
    void gradient(std::span<const float> x, std::span<float> grad) const {
        const std::size_t n = x.size();
        const float* x_ptr = x.data();
        float* g_ptr = grad.data();
        if constexpr (Parallel) {
            #pragma omp parallel for
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                g_ptr[i] = coeff[i] * x_ptr[i];
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                g_ptr[i] = coeff[i] * x_ptr[i];
            }
        }
    }
};

struct GpuDiagQuad {
    const float* d_coeff;
    void gradient(const float* d_x, float* d_grad, std::size_t n) const {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        diag_quad_grad_kernel<<<blocks, threads>>>(d_coeff, d_x, d_grad, n);
    }
};

struct BenchMetrics {
    double ms_per_iter = 0.0;
    double eff_bw_gb_s = 0.0;
    float checksum = 0.0f;
};

void fill_inputs(optforge::HostBuffer<float>& coeff, optforge::HostBuffer<float>& x) {
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) {
        coeff.data()[i] = 1.0f + static_cast<float>(i % 16) * 0.125f;
        x.data()[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f + 1.0f;
    }
}

template <typename Backend>
BenchMetrics run_cpu(std::size_t n, std::size_t iters) {
    optforge::HostBuffer<float> coeff(n);
    optforge::HostBuffer<float> x(n);
    fill_inputs(coeff, x);

    optforge::AdamSolverOptions<float> options;
    options.learning_rate = 1e-2f;
    options.gradient_tolerance = 0.0f;
    options.max_iterations = iters;

    optforge::AdamSolver<float, Backend> solver(options);
    CpuDiagQuad<Backend::is_parallel> objective{coeff.data()};

    // Warmup
    solver.solve(objective, x.span());

    constexpr int repeats = 3;
    double best_seconds = 1e9;
    float checksum = 0.0f;
    for (int r = 0; r < repeats; ++r) {
        fill_inputs(coeff, x);
        const auto start = std::chrono::steady_clock::now();
        solver.solve(objective, x.span());
        const auto end = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(end - start).count();
        if (sec < best_seconds) {
            best_seconds = sec;
            checksum = x.data()[0];
        }
    }

    const double ms_per_iter = (best_seconds / static_cast<double>(iters)) * 1e3;
    const double logical_bytes_per_iter = 10.0 * static_cast<double>(n) * sizeof(float);
    const double eff_bw = (logical_bytes_per_iter * static_cast<double>(iters) / best_seconds) / 1e9;
    return {ms_per_iter, eff_bw, checksum};
}

BenchMetrics run_gpu(std::size_t n, std::size_t iters) {
    optforge::HostBuffer<float> h_coeff(n);
    optforge::HostBuffer<float> h_x(n);
    fill_inputs(h_coeff, h_x);

    optforge::cuda::DeviceBuffer<float> d_coeff(n);
    optforge::cuda::DeviceBuffer<float> d_x(n);
    d_coeff.copy_from_host(h_coeff.span());
    d_x.copy_from_host(h_x.span());

    optforge::AdamSolverOptions<float> options;
    options.learning_rate = 1e-2f;
    options.gradient_tolerance = 0.0f;
    options.max_iterations = iters;

    optforge::cuda::CudaAdamSolver solver(options);
    GpuDiagQuad objective{d_coeff.data()};

    // Warmup
    solver.solve(objective, d_x);
    optforge::cuda::cuda_check(cudaDeviceSynchronize(), "Warmup sync");

    constexpr int repeats = 5;
    double best_seconds = 1e9;
    float checksum = 0.0f;
    for (int r = 0; r < repeats; ++r) {
        d_x.copy_from_host(h_x.span());
        optforge::cuda::cuda_check(cudaDeviceSynchronize(), "Pre-run sync");

        const auto start = std::chrono::steady_clock::now();
        solver.solve(objective, d_x);
        optforge::cuda::cuda_check(cudaDeviceSynchronize(), "Post-run sync");
        const auto end = std::chrono::steady_clock::now();

        const double sec = std::chrono::duration<double>(end - start).count();
        if (sec < best_seconds) {
            best_seconds = sec;
            optforge::cuda::cuda_check(
                cudaMemcpy(&checksum, d_x.data(), sizeof(float), cudaMemcpyDeviceToHost),
                "Checksum D2H"
            );
        }
    }

    const double ms_per_iter = (best_seconds / static_cast<double>(iters)) * 1e3;
    const double logical_bytes_per_iter = 10.0 * static_cast<double>(n) * sizeof(float);
    const double eff_bw = (logical_bytes_per_iter * static_cast<double>(iters) / best_seconds) / 1e9;
    return {ms_per_iter, eff_bw, checksum};
}

void print_row(std::size_t n, const char* name, const BenchMetrics& m, double baseline_ms) {
    const double speedup = baseline_ms / m.ms_per_iter;
    std::cout << std::setw(10) << n
              << "  " << std::left << std::setw(22) << name << std::right
              << std::setw(11) << std::fixed << std::setprecision(3) << m.ms_per_iter
              << std::setw(14) << std::setprecision(2) << m.eff_bw_gb_s
              << std::setw(10) << std::setprecision(2) << speedup << "x"
              << std::setw(12) << std::setprecision(5) << m.checksum << '\n';
}

void benchmark_size(std::size_t n, std::size_t iters) {
    const auto cpu_scalar = run_cpu<optforge::CpuScalarBackend>(n, iters);
    const auto cpu_omp = run_cpu<optforge::CpuOpenMpBackend>(n, iters);
    const auto gpu = run_gpu(n, iters);

    print_row(n, "CPU Scalar (1T)", cpu_scalar, cpu_scalar.ms_per_iter);
    print_row(n, "CPU OpenMP (20T)", cpu_omp, cpu_scalar.ms_per_iter);
    print_row(n, "RTX 4080 SUPER (CUDA)", gpu, cpu_scalar.ms_per_iter);
    std::cout << std::string(82, '-') << '\n';
}

} // namespace

int main() {
    std::cout << "OptForge Adam<float> Showdown: CPU vs RTX 4080 SUPER (CUDA)\n";
    std::cout << std::setw(10) << "N"
              << "  " << std::left << std::setw(22) << "Backend" << std::right
              << std::setw(11) << "ms/iter"
              << std::setw(14) << "EffBW(GB/s)"
              << std::setw(11) << "Speedup"
              << std::setw(12) << "x[0]\n";
    std::cout << std::string(82, '=') << '\n';

    benchmark_size(100'000, 100);
    benchmark_size(1'000'000, 40);
    benchmark_size(8'000'000, 20);
    benchmark_size(32'000'000, 10);
    return 0;
}
