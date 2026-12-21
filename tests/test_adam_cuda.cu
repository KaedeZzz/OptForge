#include <optforge/adam_solver.hpp>
#include <optforge/backends.hpp>
#include <optforge/cuda/adam_solver_cuda.cuh>
#include <optforge/host_buffer.hpp>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <span>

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

__global__ void fill_nan_kernel(float* grad) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        grad[0] = nanf("");
    }
}

struct CpuDiagQuad {
    const float* coeff;
    float value(std::span<const float>) const { return 0.0f; }
    void gradient(std::span<const float> x, std::span<float> grad) const {
        for (std::size_t i = 0; i < x.size(); ++i) {
            grad[i] = coeff[i] * x[i];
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

struct GpuNanObj {
    void gradient(const float*, float* d_grad, std::size_t) const {
        fill_nan_kernel<<<1, 1>>>(d_grad);
    }
};

bool check(bool passed, const char* msg) {
    if (!passed) {
        std::cerr << msg << '\n';
    }
    return passed;
}

bool test_sum_squares_reduction() {
    // Non-multiple of 256 exercises partial tail block and multiple warps
    constexpr std::size_t n = 10'007;
    optforge::HostBuffer<float> h_g(n);
    double expected = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float val = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.25f;
        h_g.data()[i] = val;
        expected += static_cast<double>(val) * static_cast<double>(val);
    }

    optforge::cuda::DeviceBuffer<float> d_g(n);
    d_g.copy_from_host(h_g.span());
    optforge::cuda::DeviceBuffer<double> d_sum(1);

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    optforge::cuda::sum_squares_kernel<<<blocks, threads>>>(d_g.data(), n, d_sum.data());

    double gpu_sum = 0.0;
    d_sum.copy_to_host(std::span<double>(&gpu_sum, 1));
    return check(std::abs(gpu_sum - expected) <= 1e-8 * expected + 1e-12,
                 "GPU sum_squares_kernel mismatch against CPU reference");
}

bool test_gpu_matches_cpu_adam() {
    constexpr std::size_t n = 4'099;
    optforge::HostBuffer<float> h_coeff(n);
    optforge::HostBuffer<float> h_x_cpu(n);
    optforge::HostBuffer<float> h_x_gpu(n);

    for (std::size_t i = 0; i < n; ++i) {
        h_coeff.data()[i] = 1.0f + static_cast<float>(i % 16) * 0.125f;
        const float init_x = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.3f + 0.5f;
        h_x_cpu.data()[i] = init_x;
        h_x_gpu.data()[i] = init_x;
    }

    optforge::AdamSolverOptions<float> options;
    options.learning_rate = 0.02f;
    options.max_iterations = 30;
    options.gradient_tolerance = 1e-5f;

    // CPU reference
    optforge::AdamSolver<float, optforge::CpuScalarBackend> cpu_solver(options);
    const auto cpu_res = cpu_solver.solve(CpuDiagQuad{h_coeff.data()}, h_x_cpu.span());

    // GPU run
    optforge::cuda::DeviceBuffer<float> d_coeff(n);
    optforge::cuda::DeviceBuffer<float> d_x(n);
    d_coeff.copy_from_host(h_coeff.span());
    d_x.copy_from_host(h_x_gpu.span());

    optforge::cuda::CudaAdamSolver gpu_solver(options);
    const auto gpu_res = gpu_solver.solve(GpuDiagQuad{d_coeff.data()}, d_x);
    d_x.copy_to_host(h_x_gpu.span());

    if (!check(gpu_res.iterations == cpu_res.iterations, "GPU/CPU iteration count mismatch") ||
        !check(gpu_res.stop_reason == cpu_res.stop_reason, "GPU/CPU stop_reason mismatch") ||
        !check(std::abs(gpu_res.final_gradient_norm - cpu_res.final_gradient_norm) <= 1e-4,
               "GPU/CPU final_gradient_norm mismatch")) {
        return false;
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (!check(std::abs(h_x_gpu.data()[i] - h_x_cpu.data()[i]) <= 1e-5f,
                   "GPU/CPU final x coordinate mismatch")) {
            return false;
        }
    }
    return true;
}

bool test_gpu_non_finite() {
    optforge::cuda::DeviceBuffer<float> d_x(16);
    optforge::cuda::CudaAdamSolver solver;
    const auto res = solver.solve(GpuNanObj{}, d_x);
    return check(res.stop_reason == optforge::StopReason::NonFinite && !res.converged(),
                 "GPU NaN gradient should return StopReason::NonFinite");
}

} // namespace

int main() {
    if (!test_sum_squares_reduction() || !test_gpu_matches_cpu_adam() || !test_gpu_non_finite()) {
        return 1;
    }
    return 0;
}
