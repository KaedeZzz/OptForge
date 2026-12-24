#include <optforge/cuda/adam_solver_cuda.cuh>
#include <optforge/cuda/tv_denoising_cuda.cuh>
#include <optforge/host_buffer.hpp>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>

namespace {

bool check(bool passed, const char* msg) {
    if (!passed) {
        std::cerr << msg << '\n';
    }
    return passed;
}

float cpu_tv_edge_grad(float center, float neighbor, float eps_sq) {
    const float diff = center - neighbor;
    return diff / std::sqrt(diff * diff + eps_sq);
}

void cpu_tv_gradient(
    const float* x,
    const float* noisy,
    float* grad,
    int height,
    int width,
    float lambda,
    float eps_sq
) {
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const int idx = r * width + c;
            const float center = x[idx];
            float tv_sum = 0.0f;
            if (c > 0) tv_sum += cpu_tv_edge_grad(center, x[idx - 1], eps_sq);
            if (c + 1 < width) tv_sum += cpu_tv_edge_grad(center, x[idx + 1], eps_sq);
            if (r > 0) tv_sum += cpu_tv_edge_grad(center, x[(r - 1) * width + c], eps_sq);
            if (r + 1 < height) tv_sum += cpu_tv_edge_grad(center, x[(r + 1) * width + c], eps_sq);
            grad[idx] = (center - noisy[idx]) + lambda * tv_sum;
        }
    }
}

bool test_gradient_matches_cpu() {
    // Non-multiples of 16 test partial edge blocks, corners, and borders
    constexpr int height = 65;
    constexpr int width = 49;
    constexpr std::size_t n = static_cast<std::size_t>(height) * width;
    constexpr float lambda = 0.2f;
    constexpr float eps = 1e-3f;

    optforge::HostBuffer<float> h_x(n);
    optforge::HostBuffer<float> h_noisy(n);
    optforge::HostBuffer<float> h_grad_cpu(n);
    optforge::HostBuffer<float> h_grad_gpu(n);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < n; ++i) {
        h_x.data()[i] = dist(rng);
        h_noisy.data()[i] = dist(rng);
    }

    cpu_tv_gradient(h_x.data(), h_noisy.data(), h_grad_cpu.data(), height, width, lambda, eps * eps);

    optforge::cuda::DeviceBuffer<float> d_x(n);
    optforge::cuda::DeviceBuffer<float> d_noisy(n);
    optforge::cuda::DeviceBuffer<float> d_grad(n);
    d_x.copy_from_host(h_x.span());
    d_noisy.copy_from_host(h_noisy.span());

    optforge::cuda::CudaTvDenoisingObjective obj(d_noisy, height, width, lambda, eps);
    obj.gradient(d_x.data(), d_grad.data(), n);
    optforge::cuda::cuda_check(cudaDeviceSynchronize(), "tv grad sync");
    d_grad.copy_to_host(h_grad_gpu.span());

    for (std::size_t i = 0; i < n; ++i) {
        if (!check(std::abs(h_grad_gpu.data()[i] - h_grad_cpu.data()[i]) <= 1e-5f,
                   "GPU TV denoising gradient mismatch against CPU")) {
            return false;
        }
    }
    return true;
}

bool test_denoising_reduces_mse() {
    constexpr int height = 128;
    constexpr int width = 128;
    constexpr std::size_t n = static_cast<std::size_t>(height) * width;

    optforge::HostBuffer<float> h_clean(n);
    optforge::HostBuffer<float> h_noisy(n);

    std::mt19937 rng(123);
    std::normal_distribution<float> noise(0.0f, 0.15f);
    double noisy_mse = 0.0;
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const float dx = static_cast<float>(c - width / 2);
            const float dy = static_cast<float>(r - height / 2);
            const float clean = (dx * dx + dy * dy < 36.0f * 36.0f) ? 0.85f : 0.15f;
            const float noisy = clean + noise(rng);
            h_clean.data()[r * width + c] = clean;
            h_noisy.data()[r * width + c] = noisy;
            const double diff = static_cast<double>(noisy - clean);
            noisy_mse += diff * diff;
        }
    }
    noisy_mse /= static_cast<double>(n);

    optforge::cuda::DeviceBuffer<float> d_noisy(n);
    optforge::cuda::DeviceBuffer<float> d_x(n);
    d_noisy.copy_from_host(h_noisy.span());
    d_x.copy_from_host(h_noisy.span());

    optforge::cuda::CudaTvDenoisingObjective obj(d_noisy, height, width, 0.15f, 1e-3f);
    optforge::AdamSolverOptions<float> opts;
    opts.learning_rate = 0.02f;
    opts.max_iterations = 100;
    opts.gradient_tolerance = 1e-4f;

    optforge::cuda::CudaAdamSolver solver(opts);
    const auto res = solver.solve(obj, d_x);
    if (!check(res.stop_reason != optforge::StopReason::NonFinite,
               "TV denoising produced non-finite gradient")) {
        return false;
    }

    optforge::HostBuffer<float> h_denoised(n);
    d_x.copy_to_host(h_denoised.span());

    double denoised_mse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diff = static_cast<double>(h_denoised.data()[i] - h_clean.data()[i]);
        denoised_mse += diff * diff;
    }
    denoised_mse /= static_cast<double>(n);

    // Denoised image should cut MSE by at least 5x on this piecewise-constant circle
    return check(denoised_mse < noisy_mse * 0.2,
                 "TV denoising did not significantly reduce MSE");
}

} // namespace

int main() {
    if (!test_gradient_matches_cpu() || !test_denoising_reduces_mse()) {
        return 1;
    }
    return 0;
}
