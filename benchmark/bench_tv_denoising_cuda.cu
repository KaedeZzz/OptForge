#include <optforge/adam_solver.hpp>
#include <optforge/backends.hpp>
#include <optforge/cuda/adam_solver_cuda.cuh>
#include <optforge/cuda/tv_denoising_cuda.cuh>
#include <optforge/host_buffer.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <span>
#include <string>

namespace {

class CpuTvDenoisingObjective {
public:
    CpuTvDenoisingObjective(
        const float* noisy,
        int height,
        int width,
        float lambda = 0.15f,
        float eps = 1e-3f
    )
        : noisy_(noisy),
          height_(height),
          width_(width),
          lambda_(lambda),
          eps_sq_(eps * eps) {}

    float value(std::span<const float>) const { return 0.0f; }

    void gradient(std::span<const float> x, std::span<float> grad) const {
        const float* x_ptr = x.data();
        float* g_ptr = grad.data();
        #pragma omp parallel for
        for (int r = 0; r < height_; ++r) {
            const int row_off = r * width_;
            for (int c = 0; c < width_; ++c) {
                const int idx = row_off + c;
                const float center = x_ptr[idx];
                float tv_sum = 0.0f;
                if (c > 0) {
                    const float d = center - x_ptr[idx - 1];
                    tv_sum += d / std::sqrt(d * d + eps_sq_);
                }
                if (c + 1 < width_) {
                    const float d = center - x_ptr[idx + 1];
                    tv_sum += d / std::sqrt(d * d + eps_sq_);
                }
                if (r > 0) {
                    const float d = center - x_ptr[idx - width_];
                    tv_sum += d / std::sqrt(d * d + eps_sq_);
                }
                if (r + 1 < height_) {
                    const float d = center - x_ptr[idx + width_];
                    tv_sum += d / std::sqrt(d * d + eps_sq_);
                }
                g_ptr[idx] = (center - noisy_[idx]) + lambda_ * tv_sum;
            }
        }
    }

private:
    const float* noisy_;
    int height_;
    int width_;
    float lambda_;
    float eps_sq_;
};

void generate_scene(
    optforge::HostBuffer<float>& clean,
    optforge::HostBuffer<float>& noisy,
    int height,
    int width
) {
    std::mt19937 rng(2026);
    std::normal_distribution<float> noise(0.0f, 0.15f);
    for (int r = 0; r < height; ++r) {
        const float y = static_cast<float>(r) / static_cast<float>(height);
        for (int c = 0; c < width; ++c) {
            const float x = static_cast<float>(c) / static_cast<float>(width);
            float val = 0.2f + 0.15f * x; // Smooth background ramp
            // Sharp bright circle
            const float dx = x - 0.35f;
            const float dy = y - 0.45f;
            if (dx * dx + dy * dy < 0.18f * 0.18f) {
                val = 0.85f;
            }
            // Sharp dark square
            if (x > 0.58f && x < 0.86f && y > 0.25f && y < 0.72f) {
                val = 0.12f;
            }
            // Bright inner bar
            if (x > 0.65f && x < 0.79f && y > 0.40f && y < 0.57f) {
                val = 0.92f;
            }
            const std::size_t idx = static_cast<std::size_t>(r) * width + c;
            clean.data()[idx] = val;
            noisy.data()[idx] = std::clamp(val + noise(rng), 0.0f, 1.0f);
        }
    }
}

double compute_psnr(const optforge::HostBuffer<float>& ref, const optforge::HostBuffer<float>& img) {
    double mse = 0.0;
    const std::size_t n = ref.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(img.data()[i] - ref.data()[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(n);
    return 10.0 * std::log10(1.0 / std::max(mse, 1e-12));
}

void save_pgm(const std::string& path, const optforge::HostBuffer<float>& img, int height, int width) {
    std::ofstream out(path, std::ios::binary);
    out << "P5\n" << width << ' ' << height << "\n255\n";
    for (std::size_t i = 0; i < img.size(); ++i) {
        const float clamped = std::clamp(img.data()[i], 0.0f, 1.0f);
        const unsigned char byte = static_cast<unsigned char>(std::lround(clamped * 255.0f));
        out.put(static_cast<char>(byte));
    }
}

void benchmark_image_size(int height, int width, std::size_t iters, bool save_images) {
    const std::size_t n = static_cast<std::size_t>(height) * width;
    optforge::HostBuffer<float> h_clean(n);
    optforge::HostBuffer<float> h_noisy(n);
    generate_scene(h_clean, h_noisy, height, width);

    optforge::AdamSolverOptions<float> opts;
    opts.learning_rate = 0.02f;
    opts.max_iterations = iters;
    opts.gradient_tolerance = 0.0f;

    // 1. CPU OpenMP (20T)
    optforge::HostBuffer<float> h_x_cpu(n);
    std::copy_n(h_noisy.data(), n, h_x_cpu.data());
    CpuTvDenoisingObjective cpu_obj(h_noisy.data(), height, width);
    optforge::AdamSolver<float, optforge::CpuOpenMpBackend> cpu_solver(opts);

    cpu_solver.solve(cpu_obj, h_x_cpu.span()); // Warmup
    std::copy_n(h_noisy.data(), n, h_x_cpu.data());
    const auto cpu_t0 = std::chrono::steady_clock::now();
    cpu_solver.solve(cpu_obj, h_x_cpu.span());
    const auto cpu_t1 = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(cpu_t1 - cpu_t0).count();

    // 2. RTX 4080 SUPER (CUDA)
    optforge::cuda::DeviceBuffer<float> d_noisy(n);
    optforge::cuda::DeviceBuffer<float> d_x(n);
    d_noisy.copy_from_host(h_noisy.span());
    d_x.copy_from_host(h_noisy.span());

    optforge::cuda::CudaTvDenoisingObjective gpu_obj(d_noisy, height, width);
    optforge::cuda::CudaAdamSolver gpu_solver(opts);

    gpu_solver.solve(gpu_obj, d_x); // Warmup
    optforge::cuda::cuda_check(cudaDeviceSynchronize(), "Warmup sync");

    d_x.copy_from_host(h_noisy.span());
    optforge::cuda::cuda_check(cudaDeviceSynchronize(), "Pre-run sync");
    const auto gpu_t0 = std::chrono::steady_clock::now();
    gpu_solver.solve(gpu_obj, d_x);
    optforge::cuda::cuda_check(cudaDeviceSynchronize(), "Post-run sync");
    const auto gpu_t1 = std::chrono::steady_clock::now();
    const double gpu_ms = std::chrono::duration<double, std::milli>(gpu_t1 - gpu_t0).count();

    optforge::HostBuffer<float> h_x_gpu(n);
    d_x.copy_to_host(h_x_gpu.span());

    const double psnr_before = compute_psnr(h_clean, h_noisy);
    const double psnr_after = compute_psnr(h_clean, h_x_gpu);

    std::cout << std::setw(4) << width << "x" << std::left << std::setw(5) << height << std::right
              << std::setw(12) << std::fixed << std::setprecision(2) << cpu_ms
              << std::setw(12) << gpu_ms
              << std::setw(10) << (cpu_ms / gpu_ms) << "x"
              << std::setw(12) << std::setprecision(2) << psnr_before << " dB"
              << std::setw(11) << psnr_after << " dB\n";

    if (save_images) {
        save_pgm("build-release/tv_noisy.pgm", h_noisy, height, width);
        save_pgm("build-release/tv_denoised.pgm", h_x_gpu, height, width);
    }
}

} // namespace

int main() {
    std::cout << "OptForge 2D Smooth TV Image Denoising (" << omp_get_max_threads()
              << "T CPU OpenMP vs RTX 4080 SUPER CUDA, 100 Adam iters)\n";
    std::cout << std::left << std::setw(10) << "Image" << std::right
              << std::setw(12) << "CPU(ms)"
              << std::setw(12) << "GPU(ms)"
              << std::setw(11) << "Speedup"
              << std::setw(15) << "PSNR Before"
              << std::setw(14) << "PSNR After\n";
    std::cout << std::string(76, '=') << '\n';

    benchmark_image_size(512, 512, 100, true);
    benchmark_image_size(1024, 1024, 100, false);
    benchmark_image_size(2048, 2048, 100, false);

    std::cout << "\nSaved sample images: build-release/tv_noisy.pgm & build-release/tv_denoised.pgm\n";
    return 0;
}
