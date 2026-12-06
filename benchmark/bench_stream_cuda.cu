#include <optforge/cuda/device_buffer.hpp>
#include <optforge/host_buffer.hpp>

#include <algorithm>
#include <cstddef>
#include <iostream>

__global__ void stream_triad_kernel(
    const float* a,
    const float* b,
    float* c,
    float scalar,
    std::size_t n
) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + scalar * b[i];
    }
}

int main() {
    constexpr std::size_t n = 32'000'000;
    constexpr int warmup_runs = 5;
    constexpr int timed_runs = 20;
    constexpr float scalar = 3.0f;

    optforge::HostBuffer<float> h_a(n);
    optforge::HostBuffer<float> h_b(n);
    optforge::HostBuffer<float> h_c(n);
    std::fill_n(h_a.data(), n, 1.0f);
    std::fill_n(h_b.data(), n, 2.0f);

    optforge::cuda::DeviceBuffer<float> d_a(n);
    optforge::cuda::DeviceBuffer<float> d_b(n);
    optforge::cuda::DeviceBuffer<float> d_c(n);
    d_a.copy_from_host(h_a.span());
    d_b.copy_from_host(h_b.span());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);

    auto launch = [&]() {
        stream_triad_kernel<<<blocks, threads>>>(d_a.data(), d_b.data(), d_c.data(), scalar, n);
    };

    // 热身
    for (int r = 0; r < warmup_runs; ++r) {
        launch();
    }
    optforge::cuda::cuda_check(cudaDeviceSynchronize(), "Warmup sync failed");

    // GPU 硬件事件计时
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    optforge::cuda::cuda_check(cudaEventCreate(&start_event), "cudaEventCreate start");
    optforge::cuda::cuda_check(cudaEventCreate(&stop_event), "cudaEventCreate stop");

    float best_ms = 1e9f;
    for (int r = 0; r < timed_runs; ++r) {
        optforge::cuda::cuda_check(cudaEventRecord(start_event), "cudaEventRecord start");
        launch();
        optforge::cuda::cuda_check(cudaEventRecord(stop_event), "cudaEventRecord stop");
        optforge::cuda::cuda_check(cudaEventSynchronize(stop_event), "cudaEventSynchronize");

        float ms = 0.0f;
        optforge::cuda::cuda_check(cudaEventElapsedTime(&ms, start_event, stop_event), "Elapsed");
        if (ms < best_ms) {
            best_ms = ms;
        }
    }

    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);

    d_c.copy_to_host(h_c.span());

    const double total_bytes = 3.0 * static_cast<double>(n) * sizeof(float);
    const double bandwidth_gb_s = (total_bytes / (static_cast<double>(best_ms) * 1e-3)) / 1e9;

    std::cout << "RTX 4080 SUPER CUDA STREAM Triad\n";
    std::cout << "N = " << n << " (" << (total_bytes / 1e6) << " MB/iter)\n";
    std::cout << "Best time: " << best_ms << " ms\n";
    std::cout << "Effective bandwidth (GPU): " << bandwidth_gb_s << " GB/s\n";
    std::cout << "Checksum c[0] = " << h_c.data()[0] << "\n";
    return 0;
}