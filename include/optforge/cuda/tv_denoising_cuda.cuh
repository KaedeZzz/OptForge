#pragma once

#include <optforge/cuda/device_buffer.hpp>

#include <cuda_runtime.h>
#include <cstddef>

namespace optforge::cuda {

__device__ inline float tv_edge_grad(float center, float neighbor, float eps_sq) {
    const float diff = center - neighbor;
    return diff * rsqrtf(diff * diff + eps_sq);
}

__global__ void tv_denoise_grad_kernel(
    const float* __restrict__ x,
    const float* __restrict__ noisy,
    float* __restrict__ grad,
    int height,
    int width,
    float lambda,
    float eps_sq
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < 0 || col >= width) {
        return;
    }
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < 0 || row >= height) {
        return;
    }
    float center = x[row * width + col];
    float tv_sum = 0;
    if (col > 0) {
        tv_sum += tv_edge_grad(center, x[row * width + col - 1], eps_sq);
    }
    if (col + 1 < width) {
        tv_sum += tv_edge_grad(center, x[row * width + col + 1], eps_sq);
    }
    if (row > 0) {
        tv_sum += tv_edge_grad(center, x[(row - 1) * width + col], eps_sq);
    }
    if (row + 1 < height) {
        tv_sum += tv_edge_grad(center, x[(row + 1) * width + col], eps_sq);
    }
    grad[row * width + col] = (center - noisy[row * width + col]) + lambda * tv_sum;
}

class CudaTvDenoisingObjective {
public:
    CudaTvDenoisingObjective(
        const DeviceBuffer<float>& d_noisy,
        int height,
        int width,
        float lambda = 0.15f,
        float eps = 1e-3f
    )
        : d_noisy_(d_noisy.data()),
          height_(height),
          width_(width),
          lambda_(lambda),
          eps_sq_(eps * eps) {}

    void gradient(const float* d_x, float* d_grad, std::size_t) const {
        const dim3 threads(16, 16);
        const dim3 blocks((width_ + 15) / 16, (height_ + 15) / 16);
        tv_denoise_grad_kernel<<<blocks, threads>>>(
            d_x, d_noisy_, d_grad, height_, width_, lambda_, eps_sq_
        );
    }

private:
    const float* d_noisy_;
    int height_;
    int width_;
    float lambda_;
    float eps_sq_;
};

} // namespace optforge::cuda