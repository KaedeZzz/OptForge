#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace optforge::cuda {

__device__ inline double warp_reduce_sum(double val) {
        for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
        }
        return val;
}

__global__ void sum_squares_kernel(
    const float* __restrict__ grad,
    std::size_t n,
    double* __restrict__ out_sum
) {
    __shared__ double warp_sums[8];

    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double val = 0.0;
    if (i < n) {
        const double g = static_cast<double>(grad[i]);
        val = g * g;
    }

    val = warp_reduce_sum(val);

    const int lane = threadIdx.x & 31; 
    const int warp_id = threadIdx.x >> 5; 

    if (lane == 0) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        double block_sum = (lane < 8) ? warp_sums[lane] : 0.0;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) { atomicAdd(out_sum, block_sum); }
    }
}

__global__ void adam_step_kernel(
    float* __restrict__ x,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    std::size_t n,
    float beta1,
    float beta2,
    float step_size,
    float inv_v_corr,
    float epsilon
) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        m[i] = beta1 * m[i] + (1.0f - beta1) * grad[i];
        v[i] = beta2 * v[i] + (1.0f - beta2) * grad[i] * grad[i];
        x[i] -= step_size * m[i] / (sqrtf(v[i] * inv_v_corr) + epsilon);
    }

}

} // namespace optforge::cuda