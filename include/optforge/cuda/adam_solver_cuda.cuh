#pragma once

#include <optforge/adam_solver.hpp>
#include <optforge/cuda/adam_kernels.cuh>
#include <optforge/cuda/device_buffer.hpp>
#include <optforge/result.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace optforge::cuda {

// GPU-resident Adam solver for float.
// Objective must provide: void gradient(const float* d_x, float* d_grad, std::size_t n) const;
class CudaAdamSolver {
public:
    explicit CudaAdamSolver(AdamSolverOptions<float> options = {})
        : options_(options), d_norm_sq_(1) {
        validate_options();
    }

    template <typename DeviceObj>
    OptimizeResult solve(const DeviceObj& objective, DeviceBuffer<float>& d_x) {
        const std::size_t n = d_x.size();
        if (n == 0) {
            throw std::invalid_argument("Input must not be empty");
        }

        ensure_workspace(n);

        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);

        OptimizeResult result;
        float beta1_pow = 1.0f;
        float beta2_pow = 1.0f;

        while (true) {
            objective.gradient(d_x.data(), d_grad_.data(), n);

            // Compute squared L2 norm on GPU via Warp Shuffle + Shared Memory reduction
            cuda_check(cudaMemset(d_norm_sq_.data(), 0, sizeof(double)), "cudaMemset norm_sq");
            sum_squares_kernel<<<blocks, threads>>>(d_grad_.data(), n, d_norm_sq_.data());

            double norm_sq = 0.0;
            cuda_check(
                cudaMemcpy(&norm_sq, d_norm_sq_.data(), sizeof(double), cudaMemcpyDeviceToHost),
                "cudaMemcpy norm_sq D2H"
            );

            const double norm = std::sqrt(norm_sq);
            result.final_gradient_norm = norm;
            if (!std::isfinite(norm)) {
                result.stop_reason = StopReason::NonFinite;
                return result;
            }
            if (norm <= static_cast<double>(options_.gradient_tolerance)) {
                result.stop_reason = StopReason::GradientTolerance;
                return result;
            }
            if (result.iterations >= options_.max_iterations) {
                result.stop_reason = StopReason::MaxIterations;
                return result;
            }

            beta1_pow *= options_.beta1;
            beta2_pow *= options_.beta2;
            const float inv_m_corr = 1.0f / (1.0f - beta1_pow);
            const float inv_v_corr = 1.0f / (1.0f - beta2_pow);
            const float step_size = options_.learning_rate * inv_m_corr;

            adam_step_kernel<<<blocks, threads>>>(
                d_x.data(), d_grad_.data(), d_m_.data(), d_v_.data(), n,
                options_.beta1, options_.beta2, step_size, inv_v_corr, options_.epsilon
            );
            ++result.iterations;
        }
    }

private:
    void validate_options() const {
        if (!std::isfinite(options_.learning_rate) || options_.learning_rate <= 0.0f) {
            throw std::invalid_argument("Learning rate must be finite and positive");
        }
        if (!std::isfinite(options_.gradient_tolerance) || options_.gradient_tolerance < 0.0f) {
            throw std::invalid_argument("Gradient tolerance must be finite and non-negative");
        }
        if (!std::isfinite(options_.beta1) || options_.beta1 < 0.0f || options_.beta1 >= 1.0f) {
            throw std::invalid_argument("Beta1 must be finite and within [0, 1)");
        }
        if (!std::isfinite(options_.beta2) || options_.beta2 < 0.0f || options_.beta2 >= 1.0f) {
            throw std::invalid_argument("Beta2 must be finite and within [0, 1)");
        }
        if (!std::isfinite(options_.epsilon) || options_.epsilon <= 0.0f) {
            throw std::invalid_argument("Epsilon must be finite and positive");
        }
    }

    void ensure_workspace(std::size_t n) {
        if (d_grad_.size() != n) {
            d_grad_ = DeviceBuffer<float>(n);
            d_m_ = DeviceBuffer<float>(n);
            d_v_ = DeviceBuffer<float>(n);
        } else {
            const std::size_t bytes = n * sizeof(float);
            cuda_check(cudaMemset(d_m_.data(), 0, bytes), "cudaMemset m");
            cuda_check(cudaMemset(d_v_.data(), 0, bytes), "cudaMemset v");
        }
    }

    AdamSolverOptions<float> options_;
    DeviceBuffer<float> d_grad_;
    DeviceBuffer<float> d_m_;
    DeviceBuffer<float> d_v_;
    DeviceBuffer<double> d_norm_sq_;
};

} // namespace optforge::cuda
