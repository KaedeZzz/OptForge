#pragma once

#include <optforge/simd_kernels.hpp>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <omp.h>

namespace optforge {

struct CpuScalarBackend {
    static constexpr const char* name = "CPU Scalar (1T)";
    static constexpr bool is_parallel = false;

    template <std::floating_point Real>
    static double l2_norm(const Real* grad, std::size_t n) noexcept {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(grad[i]);
            sum += g * g;
        }
        return std::sqrt(sum);
    }

    template <std::floating_point Real>
    static void adam_step(
        Real* x, const Real* grad, Real* m, Real* v, std::size_t n,
        Real beta1, Real beta2, Real step_size, Real inv_v_corr, Real epsilon
    ) noexcept {
        const Real one_minus_b1 = Real{1} - beta1;
        const Real one_minus_b2 = Real{1} - beta2;
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = beta2 * v[i] + one_minus_b2 * grad[i] * grad[i];
            m[i] = beta1 * m[i] + one_minus_b1 * grad[i];
            x[i] -= step_size * m[i] / (std::sqrt(v[i] * inv_v_corr) + epsilon);
        }
    }
};

struct CpuOpenMpBackend {
    static constexpr const char* name = "CPU OpenMP";
    static constexpr bool is_parallel = true;

    template <std::floating_point Real>
    static double l2_norm(const Real* grad, std::size_t n) noexcept {
        double sum = 0.0;
        #pragma omp parallel for reduction(+:sum)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            const double g = static_cast<double>(grad[i]);
            sum += g * g;
        }
        return std::sqrt(sum);
    }

    template <std::floating_point Real>
    static void adam_step(
        Real* x, const Real* grad, Real* m, Real* v, std::size_t n,
        Real beta1, Real beta2, Real step_size, Real inv_v_corr, Real epsilon
    ) noexcept {
        const Real one_minus_b1 = Real{1} - beta1;
        const Real one_minus_b2 = Real{1} - beta2;
        #pragma omp parallel for
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
            v[i] = beta2 * v[i] + one_minus_b2 * grad[i] * grad[i];
            m[i] = beta1 * m[i] + one_minus_b1 * grad[i];
            x[i] -= step_size * m[i] / (std::sqrt(v[i] * inv_v_corr) + epsilon);
        }
    }
};

struct CpuAvx2Backend {
    static constexpr const char* name = "CPU OpenMP + AVX2";
    static constexpr bool is_parallel = true;

    template <std::floating_point Real>
    static double l2_norm(const Real* grad, std::size_t n) noexcept {
        return CpuOpenMpBackend::l2_norm(grad, n);
    }

    template <std::floating_point Real>
    static void adam_step(
        Real* x, const Real* grad, Real* m, Real* v, std::size_t n,
        Real beta1, Real beta2, Real step_size, Real inv_v_corr, Real epsilon
    ) noexcept {
        if constexpr (std::same_as<Real, float>) {
            detail::adam_step_avx2(
                x, grad, m, v, n, beta1, beta2, step_size, inv_v_corr, epsilon
            );
        } else {
            CpuOpenMpBackend::adam_step(
                x, grad, m, v, n, beta1, beta2, step_size, inv_v_corr, epsilon
            );
        }
    }
};

} // namespace optforge
