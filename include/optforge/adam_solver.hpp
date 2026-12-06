#pragma once

#include <optforge/concepts.hpp>
#include <optforge/host_buffer.hpp>
#include <optforge/result.hpp>
#include <optforge/simd_kernels.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <omp.h>
#include <span>
#include <stdexcept>

namespace optforge {

template <std::floating_point Real>
struct AdamSolverOptions {
    Real learning_rate = static_cast<Real>(1e-3);
    std::size_t max_iterations = 1000;
    Real gradient_tolerance = static_cast<Real>(1e-6);
    Real beta1 = static_cast<Real>(0.9);
    Real beta2 = static_cast<Real>(0.999);
    Real epsilon = static_cast<Real>(1e-8);
};

template <std::floating_point Real>
class AdamSolver {
public:
    explicit AdamSolver(AdamSolverOptions<Real> options = {})
        : options_(options) {
        validate_options();
    }

    template <HostObjective<Real> Obj>
    OptimizeResult solve(const Obj& objective, std::span<Real> x) {
        if (x.empty()) {
            throw std::invalid_argument("Input must not be empty");
        }
        for (Real value : x) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Initial input must be finite");
            }
        }

        ensure_workspace(x.size());

        Real* grad = grad_.data();
        Real* m = m_.data();
        Real* v = v_.data();
        const std::size_t n = x.size();

        OptimizeResult result;
        Real beta1_pow = Real{1};
        Real beta2_pow = Real{1};

        while (true) {
            objective.gradient(x, grad_.span());

            double norm = 0.0;
            #pragma omp parallel for reduction(+:norm)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                const double g = static_cast<double>(grad[i]);
                norm += g * g;
            }
            norm = std::sqrt(norm);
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
            const Real inv_m_corr = Real{1} / (Real{1} - beta1_pow);
            const Real inv_v_corr = Real{1} / (Real{1} - beta2_pow);
            
            const Real step_size = options_.learning_rate * inv_m_corr;
            if constexpr (std::same_as<Real, float>) {
                detail::adam_step_avx2(
                    x.data(), grad, m, v, n,
                    options_.beta1, options_.beta2, step_size, inv_v_corr, options_.epsilon
                );
            } else {
                const Real one_minus_b1 = Real{1} - options_.beta1;
                const Real one_minus_b2 = Real{1} - options_.beta2;
                #pragma omp parallel for
                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                    v[i] = options_.beta2 * v[i] + one_minus_b2 * grad[i] * grad[i];
                    m[i] = options_.beta1 * m[i] + one_minus_b1 * grad[i];
                    x[i] -= step_size * m[i] / (std::sqrt(v[i] * inv_v_corr) + options_.epsilon);
                }
            }
            ++result.iterations;
        }
    }

private:
    void validate_options() const {
        if (!std::isfinite(options_.learning_rate) || options_.learning_rate <= Real{0}) {
            throw std::invalid_argument("Learning rate must be finite and positive");
        }
        if (!std::isfinite(options_.gradient_tolerance) || options_.gradient_tolerance < Real{0}) {
            throw std::invalid_argument("Gradient tolerance must be finite and non-negative");
        }
        if (!std::isfinite(options_.beta1) || options_.beta1 < Real{0} || options_.beta1 >= Real{1}) {
            throw std::invalid_argument("Beta1 must be finite and within [0, 1)");
        }
        if (!std::isfinite(options_.beta2) || options_.beta2 < Real{0} || options_.beta2 >= Real{1}) {
            throw std::invalid_argument("Beta2 must be finite and within [0, 1)");
        }
        if (!std::isfinite(options_.epsilon) || options_.epsilon <= Real{0}) {
            throw std::invalid_argument("Epsilon must be finite and positive");
        }
    }

    void ensure_workspace(std::size_t n) {
        if (grad_.size() != n) {
            grad_ = HostBuffer<Real>(n);
            m_ = HostBuffer<Real>(n);
            v_ = HostBuffer<Real>(n);
        } else {
            std::fill_n(m_.data(), n, Real{0});
            std::fill_n(v_.data(), n, Real{0});
        }
    }

    AdamSolverOptions<Real> options_;
    HostBuffer<Real> grad_;
    HostBuffer<Real> m_;
    HostBuffer<Real> v_;
};

} // namespace optforge