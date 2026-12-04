#include <optforge/adam_solver.hpp>
#include <optforge/host_buffer.hpp>
#include <optforge/quadratic.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using optforge::AdamSolver;
using optforge::AdamSolverOptions;
using optforge::HostBuffer;
using optforge::StopReason;

bool check(bool passed, const char* message) {
    if (!passed) {
        std::cerr << message << '\n';
    }
    return passed;
}

template <std::floating_point Real>
struct SimpleQuadratic {
    Real value(std::span<const Real> x) const {
        Real sum = Real{0};
        for (Real v : x) {
            sum += static_cast<Real>(0.5) * v * v;
        }
        return sum;
    }

    void gradient(std::span<const Real> x, std::span<Real> grad) const {
        for (std::size_t i = 0; i < x.size(); ++i) {
            grad[i] = x[i];
        }
    }
};

struct NanGradientObjective {
    float value(std::span<const float>) const { return 0.0f; }

    void gradient(std::span<const float>, std::span<float> grad) const {
        grad[0] = std::numeric_limits<float>::quiet_NaN();
    }
};

bool test_double_exact_two_steps() {
    const optforge::QuadraticObjective objective;
    std::vector<double> x = {2.0, -2.0};
    AdamSolverOptions<double> options;
    options.learning_rate = 0.75;
    options.beta1 = 0.5;
    options.beta2 = 0.75;
    options.epsilon = 1.0;
    options.max_iterations = 2;

    AdamSolver<double> solver(options);
    const auto result = solver.solve(objective, x);

    const double expected = 1.5 - 1.25 / (std::sqrt(3.0) + 1.0);
    const double tol = 1e-12;
    return check(std::abs(x[0] - expected) <= tol && std::abs(x[1] + expected) <= tol,
                 "AdamSolver<double> two-step position mismatch") &&
           check(result.iterations == 2, "Expected 2 iterations") &&
           check(result.stop_reason == StopReason::MaxIterations, "Expected MaxIterations") &&
           check(!result.converged(), "Should not report converged");
}

bool test_float_convergence_and_reuse() {
    const SimpleQuadratic<float> objective;
    AdamSolverOptions<float> options;
    options.learning_rate = 0.1f;
    options.max_iterations = 500;
    options.gradient_tolerance = 1e-4f;

    AdamSolver<float> solver(options);

    HostBuffer<float> x1(4);
    auto s1 = x1.span();
    s1[0] = 2.0f;
    s1[1] = -3.0f;
    s1[2] = 1.5f;
    s1[3] = -0.5f;

    const auto r1 = solver.solve(objective, s1);
    if (!check(r1.converged() && r1.stop_reason == StopReason::GradientTolerance,
               "AdamSolver<float> should converge on SimpleQuadratic") ||
        !check(r1.final_gradient_norm <= 1e-4, "Final gradient norm should be within tolerance")) {
        return false;
    }

    // Reuse the exact same solver (zero reallocation) on the same initial point.
    HostBuffer<float> x2(4);
    auto s2 = x2.span();
    s2[0] = 2.0f;
    s2[1] = -3.0f;
    s2[2] = 1.5f;
    s2[3] = -0.5f;

    const auto r2 = solver.solve(objective, s2);
    return check(r2.converged() && r2.iterations == r1.iterations,
                 "Reused AdamSolver should produce identical iteration count") &&
           check(std::abs(s2[0] - s1[0]) <= 1e-7f && std::abs(s2[1] - s1[1]) <= 1e-7f,
                 "Reused AdamSolver should produce identical final point");
}

bool test_non_finite_and_invalid_inputs() {
    AdamSolver<float> solver;
    std::vector<float> x = {1.0f, 2.0f};
    const NanGradientObjective nan_obj;
    const auto res = solver.solve(nan_obj, x);
    if (!check(res.stop_reason == StopReason::NonFinite && !res.converged(),
               "NaN gradient should return StopReason::NonFinite")) {
        return false;
    }

    // Invalid options throw on construction
    bool threw_options = false;
    try {
        AdamSolverOptions<float> bad_opts;
        bad_opts.epsilon = 0.0f;
        AdamSolver<float> bad_solver(bad_opts);
    } catch (const std::invalid_argument&) {
        threw_options = true;
    }
    if (!check(threw_options, "Zero epsilon should throw std::invalid_argument")) {
        return false;
    }

    // Non-finite initial x throws
    bool threw_x = false;
    try {
        std::vector<float> bad_x = {1.0f, std::numeric_limits<float>::infinity()};
        const SimpleQuadratic<float> obj;
        solver.solve(obj, bad_x);
    } catch (const std::invalid_argument&) {
        threw_x = true;
    }
    return check(threw_x, "Non-finite initial x should throw std::invalid_argument");
}

} // namespace

int main() {
    if (!test_double_exact_two_steps() || !test_float_convergence_and_reuse() ||
        !test_non_finite_and_invalid_inputs()) {
        return 1;
    }
    return 0;
}
