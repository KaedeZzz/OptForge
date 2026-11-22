#include <optforge/gradient_descent.hpp>
#include <optforge/quadratic.hpp>

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using optforge::GradientDescentOptions;
using optforge::QuadraticObjective;
using optforge::gradient_descent;

bool check(bool passed, const char* message) {
    if (!passed) {
        std::cerr << message << '\n';
    }
    return passed;
}

bool test_single_update() {
    const QuadraticObjective objective;
    std::vector<double> x = {2.0, -3.0};
    GradientDescentOptions options;
    options.learning_rate = 0.1;
    options.max_iterations = 1;

    const auto result = gradient_descent(objective, x, options);

    const bool updated_as_expected = std::abs(x[0] - 1.8) <= 1e-12 &&
                                     std::abs(x[1] + 2.7) <= 1e-12;
    return check(updated_as_expected, "Single update produced the wrong point") &&
           check(result.iterations == 1, "Single update should count as one iteration") &&
           check(!result.converged, "The point should not converge after one update");
}

bool test_convergence_at_iteration_limit() {
    const QuadraticObjective objective;
    std::vector<double> x = {3.0, 4.0};
    GradientDescentOptions options;
    options.learning_rate = 0.5;
    options.max_iterations = 3;
    options.gradient_tolerance = 0.625;

    const auto result = gradient_descent(objective, x, options);

    // The gradient norm falls from 5 to exactly 0.625 after three updates.
    return check(result.converged, "A gradient norm equal to the tolerance should converge") &&
           check(result.iterations == 3, "Convergence should take three updates") &&
           check(x == std::vector<double>{0.375, 0.5}, "Three updates produced the wrong point");
}

bool test_zero_iteration_budget() {
    const QuadraticObjective objective;
    GradientDescentOptions options;
    options.max_iterations = 0;
    options.gradient_tolerance = 0.0;

    std::vector<double> minimum = {0.0, 0.0};
    const auto at_minimum = gradient_descent(objective, minimum, options);
    if (!check(at_minimum.converged && at_minimum.iterations == 0,
               "The initial minimum should converge without any updates")) {
        return false;
    }

    const std::vector<double> start = {2.0, -3.0};
    auto x = start;
    const auto result = gradient_descent(objective, x, options);
    return check(!result.converged && result.iterations == 0 && x == start,
                 "A zero iteration budget should leave a nonstationary point unchanged");
}

class ConstantObjective final : public optforge::Objective {
public:
    double value(std::span<const double>) const override {
        return 0.0;
    }

    void gradient(std::span<const double>, std::span<double> grad) const override {
        for (double& entry : grad) {
            entry = 0.0;
        }
    }
};

bool rejects_invalid_input(
    const optforge::Objective& objective,
    std::vector<double> x,
    const GradientDescentOptions& options
) {
    const auto original = x;
    try {
        gradient_descent(objective, x, options);
    } catch (const std::invalid_argument&) {
        return x == original;
    }
    return false;
}

bool test_invalid_inputs() {
    // This objective accepts empty inputs, so the solver must reject them itself.
    const ConstantObjective constant_objective;
    if (!check(rejects_invalid_input(constant_objective, {}, {}),
               "Empty input should throw std::invalid_argument")) {
        return false;
    }

    const QuadraticObjective objective;
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double rate : {0.0, -0.1, infinity, nan}) {
        GradientDescentOptions options;
        options.learning_rate = rate;
        if (!check(rejects_invalid_input(objective, {2.0, -3.0}, options),
                   "Invalid learning rate should throw before changing the input")) {
            return false;
        }
    }
    for (double tolerance : {-0.1, infinity, nan}) {
        GradientDescentOptions options;
        options.gradient_tolerance = tolerance;
        if (!check(rejects_invalid_input(objective, {2.0, -3.0}, options),
                   "Invalid gradient tolerance should throw before changing the input")) {
            return false;
        }
    }
    return true;
}

}

int main() {
    if (!test_single_update() || !test_convergence_at_iteration_limit() ||
        !test_zero_iteration_budget() || !test_invalid_inputs()) {
        return 1;
    }
    return 0;
}
