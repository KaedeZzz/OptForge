#include <optforge/momentum.hpp>
#include <optforge/quadratic.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    const optforge::QuadraticObjective objective;
    const std::vector<double> start = {2.0, -3.0};
    std::vector<double> x = start;
    optforge::MomentumOptions options;
    options.learning_rate = 0.1;
    options.momentum = 0.9;
    options.max_iterations = 2;
    const double position_tolerance = 1e-12;

    const auto result = optforge::momentum(objective, x, options);
    const bool expected_position = std::abs(x[0] - 1.44) <= position_tolerance &&
                                   std::abs(x[1] + 2.16) <= position_tolerance;
    if (!expected_position || result.iterations != 2 || result.converged) {
        std::cerr << "Expected two momentum updates to reach {1.44, -2.16} without convergence\n";
        return 1;
    }

    x = start;
    options.momentum = 0.0;
    optforge::momentum(objective, x, options);
    const bool gradient_descent_position = std::abs(x[0] - 1.62) <= position_tolerance &&
                                           std::abs(x[1] + 2.43) <= position_tolerance;
    if (!gradient_descent_position) {
        std::cerr << "Expected zero momentum to match two gradient descent updates\n";
        return 1;
    }

    x = start;
    options.momentum = 1.0;
    try {
        optforge::momentum(objective, x, options);
        std::cerr << "Expected std::invalid_argument for momentum equal to 1\n";
        return 1;
    } catch (const std::invalid_argument&) {
        if (x != start) {
            std::cerr << "Invalid momentum changed the input\n";
            return 1;
        }
    }

    return 0;
}
