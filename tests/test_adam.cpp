#include <optforge/adam.hpp>
#include <optforge/quadratic.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    const optforge::QuadraticObjective objective;
    const double tolerance = 1e-12;

    std::vector<double> x = {2.0, -2.0};
    optforge::AdamOptions options;
    options.learning_rate = 0.75;
    options.beta1 = 0.5;
    options.beta2 = 0.75;
    options.epsilon = 1.0;
    options.max_iterations = 2;
    const auto result = optforge::adam(objective, x, options);

    // The positive coordinate reaches 1.5 on step one. On step two,
    // its corrected first and second moments are 5/3 and 3.
    const double expected = 1.5 - 1.25 / (std::sqrt(3.0) + 1.0);
    const bool expected_position = std::abs(x[0] - expected) <= tolerance &&
                                   std::abs(x[1] + expected) <= tolerance;
    if (!expected_position || result.iterations != 2 || result.converged) {
        std::cerr << "Adam did not produce the expected result after two updates\n";
        return 1;
    }

    // The corrected second moment is 4e38, above the finite range of float.
    x = {2e19};
    options = optforge::AdamOptions{};
    options.learning_rate = 1e19;
    options.max_iterations = 1;
    optforge::adam(objective, x, options);
    if (!(std::abs(x[0] / 1e19 - 1.0) <= tolerance)) {
        std::cerr << "Adam should update 2e19 to approximately 1e19\n";
        return 1;
    }

    const std::vector<double> start = {2.0, 0.0};
    x = start;
    options.epsilon = 0.0;
    try {
        optforge::adam(objective, x, options);
        std::cerr << "Expected std::invalid_argument for epsilon equal to zero\n";
        return 1;
    } catch (const std::invalid_argument&) {
        if (x != start) {
            std::cerr << "Invalid epsilon changed the input\n";
            return 1;
        }
    }

    return 0;
}
