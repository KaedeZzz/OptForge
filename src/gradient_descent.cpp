#include <optforge/gradient_descent.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace optforge {

GradientDescentResult gradient_descent(
    const Objective& objective,
    std::span<double> x,
    const GradientDescentOptions& options
) {
    if (x.empty()) {
        throw std::invalid_argument("Input must not be empty");
    }

    if (!std::isfinite(options.learning_rate)  || options.learning_rate <= 0.0) {
        throw std::invalid_argument("Learning rate must be finite and positive");
    }

    if (!std::isfinite(options.gradient_tolerance)  
        || options.gradient_tolerance < 0) {
        throw std::invalid_argument("Gradient tolerance must be finite and non-negative");
    }

    std::vector<double> grad(x.size());
    GradientDescentResult result;
    while (true) {
        objective.gradient(x, grad);
        double norm = 0.0;
        for (double e : grad) {
            norm  += e * e;
        }
        norm = std::sqrt(norm);

        if (norm <= options.gradient_tolerance) {
            result.converged = true;
            return result;
        }
        if (result.iterations >= options.max_iterations) {
            return result;
        }

        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] -= options.learning_rate * grad[i];
        }
        ++result.iterations;
    }
}

}