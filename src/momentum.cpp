
#include <optforge/momentum.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace optforge {

MomentumResult momentum(
    const Objective& objective,
    std::span<double> x,
    const MomentumOptions& options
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

    if (!std::isfinite(options.momentum) || options.momentum < 0.0 || options.momentum >= 1.0) {
        throw std::invalid_argument("Momentum must be finite and within [0, 1);");
    }

    std::vector<double> grad(x.size());
    std::vector<double> v(x.size());
    MomentumResult result;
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
            v[i] = options.momentum * v[i] - options.learning_rate * grad[i];
            x[i] += v[i];
        }
        ++result.iterations;
    }
};
}