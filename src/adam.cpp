#include <optforge/adam.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace optforge {

AdamResult adam(
    const Objective& objective,
    std::span<double> x,
    const AdamOptions& options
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

    if (!std::isfinite(options.beta1) || options.beta1 < 0.0 || options.beta1 >= 1.0) {
        throw std::invalid_argument("Beta1 must be finite and within [0, 1);");
    }

    if (!std::isfinite(options.beta2) || options.beta2 < 0.0 || options.beta2 >= 1.0) {
        throw std::invalid_argument("Beta2 must be finite and within [0, 1);");
    }

    if (!std::isfinite(options.epsilon) || options.epsilon <= 0.0) {
        throw std::invalid_argument("Epsilon must be finite and positive");
    }

    std::vector<double> grad(x.size());
    std::vector<double> m(x.size());
    std::vector<double> v(x.size());
    AdamResult result;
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

        const auto t = result.iterations + 1;
        double m_correction = 1.0 - std::pow(options.beta1, t);
        double v_correction = 1.0 - std::pow(options.beta2, t);

        for (std::size_t i = 0; i < x.size(); ++i) {
            v[i] = options.beta2 * v[i] + (1 - options.beta2) * grad[i] * grad[i];
            m[i] = options.beta1 * m[i] + (1 - options.beta1) * grad[i];
            x[i] -= options.learning_rate * (m[i] / m_correction) / (std::sqrt(v[i] / v_correction) + options.epsilon);
        }
        ++result.iterations;
    }
}

}
