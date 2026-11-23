#include <optforge/diagonal_quadratic.hpp>

#include <stdexcept>
#include <cstddef>
#include <cmath>
#include <utility>

namespace optforge {

DiagonalQuadraticObjective::DiagonalQuadraticObjective(std::vector<double> coefficients) {
    if (coefficients.empty()) {
        throw std::invalid_argument("Coefficients must not be empty");
    }
    for (double weight : coefficients) {
        if (!std::isfinite(weight) || weight <= 0.0) {
            throw std::invalid_argument("Weights must be finite and positive");
        }
    }
    coeff = std::move(coefficients);
}

double DiagonalQuadraticObjective::value(std::span<const double> x) const {
    if (x.empty()) {
        throw std::invalid_argument("Input must not be empty");
    }

    if (x.size() != coeff.size()) {
        throw std::invalid_argument("Size of input and coefficients must match");
    }

    double sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i])) {
            throw std::invalid_argument("Input must be finite");
        }
        sum += 0.5 * coeff[i] * x[i] * x[i];
    }
    return sum;
}

void DiagonalQuadraticObjective::gradient(
    std::span<const double> x,
    std::span<double> grad
) const {
     if (x.empty()) {
        throw std::invalid_argument("Input must not be empty");
    }

    if (x.size() != coeff.size()) {
        throw std::invalid_argument("Size of input and coefficients must match");
    }

    if (x.size() != grad.size()) {
        throw std::invalid_argument("Input size must match grad size");
    }

    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i])) {
            throw std::invalid_argument("Input must be finite");
        }
    }

    for (std::size_t i = 0; i < x.size(); ++i) {
        grad[i] = coeff[i] * x[i];
    }
}

}
