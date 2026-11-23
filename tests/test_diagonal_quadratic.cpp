#include <optforge/diagonal_quadratic.hpp>

#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

bool rejects_gradient_without_writing(
    const optforge::DiagonalQuadraticObjective& objective,
    const std::vector<double>& x,
    std::vector<double> grad
) {
    const auto original = grad;
    try {
        objective.gradient(x, grad);
    } catch (const std::invalid_argument&) {
        return grad == original;
    }
    return false;
}

}

int main() {
    const optforge::DiagonalQuadraticObjective objective({1.0, 100.0});
    const std::vector<double> x = {2.0, -3.0};
    std::vector<double> grad(2);
    objective.gradient(x, grad);
    if (objective.value(x) != 452.0 || grad != std::vector<double>{2.0, -300.0}) {
        std::cerr << "Expected value 452 and gradient {2, -300}\n";
        return 1;
    }

    if (!rejects_gradient_without_writing(objective, {2.0}, {99.0}) ||
        !rejects_gradient_without_writing(objective, {2.0, -3.0, 4.0}, {99.0, 99.0, 99.0})) {
        std::cerr << "An input with the wrong dimension should be rejected before writing the gradient\n";
        return 1;
    }

    if (!rejects_gradient_without_writing(objective, x, {99.0})) {
        std::cerr << "An output buffer with the wrong dimension should be rejected without changes\n";
        return 1;
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!rejects_gradient_without_writing(objective, {2.0, nan}, {99.0, 99.0})) {
        std::cerr << "NaN in the second coordinate should leave the entire gradient buffer unchanged\n";
        return 1;
    }

    return 0;
}
