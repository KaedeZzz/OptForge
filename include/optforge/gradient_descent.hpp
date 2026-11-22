#pragma once

#include <optforge/objective.hpp>
#include <span>
#include <cstddef>

namespace optforge {

struct GradientDescentOptions {
    double learning_rate = 0.1;
    std::size_t max_iterations = 1000;
    double gradient_tolerance = 1e-6;
};

struct GradientDescentResult {
    bool converged = false;
    std::size_t iterations = 0;
};

GradientDescentResult gradient_descent(
    const Objective& objective,
    std::span<double> x,
    const GradientDescentOptions& options
);

}