#pragma once

#include <cstddef>
#include <optforge/objective.hpp>

namespace optforge {

struct MomentumOptions{
    double learning_rate = 0.1;
    std::size_t max_iterations = 1000;
    double gradient_tolerance = 1e-6;
    double momentum = 0.9;
};

struct MomentumResult {
    bool converged = false;
    std::size_t iterations = 0;
};

MomentumResult momentum(
    const Objective& objective,
    std::span<double> x,
    const MomentumOptions& options
);

}