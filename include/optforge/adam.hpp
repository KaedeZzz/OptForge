#pragma once

#include <optforge/objective.hpp>

#include <cstddef>
#include <span>

namespace optforge {

struct AdamOptions {
    double learning_rate = 1e-3;
    std::size_t max_iterations = 1000;
    double gradient_tolerance = 1e-6;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
};

struct AdamResult {
    bool converged = false;
    std::size_t iterations = 0;
};

AdamResult adam(
    const Objective& objective,
    std::span<double> x,
    const AdamOptions& options
);

}
