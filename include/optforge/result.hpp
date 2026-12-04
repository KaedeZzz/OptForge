#pragma once

#include <cstddef>

namespace optforge {

enum class StopReason { GradientTolerance, MaxIterations, NonFinite };

struct OptimizeResult {
  StopReason stop_reason = StopReason::MaxIterations;
  std::size_t iterations = 0;
  double final_gradient_norm = 0.0;
  bool converged() const noexcept {
    return stop_reason == StopReason::GradientTolerance;
  }
};

} // namespace optforge