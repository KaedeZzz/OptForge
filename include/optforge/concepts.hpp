#pragma once

#include <concepts>
#include <span>

namespace optforge {
template <typename Obj, typename Real>
concept HostObjective =
    std::floating_point<Real> &&
    requires(const Obj& obj, std::span<const Real> x, std::span<Real> grad) {
        { obj.value(x) } -> std::convertible_to<Real>;
        { obj.gradient(x, grad) } -> std::same_as<void>;
    };
}