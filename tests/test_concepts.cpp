#include <optforge/concepts.hpp>
#include <optforge/diagonal_quadratic.hpp>
#include <optforge/quadratic.hpp>

#include <span>

namespace {

struct MinimalFloatObjective {
    float value(std::span<const float>) const { return 0.0f; }
    void gradient(std::span<const float>, std::span<float>) const {}
};

struct DoubleReturningFloatObjective {
    double value(std::span<const float>) const { return 0.0; }
    void gradient(std::span<const float>, std::span<float>) const {}
};

struct MissingGradientObjective {
    float value(std::span<const float>) const { return 0.0f; }
};

struct NonConstObjective {
    float value(std::span<const float>) { return 0.0f; }
    void gradient(std::span<const float>, std::span<float>) {}
};

// Existing double objectives automatically satisfy HostObjective<..., double>
static_assert(optforge::HostObjective<optforge::QuadraticObjective, double>);
static_assert(optforge::HostObjective<optforge::DiagonalQuadraticObjective, double>);
static_assert(!optforge::HostObjective<optforge::QuadraticObjective, float>);
static_assert(!optforge::HostObjective<optforge::QuadraticObjective, int>);

// Standalone float objectives work without any base class
static_assert(optforge::HostObjective<MinimalFloatObjective, float>);
static_assert(optforge::HostObjective<DoubleReturningFloatObjective, float>);

// Invalid objectives are rejected at compile time
static_assert(!optforge::HostObjective<MissingGradientObjective, float>);
static_assert(!optforge::HostObjective<NonConstObjective, float>);

} // namespace

int main() {
    return 0;
}
