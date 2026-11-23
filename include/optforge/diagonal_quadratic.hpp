#pragma once

#include <optforge/objective.hpp>
#include <span>
#include <vector>

namespace optforge {

class DiagonalQuadraticObjective: public Objective {
private:
    std::vector<double> coeff;

public:
    double value(
        std::span<const double> x
    ) const override;

    void gradient(
        std::span<const double> x,
        std::span<double> grad
    ) const override;

    explicit DiagonalQuadraticObjective(std::vector<double> coeff);

};

}