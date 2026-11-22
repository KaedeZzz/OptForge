
#include <optforge/quadratic.hpp>
#include <optforge/gradient_descent.hpp>
#include <vector>
#include <iostream>

int main(){
    optforge::QuadraticObjective objective;
    std::vector<double> x = {2.0, 3.0};
    optforge::GradientDescentOptions options;

    const auto result = optforge::gradient_descent(
        objective,
        x,
        options
    );
    std::cout << x[0] << ' ' << x[1] <<'\n';
    std::cout << "Iteration count: " << result.iterations << '\n';
    std::cout << "Converged: " << result.converged << '\n' ;

}
