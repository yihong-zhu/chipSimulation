#pragma once
#include "params.h"
#include <cmath>

inline double alpha(double u){
    return alpha300 * std::pow(300.0 / u, 4.0/3.0);
}

inline double faceFlux(double uL, double uR, double alpha_L, double alpha_R){
    return 0.5 * (alpha_L + alpha_R) * (uR - uL);
}