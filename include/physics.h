#pragma once
#include "params.h"
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

HD inline double alpha(double u){
    double s = cbrt(300.0 / u);
    return alpha300 * s * s * s * s; // equivalent to pow(300.0 / u, 4.0/3.0)
}

HD inline double faceFlux(double uL, double uR, double alpha_L, double alpha_R){
    return 0.5 * (alpha_L + alpha_R) * (uR - uL);
}

HD inline double cellFluxDiv(double uC, double uL, double uR, double uT, double uB, 
                             double alpha_C, double alpha_L, double alpha_R, double alpha_T, double alpha_B){
    return (faceFlux(uC, uR, alpha_C, alpha_R) - faceFlux(uL, uC, alpha_L, alpha_C)) / (dx*dx)
         + (faceFlux(uC, uT, alpha_C, alpha_T) - faceFlux(uB, uC, alpha_B, alpha_C)) / (dy*dy);
}