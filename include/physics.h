#pragma once
#include "params.h"
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

HD inline double alpha(double u){
    return alpha300 * pow(300.0 / u, 4.0/3.0);
}

HD inline double faceFlux(double uL, double uR, double alpha_L, double alpha_R){
    return 0.5 * (alpha_L + alpha_R) * (uR - uL);
}