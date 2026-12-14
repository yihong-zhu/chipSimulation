#pragma once

__global__ void initializeGrid(double* u);
__global__ void computeAlphaMatrix(const double* u, double* alphaMatrix);
__global__ void enforceInsulation(double* u);
__global__ void timeStepping(double* u, double* u_new, double* alphaMatrix, double rx, double ry);