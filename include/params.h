#pragma once
#include <cmath>
#include <iostream>

// This file contains the physical parameters used in the simulation
constexpr double alpha300 = 8.8e-5;

constexpr double L = 1.0; // length of domain
constexpr double H = 0.1; // height of domain
constexpr int nx = 252; // number of grid points in x direction
constexpr int ny = 27; // number of grid points in y direction
constexpr double dx = L/(nx-2); // grid spacing in x direction
constexpr double dy = H/(ny-2); // grid spacing in y direction

const double dt = 0.8 * 1/(2*alpha300) * std::pow(1/dx/dx + 1/dy/dy, -1); // time step size based on stability condition
constexpr double sigma = 0.1 * H; // standard deviation of the Gaussian distribution

// ECSW parameters
constexpr double ecsw_tol = 1e-4; // tolerance for ECSW training

inline void printParams() {
    std::cout << "nx: " << nx << ", ny: " << ny << "\n";
    std::cout << "dt: " << dt << "\n";
    std::cout << "sigma: " << sigma << "\n\n";
}