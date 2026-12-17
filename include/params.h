#pragma once
#include <cmath>
#include <string>
#include <iostream>

// This file contains the physical parameters used in the simulation
constexpr double alpha300 = 8.8e-5;

constexpr double L = 1.0; // length of domain
constexpr double H = 0.1; // height of domain
constexpr int nx = 2002; // number of grid points in x direction
constexpr int ny = 202; // number of grid points in y direction
constexpr double dx = L/(nx-2); // grid spacing in x direction
constexpr double dy = H/(ny-2); // grid spacing in y direction
constexpr int maxSteps = 2458825; // maximum number of time steps (both FOM and ROM, mainly for GPU)

constexpr double saveRatio = 1.1; // geometric snapshot saving ratio: next_save_time = saveRatio * previous_save_time

const double dt = 0.8 * 1/(2*alpha300) * std::pow(1/dx/dx + 1/dy/dy, -1); // time step size based on stability condition
constexpr double sigma = 0.1 * H; // standard deviation of the Gaussian distribution

inline bool useGPU = false; // whether to use GPU for ECSW training and ROM time stepping, default is false (CPU only)

const std::string FOM_dir = "data/FOM/"; // directory to save FOM
const std::string ROM_dir = "data/ROM/"; // directory to save ROM

// ECSW parameters
constexpr double ecsw_tol = 1e-4; // tolerance for ECSW training

inline void printParams() {
    std::cout << "nx: " << nx << ", ny: " << ny << "\n";
    std::cout << "dt: " << dt << "\n";
    std::cout << "maxSteps: " << maxSteps << "\n";
    std::cout << "saveRatio: " << saveRatio << "\n";
    std::cout << "sigma: " << sigma << "\n\n";
    std::cout << "ECSW tolerance: " << ecsw_tol << "\n";
}
