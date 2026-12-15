#include <iostream>
#include <Eigen/Dense>
#include <chrono>
#include <omp.h>

#include "params.h"
#include "fom_cpu.h"
#include "diagnostics.h"

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";
    printParams();

    Eigen::MatrixXd alpha_matrix(nx, ny);
    Eigen::MatrixXd u(nx, ny);
    Eigen::MatrixXd u_new(nx, ny);
    u_new.setZero(); // initialize u_new to zero

    auto start = std::chrono::high_resolution_clock::now();
    // Step 1: Initialize the grid with a Gaussian distribution
    initializeGrid(u);
    enforceInsulation(u); // enforce insulation boundary conditions after initialization
    computeAlphaMatrix(u, alpha_matrix); // compute alpha matrix based on initial u

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Initialization time: " << duration.count() << " ms\n";

    // Step 2: Time stepping
    double E0 = thermalEnergy(u);
    double u_inf = E0/((nx-2) * (ny-2)); // exact steady-state solution for insulated boundaries is the average of the initial energy
    double dev0 = (u.block(1, 1, nx-2, ny-2).array() - u_inf).abs().maxCoeff(); // initial deviation from steady state
    int n = 0;

    auto start_time_stepping = std::chrono::high_resolution_clock::now();
    while(true){
        timeStepping(u, u_new, alpha_matrix);
        n++;
        if(converged(u, u_inf, dev0)){
            std::cout << "Converged after " << n << " steps.\n";
            break;
        }
    }
    auto end_time_stepping = std::chrono::high_resolution_clock::now();
    auto duration_time_stepping = std::chrono::duration_cast<std::chrono::milliseconds>(end_time_stepping - start_time_stepping);
    std::cout << "Time stepping time: " << duration_time_stepping.count() << " ms\n";

    if (!checkBoundaryConditions(u)) {
        std::cout << "Boundary conditions not satisfied.\n";
    }

    double dev_final = maxDeviation(u, u_inf);
    std::cout << "max deviation: " << dev_final << " K, ratio: " << dev_final / dev0 << ", converged: " << (dev_final < 1e-4 * dev0) << "\n";
    double E_final = thermalEnergy(u);
    std::cout << "Initial thermal energy: " << E0 << "\n";
    std::cout << "Final thermal energy: " << E_final << "\n";
    std::cout << "relative energy change: " << (thermalEnergy(u) - E0) / E0 << "\n";
    
    return 0;
}