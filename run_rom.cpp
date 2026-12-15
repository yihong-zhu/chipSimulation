#include <iostream>
#include <Eigen/Dense>
#include "pod.h"
#include "IoData.h"
#include <chrono>
#include "cuda_check.h"
#include "params.h"
#include "hrom.h"
#include "fom_cpu.h"

void runPOD(std::string timesFile, double threshold, Eigen::MatrixXd& V, Eigen::VectorXd& uref, bool useGPU) {
    // build snapshot matrix S
    Eigen::MatrixXd S = buildSnapshotMatrix(timesFile);

    // build reference vector uref
    uref = S.rowwise().mean();

    auto start_time = std::chrono::high_resolution_clock::now();
    // Compute POD basis matrix V
    Eigen::VectorXd sigma; // Singular values
    POD(S, uref, V, sigma, threshold, useGPU);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "POD computation time: " << duration.count() << " ms\n";

    // Checks
    std::cout << "POD completed." << std::endl;
    std::cout << "V matrix: " << V.rows() << " x " << V.cols() << std::endl;
    std::cout << "|V^T V|: " << (Eigen::MatrixXd::Identity(V.cols(), V.cols()) - V.transpose() * V).norm() << std::endl;
}

int main() {
    bool useGPU = true; // Set to true to use GPU, false for CPU
    std::cout << "Eigen threads: " << Eigen::nbThreads() << "\n";
    std::cout << "Using " << (useGPU ? "GPU" : "CPU") << " for POD computation." << std::endl;
    std::string timesFile = "data/FOM/snapshot_times.txt";
    Eigen::MatrixXd V; // POD basis matrix
    Eigen::VectorXd uref; // Reference vector

    runPOD(timesFile, 1-1e-7, V, uref, useGPU);

    // ROM time stepping
    // Eigen::VectorXd xi = computeECSWWeights(V, uref);
    Eigen::VectorXd xi = Eigen::VectorXd::Ones(V.rows()); // For testing, use uniform weights
    ReducedMesh rm = buildReducedMesh(V, uref, xi);

    Eigen::MatrixXd u0(nx, ny);
    initializeGrid(u0);
    Eigen::VectorXd u0_interior = u0.block(1, 1, nx-2, ny-2).reshaped(); // flatten interior cells to vector
    Eigen::VectorXd q = V.transpose() * (u0_interior - uref); // initial reduced coordinates
    Eigen::VectorXd u0_recon = uref + V * q; // initial full solution

    std::ofstream times;
    times.open("data/ROM/snapshot_times.txt");
    saveSnapshot(u0_recon.data(), u0_recon.size(), "data/ROM/snapshot_0000000.bin");
    times << 0 << " " << 0.0 << "\n";

    double nextSave = 1.0;
    int maxSteps = 38573; // maximum number of time steps
    for(int step = 0; step < maxSteps; step++){
        hromStep(rm, q);
        Eigen::VectorXd u = uref + V * q; // reconstruct full solution from reduced coordinates
        
        if(step+1 >= nextSave || step == maxSteps - 1){
            char name[64]; std::snprintf(name, sizeof(name), "data/ROM/snapshot_%07d.bin", step+1);
            saveSnapshot(u.data(), u.size(), name);
            times << step+1 << " " << (step+1) * dt << "\n";
            nextSave *= 1.05;
        }
    }

    return 0;
}