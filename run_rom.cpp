#include <iostream>
#include <Eigen/Dense>
#include "pod.h"
#include "IoData.h"
#include <chrono>
#include "cuda_check.h"

int main() {
    std::cout << "Eigen threads: " << Eigen::nbThreads() << "\n";
    bool useGPU = false; // Set to true to use GPU, false for CPU
    std::cout << "Using " << (useGPU ? "GPU" : "CPU") << " for POD computation." << std::endl;

    // build snapshot matrix S
    std::string timesFile = "data/snapshot_times.txt";
    Eigen::MatrixXd S = buildSnapshotMatrix(timesFile);

    // build reference vector uref
    Eigen::VectorXd uref = S.rowwise().mean();
    double threshold = 1 - 1e-7;

    auto start_time = std::chrono::high_resolution_clock::now();
    // Compute POD basis matrix U
    Eigen::MatrixXd U; // POD basis matrix
    Eigen::VectorXd sigma; // Singular values
    POD(S, uref, U, sigma, threshold, useGPU);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "POD computation time: " << duration.count() << " ms\n";

    std::cout << "Singular values: " << sigma.transpose() << std::endl;

    // Checks
    std::cout << "POD completed." << std::endl;
    std::cout << "U matrix: " << U.rows() << " x " << U.cols() << std::endl;
    std::cout << "|U^T U|: " << (Eigen::MatrixXd::Identity(U.cols(), U.cols()) - U.transpose() * U).norm() << std::endl;

    return 0;
}