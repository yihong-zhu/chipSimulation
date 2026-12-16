#include <iostream>
#include <Eigen/Dense>
#include "pod.h"
#include "IoData.h"
#include <chrono>
#include "cuda_check.h"
#include "params.h"
#include "hrom.h"
#include "fom_cpu.h"
#include "ecsw.h"
#include "hrom_gpu.h"

void runPOD(const Eigen::MatrixXd& S, double threshold, Eigen::MatrixXd& V, Eigen::VectorXd& uref, bool useGPU) {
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
    std::string outputDir = useGPU ? "data/ROM/GPU/" : "data/ROM/CPU/";
    
    Eigen::MatrixXd V; // POD basis matrix
    Eigen::VectorXd uref; // Reference vector

    // build snapshot matrix S
    std::string timesFile = "data/FOM/snapshot_times.txt";
    Eigen::MatrixXd S = buildSnapshotMatrix(timesFile);
    runPOD(S, 1-1e-7, V, uref, useGPU);

    // Training of ECSW weights using NNLS
    Eigen::VectorXd xi;
    { // Q, rmFull, C are only needed for training, so we can limit their scope
        Eigen::MatrixXd Q = V.transpose() * (S.colwise() - uref);
        ReducedMesh rmFull = buildReducedMesh(V, uref, Eigen::VectorXd::Ones(V.rows()));
        Eigen::MatrixXd C = buildTrainingMatrix(rmFull, V, Q);
        xi = trainECSW(C, ecsw_tol);

        std::cout << "ECSW reltol: " << ecsw_tol << std::endl;
        std::cout << "ECSW training completed." << std::endl;
        Eigen::VectorXd d = C * Eigen::VectorXd::Ones(V.rows());
        std::cout << "|C xi - d|/|d|: " << (C*xi - d).norm() / d.norm() << std::endl;
    }
    ReducedMesh rm = buildReducedMesh(V, uref, xi);
    saveReducedMesh(rm, xi, outputDir + "reduced_mesh.bin");
    std::cout << "reduced mesh size (level 0): " << rm.nSample << std::endl;
    std::cout << "reduced mesh size (level 1): " << rm.sampledCells_neighbors.size() << std::endl;

    // ROM time stepping
    Eigen::MatrixXd u0(nx, ny);
    initializeGrid(u0);
    Eigen::VectorXd u0_interior = u0.block(1, 1, nx-2, ny-2).reshaped(); // flatten interior cells to vector
    Eigen::VectorXd q = V.transpose() * (u0_interior - uref); // initial reduced coordinates
    Eigen::VectorXd u0_recon = uref + V * q; // initial full solution

    std::ofstream times;
    times.open(outputDir + "snapshot_times.txt");
    saveSnapshot(u0_recon.data(), u0_recon.size(), outputDir + "snapshot_0000000.bin");
    times << 0 << " " << 0.0 << "\n";

    double nextSave = 1.0;
    int maxSteps = 38573; // maximum number of time steps

    if(useGPU){
        ReducedMeshGPU rmGPU = uploadReducedMesh(rm);
        double* d_q;

        // copy the initial reduced coordinates q to the GPU
        CHECK_CUDA(cudaMalloc(&d_q, q.size() * sizeof(double)));
        CHECK_CUDA(cudaMemcpy(d_q, q.data(), q.size() * sizeof(double), cudaMemcpyHostToDevice));

        Eigen::VectorXd q_gpu = Eigen::VectorXd::Zero(q.size());
        for(int step = 0; step < maxSteps; step++){
            hromStepGPU(rmGPU, d_q, dt); // 1 step on GPU
            if(step+1 >= nextSave || step == maxSteps - 1){
                CHECK_CUDA(cudaMemcpy(q_gpu.data(), d_q, q.size() * sizeof(double), cudaMemcpyDeviceToHost));
                char name[64]; std::snprintf(name, sizeof(name), "%ssnapshot_%07d.bin", outputDir.c_str(), step+1);
                Eigen::VectorXd u = uref + V * q_gpu; // reconstruct full solution from reduced coordinates
                saveSnapshot(u.data(), u.size(), name);
                times << step+1 << " " << (step+1) * dt << "\n";
                nextSave *= 1.05;
            }
        }

        // Free GPU memory
        CHECK_CUDA(cudaFree(d_q));
        freeReducedMeshGPU(rmGPU);

        return 0; // terminate the program after GPU execution
    }

    // CPU branch for time stepping
    for(int step = 0; step < maxSteps; step++){
        hromStep(rm, q);
        
        if(step+1 >= nextSave || step == maxSteps - 1){
            char name[64]; std::snprintf(name, sizeof(name), "%ssnapshot_%07d.bin", outputDir.c_str(), step+1);
            Eigen::VectorXd u = uref + V * q; // reconstruct full solution from reduced coordinates
            saveSnapshot(u.data(), u.size(), name);
            times << step+1 << " " << (step+1) * dt << "\n";
            nextSave *= 1.05;
        }
    }

    return 0;
}