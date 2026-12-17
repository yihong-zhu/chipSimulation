#include <iostream>
#include <cmath>
#include <cuda_runtime.h>
#include <algorithm>

#include <fstream>
#include <string>
#include <cstdio>

#include "params.h"
#include "cuda_check.h"
#include "fom_gpu.h"
#include "diagnostics.h"
#include "IoData.h"

#define SAVESNAPSHOT false

int main(){
    printParams();
    std::cout << "savesnapshot: " << (SAVESNAPSHOT ? "true" : "false") << "\n";
    
    double rx = dt / (dx * dx);
    double ry = dt / (dy * dy);

    const int size = nx * ny;
    size_t bytes = size * sizeof(double);
    double* h_u = new double[size];

    double* d_u;
    double* d_u_new;
    double* d_alphaMatrix;
    CHECK_CUDA(cudaMalloc(&d_u, bytes));
    CHECK_CUDA(cudaMalloc(&d_u_new, bytes));
    CHECK_CUDA(cudaMalloc(&d_alphaMatrix, bytes));

    // Create timer
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    // Step 1: Initialize the grid with a Gaussian distribution
    dim3 blockSize(64, 4);
    dim3 gridSize((nx + blockSize.x - 1) / blockSize.x, (ny + blockSize.y - 1) / blockSize.y);
    initializeGrid<<<gridSize, blockSize>>>(d_u);
    CHECK_CUDA(cudaGetLastError());
    enforceInsulation<<<gridSize, blockSize>>>(d_u);
    CHECK_CUDA(cudaGetLastError());
    computeAlphaMatrix<<<gridSize, blockSize>>>(d_u, d_alphaMatrix);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaGetLastError());
    double E0 = thermalEnergy(h_u);
    double u_inf = E0/((nx-2)*(ny-2)); // exact steady-state solution for insulated boundaries is the average of the initial energy
    double dev0 = maxDeviation(h_u, u_inf); // initial deviation from steady state

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "Initialization time: " << milliseconds << " ms\n";

    std::ofstream times;
    if(SAVESNAPSHOT){
        times.open(FOM_dir + std::string("snapshot_times.txt"));
        saveSnapshot(h_u, size, FOM_dir + std::string("snapshot_0000000.bin"));
        times << 0 << " " << 0.0 << "\n";
    }

    CHECK_CUDA(cudaEventRecord(start));
    double nextSave = 1.0;
    // Step 2: Time stepping
    for(int n = 0; n < maxSteps; n++){
        computeAlphaMatrix<<<gridSize, blockSize>>>(d_u, d_alphaMatrix);
        timeStepping<<<gridSize, blockSize>>>(d_u, d_u_new, d_alphaMatrix, rx, ry);
        enforceInsulation<<<gridSize, blockSize>>>(d_u_new);
        
        // Swap pointers
        std::swap(d_u, d_u_new);

        // save snapshots
        if(SAVESNAPSHOT){
            if(n+1 >= nextSave || n == maxSteps - 1){
                CHECK_CUDA(cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost));
                char name[64]; std::snprintf(name, sizeof(name), FOM_dir + std::string("snapshot_%07d.bin"), n+1);
                saveSnapshot(h_u, size, name);
                times << n+1 << " " << (n+1) * dt << "\n";
                nextSave *= saveRatio;
            }
        }

        if(n % 1000 == 0){ // check every 1000 steps
            CHECK_CUDA(cudaGetLastError());
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "Time stepping time: " << milliseconds << " ms\n";

    // Copy the final result back to host
    CHECK_CUDA(cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost));
    double dev_final = maxDeviation(h_u, u_inf);
    std::cout << "max deviation: " << dev_final << " K, ratio: " << dev_final / dev0 << ", converged: " << (dev_final < 1e-4 * dev0) << "\n";
    double E_final = thermalEnergy(h_u);
    std::cout << "Initial thermal energy: " << E0 << "\n";
    std::cout << "Final thermal energy: " << E_final << "\n";
    std::cout << "relative energy change: " << (E_final - E0) / E0 << "\n";

    // Clean up
    CHECK_CUDA(cudaFree(d_u));
    CHECK_CUDA(cudaFree(d_u_new));
    CHECK_CUDA(cudaFree(d_alphaMatrix));
    delete[] h_u;

    return 0;
}