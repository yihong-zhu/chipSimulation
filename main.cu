#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <algorithm>

#include <fstream>
#include <string>
#include <cstdio>

#define alpha300 8.8e-5
#define SAVESNAPSHOT true

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

__global__ void initializeGrid(double* u, int nx, int ny, double dx, double dy, double L, double H, double sigma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < nx && j < ny) {
        double x = (i - 0.5) * dx - L / 2;
        double y = (j - 0.5) * dy - H / 2;
        u[i + j * nx] = 300.0 + 100.0 * exp(-(x*x + y*y) / (2.0 * sigma * sigma));
    }
}

__global__ void computeAlphaMatrix(const double* u, double* alphaMatrix, int nx, int ny) {
    // u is size nx * ny, alphaMatrix is size nx * ny
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        alphaMatrix[i + j * nx] = alpha300 * pow(300.0 / u[i + j * nx], 4.0/3.0);
    }
}

__global__ void enforceInsulation(double* u, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        // Enforce insulation on the boundaries

        // left boundary u(0, j) = u(1, j)
        if (i == 0)
            u[i + j * nx] = u[i + 1 + j * nx];
        
        // right boundary u(nx-1, j) = u(nx-2, j)
        if (i == nx - 1)
            u[i + j * nx] = u[i - 1 + j * nx];

        // bottom boundary u(i, 0) = u(i, 1)
        if (j == 0)
            u[i + j * nx] = u[i + (j + 1) * nx];

        // top boundary u(i, ny-1) = u(i, ny-2)
        if (j == ny - 1)
            u[i + j * nx] = u[i + (j - 1) * nx];
    }
}

__global__ void timeStepping(double* u, double* u_new, double* alphaMatrix, double rx, double ry, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    // only compute on interior points, skip boundaries
    if (i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1) {
        // Compute flux divergence
        double alpha_right = 0.5 * (alphaMatrix[i + j * nx] + alphaMatrix[i + 1 + j * nx]);
        double alpha_left = 0.5 * (alphaMatrix[i - 1 + j * nx] + alphaMatrix[i + j * nx]);
        double alpha_top = 0.5 * (alphaMatrix[i + j * nx] + alphaMatrix[i + (j + 1) * nx]);
        double alpha_bottom = 0.5 * (alphaMatrix[i + (j - 1) * nx] + alphaMatrix[i + j * nx]);

        double F_right = alpha_right * (u[i+1 + j * nx] - u[i + j * nx]); // right face
        double F_left = alpha_left * (u[i + j * nx] - u[i - 1 + j * nx]);   // left face
        double F_top = alpha_top * (u[i + (j + 1) * nx] - u[i + j * nx]);     // top face
        double F_bottom = alpha_bottom * (u[i + j * nx] - u[i + (j - 1) * nx]); // bottom face

        // Update u_new
        u_new[i + j * nx] = u[i + j * nx] + rx * (F_right - F_left) + ry * (F_top - F_bottom);
    }
}

double thermalEnergy(const double* u, int nx, int ny) {
    double sum = 0.0;
    for (int j = 1; j < ny - 1; j++) {
        for (int i = 1; i < nx - 1; i++) {
            sum += u[i + j * nx];
        }
    }
    return sum;
}

double maxDeviation(const double* u, double u_inf, int nx, int ny) {
    double m = 0.0;
    for (int j = 1; j < ny - 1; j++)
        for (int i = 1; i < nx - 1; i++) 
            m = std::max(m, std::abs(u[i + j * nx] - u_inf));
    return m;
}

void convergenceCheck(const double* u, double u_inf, double dev0, int nx, int ny) {
    double max_dev = 0.0;
    for (int j = 1; j < ny - 1; j++) {
        for (int i = 1; i < nx - 1; i++) {
            double dev = std::abs(u[i + j * nx] - u_inf);
            if (dev > max_dev) {
                max_dev = dev;
            }
        }
    }
    std::cout << "Convergence check: " << max_dev << " (relative to initial deviation: " << max_dev / dev0 << ")\n";
}

void saveSnapshot(const double* u, size_t count, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file) { std::cerr << "cannot open " << filename << "\n"; return; }
    file.write(reinterpret_cast<const char*>(u), count * sizeof(double));
}

int main(){
    double L = 1.0; // length of domain
    double H = 0.1; // height of domain
    int nx = 1002; // number of grid points in x direction
    int ny = 102; // number of grid points in y direction
    int maxSteps = 614946; // maximum number of time steps
    double dx = L/(nx-2); // grid spacing in x direction
    double dy = H/(ny-2); // grid spacing in y direction
    double dt = 0.8 * 1/(2*alpha300) * std::pow(1/dx/dx + 1/dy/dy, -1); // time step size based on stability condition
    double rx = dt / (dx * dx);
    double ry = dt / (dy * dy);

    std::cout << "dt: " << dt << "\n";

    const int size = nx * ny;
    size_t bytes = size * sizeof(double);
    double* h_u = new double[size];

    double* d_u;
    double* d_u_new;
    double* d_alphaMatrix;
    CHECK_CUDA(cudaMalloc(&d_u, bytes));
    CHECK_CUDA(cudaMalloc(&d_u_new, bytes));
    CHECK_CUDA(cudaMalloc(&d_alphaMatrix, bytes));

    double sigma = 0.1 * H; // standard deviation for Gaussian initial condition

    // Create timer
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    // Step 1: Initialize the grid with a Gaussian distribution
    dim3 blockSize(64, 4);
    dim3 gridSize((nx + blockSize.x - 1) / blockSize.x, (ny + blockSize.y - 1) / blockSize.y);
    initializeGrid<<<gridSize, blockSize>>>(d_u, nx, ny, dx, dy, L, H, sigma);
    CHECK_CUDA(cudaGetLastError());
    enforceInsulation<<<gridSize, blockSize>>>(d_u, nx, ny);
    CHECK_CUDA(cudaGetLastError());
    computeAlphaMatrix<<<gridSize, blockSize>>>(d_u, d_alphaMatrix, nx, ny);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaGetLastError());
    double E0 = thermalEnergy(h_u, nx, ny);
    double u_inf = E0/((nx-2)*(ny-2)); // exact steady-state solution for insulated boundaries is the average of the initial energy
    double dev0 = maxDeviation(h_u, u_inf, nx, ny); // initial deviation from steady state

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    std::cout << "Initialization time: " << milliseconds << " ms\n";

    std::ofstream times;
    if(SAVESNAPSHOT){
        times.open("data/snapshot_times.txt");
        saveSnapshot(h_u, size, "data/snapshot_0000000.bin");
        times << 0 << " " << 0.0 << "\n";
    }

    CHECK_CUDA(cudaEventRecord(start));
    double nextSave = 1.0;
    // Step 2: Time stepping
    for(int n = 0; n < maxSteps; n++){
        computeAlphaMatrix<<<gridSize, blockSize>>>(d_u, d_alphaMatrix, nx, ny);
        timeStepping<<<gridSize, blockSize>>>(d_u, d_u_new, d_alphaMatrix, rx, ry, nx, ny);
        enforceInsulation<<<gridSize, blockSize>>>(d_u_new, nx, ny);
        
        // Swap pointers
        std::swap(d_u, d_u_new);

        // save snapshots
        if(SAVESNAPSHOT){
            if(n+1 >= nextSave || n == maxSteps - 1){
                CHECK_CUDA(cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost));
                char name[64]; std::snprintf(name, sizeof(name), "data/snapshot_%07d.bin", n+1);
                saveSnapshot(h_u, size, name);
                times << n+1 << " " << (n+1) * dt << "\n";
                nextSave *= 1.05;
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
    double dev_final = maxDeviation(h_u, u_inf, nx, ny);
    std::cout << "max deviation: " << dev_final << " K, ratio: " << dev_final / dev0 << ", converged: " << (dev_final < 1e-4 * dev0) << "\n";
    double E_final = thermalEnergy(h_u, nx, ny);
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