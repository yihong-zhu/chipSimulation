#include "fom_gpu.h"
#include "params.h"
#include "physics.h" 

__global__ void initializeGrid(double* u) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < nx && j < ny) {
        double x = (i - 0.5) * dx - L / 2;
        double y = (j - 0.5) * dy - H / 2;
        u[i + j * nx] = 300.0 + 100.0 * exp(-(x*x + y*y) / (2.0 * sigma * sigma));
    }
}

__global__ void computeAlphaMatrix(const double* u, double* alphaMatrix) {
    // u is size nx * ny, alphaMatrix is size nx * ny
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        alphaMatrix[i + j * nx] = alpha(u[i + j * nx]);
    }
}

__global__ void enforceInsulation(double* u) {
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

__global__ void timeStepping(double* u, double* u_new, double* alphaMatrix, double rx, double ry) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    // only compute on interior points, skip boundaries
    if (i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1) {
        // Compute fluxes through each face of each cell cell (without scaling of dx or dy)
        double F_right  = faceFlux(u[i + j*nx],     u[i+1 + j*nx],   alphaMatrix[i + j*nx],     alphaMatrix[i+1 + j*nx]);
        double F_left   = faceFlux(u[i-1 + j*nx],   u[i + j*nx],     alphaMatrix[i-1 + j*nx],   alphaMatrix[i + j*nx]);
        double F_top    = faceFlux(u[i + j*nx],     u[i + (j+1)*nx], alphaMatrix[i + j*nx],     alphaMatrix[i + (j+1)*nx]);
        double F_bottom = faceFlux(u[i + (j-1)*nx], u[i + j*nx],     alphaMatrix[i + (j-1)*nx], alphaMatrix[i + j*nx]);

        // Compute flux divergence on the fly and update u_new
        u_new[i + j * nx] = u[i + j * nx] + rx * (F_right - F_left) + ry * (F_top - F_bottom);
    }
}