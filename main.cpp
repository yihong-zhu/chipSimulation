#include <iostream>
#include <vector>
#include <cmath>
#include <Eigen/Dense>
#include <chrono>
#include <omp.h>

#define alpha300 8.8e-5

void initializeGrid(Eigen::MatrixXd& u, double dx, double dy, double L, double H, double sigma) {
    for (int j = 0; j < u.cols(); ++j) {        // column-major: j outer
        for (int i = 0; i < u.rows(); ++i) {    // i inner, contiguous in memory
            double x = (i - 0.5) * dx - L / 2;     // offset from domain center
            double y = (j - 0.5) * dy - H / 2;
            u(i, j) = 300.0 + 100.0 * std::exp(-(x*x + y*y) / (2*sigma*sigma));
        }
    }
}

double alpha(double u){
    return alpha300 * std::pow(300.0 / u, 4.0/3.0);
}

void computeAlphaMatrix(const Eigen::MatrixXd& u, Eigen::MatrixXd& alpha_matrix) {
    #pragma omp parallel for
    for (int j = 0; j < u.cols(); ++j) {
        for (int i = 0; i < u.rows(); ++i) {
            alpha_matrix(i, j) = alpha(u(i, j));
        }
    }
}

double fluxDiv(const Eigen::MatrixXd& u, const Eigen::MatrixXd& alpha_matrix, int i, int j, double dx, double dy) {
    double alpha_right = 0.5 * (alpha_matrix(i, j) + alpha_matrix(i+1, j));
    double alpha_left = 0.5 * (alpha_matrix(i-1, j) + alpha_matrix(i, j));
    double alpha_top = 0.5 * (alpha_matrix(i, j) + alpha_matrix(i, j+1));
    double alpha_bottom = 0.5 * (alpha_matrix(i, j-1) + alpha_matrix(i, j));

    double F_right = alpha_right * (u(i+1, j) - u(i, j)) / dx; // right face
    double F_left = alpha_left * (u(i, j) - u(i-1, j)) / dx;   // left face
    double F_top = alpha_top * (u(i, j+1) - u(i, j)) / dy;     // top face
    double F_bottom = alpha_bottom * (u(i, j) - u(i, j-1)) / dy; // bottom face

    return (F_right - F_left) / dx + (F_top - F_bottom) / dy;
}

void enforceInsulation(Eigen::MatrixXd& u) {
    // enforce insulation boundary conditions
    for (int j = 0; j < u.cols(); ++j) {
        u(0, j) = u(1, j); // left boundary
        u(u.rows() - 1, j) = u(u.rows() - 2, j); // right boundary
    }
    for (int i = 0; i < u.rows(); ++i) {
        u(i, 0) = u(i, 1); // bottom boundary
        u(i, u.cols() - 1) = u(i, u.cols() - 2); // top boundary
    }
}

void timeStepping(Eigen::MatrixXd& u, Eigen::MatrixXd& u_new, Eigen::MatrixXd& alpha_matrix, double dx, double dy, double dt, int nx, int ny) {
    computeAlphaMatrix(u, alpha_matrix); // compute alpha matrix based on current u

    #pragma omp parallel for
    for (int j = 1; j < ny-1; j++) {
        for (int i = 1; i < nx-1; i++) {
            u_new(i, j) = u(i, j) + dt * fluxDiv(u, alpha_matrix, i, j, dx, dy); // update u_new based on flux divergence
            
        }
    }
    enforceInsulation(u_new); // enforce insulation boundary conditions at end of each step

    u.swap(u_new); // update u with new values
}

double thermalEnergy(const Eigen::MatrixXd& u) {
    double sum = 0.0;
    for (int j = 1; j < u.cols() - 1; j++) {
        for (int i = 1; i < u.rows() - 1; i++) {
            sum += u(i, j);
        }
    }
    return sum;
}

bool isClose(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) < tol;
}

bool converged(const Eigen::MatrixXd& u, double u_inf, double dev0, double reltol = 1e-4) {
    auto interior = u.block(1, 1, u.rows() - 2, u.cols() - 2);
    double dev = (interior.array() - u_inf).abs().maxCoeff();
    return dev < reltol * dev0;
}

bool checkBoundaryConditions(const Eigen::MatrixXd& u) {
    // Check left and right boundaries
    for (int j = 0; j < u.cols(); ++j) {
        bool leftBoundary = isClose(u(0, j), u(1, j));
        bool rightBoundary = isClose(u(u.rows() - 1, j), u(u.rows() - 2, j));
        if (!leftBoundary || !rightBoundary) {
            std::cout << "Boundary condition violated at column " << j << ": "
                      << "left = " << u(0, j) << ", left neighbor = " << u(1, j)
                      << ", right = " << u(u.rows() - 1, j) << ", right neighbor = " << u(u.rows() - 2, j) << "\n";
            return false; // left or right boundary condition violated
        }
    }
    // Check top and bottom boundaries
    for (int i = 0; i < u.rows(); ++i) {
        bool bottomBoundary = isClose(u(i, 0), u(i, 1));
        bool topBoundary = isClose(u(i, u.cols() - 1), u(i, u.cols() - 2));
        if (!bottomBoundary || !topBoundary) {
            std::cout << "Boundary condition violated at row " << i << ": "
                      << "bottom = " << u(i, 0) << ", bottom neighbor = " << u(i, 1)
                      << ", top = " << u(i, u.cols() - 1) << ", top neighbor = " << u(i, u.cols() - 2) << "\n";
            return false; // top or bottom boundary condition violated
        }
    }
    return true; // all boundary conditions satisfied
}

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    double L = 1.0; // length of domain
    double H = 0.1; // height of domain
    int nx = 1002; // number of grid points in x direction
    int ny = 102; // number of grid points in y direction
    double dx = L/(nx-2); // grid spacing in x direction
    double dy = H/(ny-2); // grid spacing in y direction
    double dt = 0.8 * 1/(2*alpha300) * std::pow(1/dx/dx + 1/dy/dy, -1); // time step size based on stability condition
    
    std::cout << "dt: " << dt << "\n";

    Eigen::MatrixXd alpha_matrix(nx, ny);
    Eigen::MatrixXd u(nx, ny);
    Eigen::MatrixXd u_new(nx, ny);
    u_new.setZero(); // initialize u_new to zero
    double sigma = 0.1 * H; // standard deviation of the Gaussian distribution

    auto start = std::chrono::high_resolution_clock::now();
    // Step 1: Initialize the grid with a Gaussian distribution
    initializeGrid(u, dx, dy, L, H, sigma);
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
        timeStepping(u, u_new, alpha_matrix, dx, dy, dt, nx, ny);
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

    std::cout << "relative energy change: " << (thermalEnergy(u) - E0) / E0 << "\n";
    
    return 0;
}