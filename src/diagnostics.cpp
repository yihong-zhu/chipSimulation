#include <Eigen/Dense>
#include "diagnostics.h"
#include "params.h"
#include <iostream>
#include <cmath>

static bool isClose(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) < tol;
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

double thermalEnergy(const double* u) {
    double sum = 0.0;
    for (int j = 1; j < ny - 1; j++) {
        for (int i = 1; i < nx - 1; i++) {
            sum += u[i + j * nx];
        }
    }
    return sum;
}

double maxDeviation(const Eigen::MatrixXd& u, double u_inf) {
    auto interior = u.block(1, 1, u.rows() - 2, u.cols() - 2);
    return (interior.array() - u_inf).abs().maxCoeff();
}

double maxDeviation(const double* u, double u_inf) {
    double m = 0.0;
    for (int j = 1; j < ny - 1; j++)
        for (int i = 1; i < nx - 1; i++) 
            m = std::max(m, std::abs(u[i + j * nx] - u_inf));
    return m;
}

bool converged(const Eigen::MatrixXd& u, double u_inf, double dev0, double reltol) {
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