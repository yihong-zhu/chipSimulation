#include "fom_cpu.h"
#include <cmath>
#include "params.h"
#include "physics.h"

void initializeGrid(Eigen::MatrixXd& u) {
    for (int j = 0; j < u.cols(); ++j) {        // column-major: j outer
        for (int i = 0; i < u.rows(); ++i) {    // i inner, contiguous in memory
            double x = (i - 0.5) * dx - L / 2;     // offset from domain center
            double y = (j - 0.5) * dy - H / 2;
            u(i, j) = 300.0 + 100.0 * std::exp(-(x*x + y*y) / (2*sigma*sigma));
        }
    }
}

void computeAlphaMatrix(const Eigen::MatrixXd& u, Eigen::MatrixXd& alpha_matrix) {
    #pragma omp parallel for
    for (int j = 0; j < u.cols(); ++j) {
        for (int i = 0; i < u.rows(); ++i) {
            alpha_matrix(i, j) = alpha(u(i, j));
        }
    }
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

// static double fluxDiv(const Eigen::MatrixXd& u, const Eigen::MatrixXd& alpha_matrix, int i, int j){
//     double F_right  = faceFlux(u(i, j),   u(i+1, j), alpha_matrix(i, j),   alpha_matrix(i+1, j));
//     double F_left   = faceFlux(u(i-1, j), u(i, j),   alpha_matrix(i-1, j), alpha_matrix(i, j));
//     double F_top    = faceFlux(u(i, j),   u(i, j+1), alpha_matrix(i, j),   alpha_matrix(i, j+1));
//     double F_bottom = faceFlux(u(i, j-1), u(i, j),   alpha_matrix(i, j-1), alpha_matrix(i, j));
//     return (F_right - F_left) / (dx*dx) + (F_top - F_bottom) / (dy*dy);    
// }

static double fluxDiv(const Eigen::MatrixXd& u, const Eigen::MatrixXd& alpha_matrix, int i, int j){
    return cellFluxDiv(u(i, j), u(i-1, j), u(i+1, j), u(i, j+1), u(i, j-1),
                       alpha_matrix(i, j), alpha_matrix(i-1, j), alpha_matrix(i+1, j), alpha_matrix(i, j+1), alpha_matrix(i, j-1));  
}

void timeStepping(Eigen::MatrixXd& u, Eigen::MatrixXd& u_new, Eigen::MatrixXd& alpha_matrix) {
    computeAlphaMatrix(u, alpha_matrix); // compute alpha matrix based on current u

    #pragma omp parallel for
    for (int j = 1; j < ny-1; j++) {
        for (int i = 1; i < nx-1; i++) {
            u_new(i, j) = u(i, j) + dt * fluxDiv(u, alpha_matrix, i, j); // update u_new based on flux divergence
            
        }
    }
    enforceInsulation(u_new); // enforce insulation boundary conditions at end of each step

    u.swap(u_new); // update u with new values
}