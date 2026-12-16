#include <Eigen/Dense>
#include "nnls.h"
#include "ecsw.h"
#include "hrom.h"
#include "ecsw_gpu.h"
#include "params.h"
#include <chrono>

Eigen::MatrixXd buildTrainingMatrix(const ReducedMesh& rmFull, const Eigen::MatrixXd& V, const Eigen::MatrixXd& Q){
    /*
    ECSW training matrix C. Block k (r rows) is C_k = V^T diag(R(uref + V q_k)),
    so column e of block k is c_e^(k) = V_e^T R_e(uref + V q_k), and C * 1 stacks the Galerkin reduced residuals.

    Inputs:
        rmFull (ReducedMesh): Galerkin reduced mesh (all cells, xi = 1), whose local order equals the global order.
        V (Eigen::MatrixXd): POD basis on the interior cells (Ne x r).
        Q (Eigen::MatrixXd): training reduced coordinates, q_k = V^T (u_k - uref) (r x Ns).

    Outputs:
        Eigen::MatrixXd: training matrix C (r*Ns x Ne).
    */
    int Ne = V.rows(); // number of mesh entities (interior cells)
    int r = V.cols(); // reduced dimension
    int Ns = Q.cols(); // number of training snapshots

    Eigen::MatrixXd C(r * Ns, Ne);
    // NUMA (Non-Uniform Memory Access) first touch: a page is placed in the memory of the socket whose thread writes it first.
    // Same static column split as the NNLS gradient loop, so each thread later reads its columns locally.
    #pragma omp parallel for
    for(int e=0; e<Ne; e++){
        C.col(e).setZero();
    }

    Eigen::VectorXd R;
    for(int k = 0; k < Ns; k++){ // build row blocks of C, each row block is r-by-Ne
        cellResidual(rmFull, Q.col(k), R); // build R = R(u_ref + Vq_k) at all cells, in local order (same as global order for rmFull)
        C.middleRows(k * r, r) = V.transpose() * R.asDiagonal(); // block k of C is V^T diag(R(uref + V q_k))
    }
    return C;
}

Eigen::VectorXd trainECSW(const Eigen::MatrixXd& C){
    /*
    Train ECSW weights xi by solving the non-negative least squares problem:
        min_xi ||C xi - d||_2^2 s.t. xi >= 0
    where d = C * 1 (the Galerkin reduced residuals at the training snapshots).

    Inputs:
        C (Eigen::MatrixXd): training matrix (r*Ns x Ne).

    Outputs:
        Eigen::VectorXd: ECSW weights xi (Ne).
    */
    int Ne = C.cols(); // number of mesh entities (interior cells)
    Eigen::VectorXd d = C * Eigen::VectorXd::Ones(Ne); // Galerkin reduced residuals at training snapshots

    // Solve non-negative least squares problem using Eigen's NNLS solver
    Eigen::VectorXd xi;
    if(useGPU){
        xi = solveNNLSGPU(C, d);
    }else{
        Eigen::NNLS<Eigen::MatrixXd> nnls(C, -1, 0.0, ecsw_tol);
        auto start_time = std::chrono::high_resolution_clock::now();
        nnls.solve(d);
        auto end_time = std::chrono::high_resolution_clock::now();
        std::cout << "CPU ECSW NNLS training time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count() << " ms\n";
        xi = nnls.x();
    }

    return xi;
}