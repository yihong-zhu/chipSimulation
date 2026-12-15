#pragma once
#include <vector>
#include <Eigen/Dense>

// Local numbering: sampled cells are 0..nSample-1, their extra neighbors follow.
struct ReducedMesh{
    int nSample; // number of sampled cells
    Eigen::MatrixXd Vs; // sampled ROB, rows of V on sampledCells_neighbors (n_rm x r)
    Eigen::VectorXd uref_s; // sampled reference solution (n_rm)
    std::vector<int> sampledCells; // global interior indices of sampled cells (xi != 0)
    std::vector<int> sampledCells_neighbors; // global interior indices of sampled cells and their neighbors, sampled cells first
    Eigen::MatrixXi neighbors; // local indices (L, R, T, B) of each sampled cell's neighbors, wall side -> self (nSample x 4)
    Eigen::MatrixXd xiVs; // ECSW weights times sampled V rows, xi_e * V_e (nSample x r)
};

ReducedMesh buildReducedMesh(const Eigen::MatrixXd& V, const Eigen::VectorXd& uref, const Eigen::VectorXd& xi);

void cellResidual(const ReducedMesh& rm, const Eigen::VectorXd& q, Eigen::VectorXd& R);

void hromResidual(const ReducedMesh& rm, const Eigen::VectorXd& q, Eigen::VectorXd& Rq);

void hromStep(const ReducedMesh& rm, Eigen::VectorXd& q);
