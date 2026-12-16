#pragma once
#include <Eigen/Dense>

Eigen::VectorXd solveNNLSGPU(const Eigen::MatrixXd& C, const Eigen::VectorXd& d);