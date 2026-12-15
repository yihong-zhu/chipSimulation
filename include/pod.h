#pragma once
#include <Eigen/Dense>

void POD(const Eigen::MatrixXd& S, const Eigen::VectorXd& uref, Eigen::MatrixXd& U, Eigen::VectorXd& sigma, double threshold, bool useGPU);