#pragma once
#include <Eigen/Dense>
#include "hrom.h"

Eigen::MatrixXd buildTrainingMatrix(const ReducedMesh& rmFull, const Eigen::MatrixXd& V, const Eigen::MatrixXd& Q);

Eigen::VectorXd trainECSW(const Eigen::MatrixXd& C, double tol);