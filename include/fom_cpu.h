#pragma once
#include <Eigen/Dense>

void initializeGrid(Eigen::MatrixXd& u);

void computeAlphaMatrix(const Eigen::MatrixXd& u, Eigen::MatrixXd& alpha_matrix);

void enforceInsulation(Eigen::MatrixXd& u);

void timeStepping(Eigen::MatrixXd& u, Eigen::MatrixXd& u_new, Eigen::MatrixXd& alpha_matrix);