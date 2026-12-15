#pragma once
#include <Eigen/Dense>

double thermalEnergy(const Eigen::MatrixXd& u);

double thermalEnergy(const double* u);

double maxDeviation(const Eigen::MatrixXd& u, double u_inf);

double maxDeviation(const double* u, double u_inf);

bool converged(const Eigen::MatrixXd& u, double u_inf, double dev0, double reltol = 1e-4);

bool checkBoundaryConditions(const Eigen::MatrixXd& u);