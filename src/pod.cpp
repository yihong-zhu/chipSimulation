#include <fstream>
#include <iostream>
#include <string>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include "pod.h"
#include "IoData.h"
#include "params.h"

static Eigen::MatrixXd SVDTruncation(const Eigen::MatrixXd& S, double threshold){
    // Compute SVD of the centered snapshot matrix S (N x ns)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(S, Eigen::ComputeThinU);
    Eigen::MatrixXd U = svd.matrixU();
    Eigen::VectorXd sigma = svd.singularValues();

    // SVD truncation
    double totalEnergy = sigma.squaredNorm();
    double cumulativeEnergy = 0.0;
    Eigen::Index r = 0;
    while(cumulativeEnergy / totalEnergy < threshold && r < sigma.size()){
        cumulativeEnergy += sigma(r) * sigma(r);
        r++;
    }
    U.conservativeResize(Eigen::NoChange, r);

    return U;
}

void POD(const Eigen::MatrixXd& S, const Eigen::VectorXd& uref, Eigen::MatrixXd& U, double threshold){
    // Compute SVD of (S - uref)
    U = SVDTruncation(S.colwise() - uref, threshold);
}