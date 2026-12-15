
#include <iostream>
#include <Eigen/Dense>
#include <Eigen/SVD>
#include "pod.h"
#include "pod_gpu.h"

static void SVDTruncation(Eigen::MatrixXd& U, Eigen::VectorXd& sigma, double threshold){
    // SVD truncation
    double totalEnergy = sigma.squaredNorm();
    double cumulativeEnergy = 0.0;
    Eigen::Index r = 0;
    while(cumulativeEnergy / totalEnergy < threshold && r < sigma.size()){
        cumulativeEnergy += sigma(r) * sigma(r);
        r++;
    }
    U.conservativeResize(Eigen::NoChange, r);
    sigma.conservativeResize(r);
}

void POD(const Eigen::MatrixXd& S, const Eigen::VectorXd& uref, Eigen::MatrixXd& U, Eigen::VectorXd& sigma, double threshold, bool useGPU) {
    /*
    Compute the POD of snapshot S. 
    Input:
        S: snapshot matrix (N x m)
        uref: reference vector (N x 1)
        threshold: energy threshold for truncation
        useGPU: whether to use GPU for computation
    Output:
        U: POD basis matrix (N x r)
        sigma: singular values (r x 1)
    */

    // Compute SVD of (S - uref)
    Eigen::MatrixXd X = S.colwise() - uref;

    if(useGPU){ // GPU implementation
        U.resize(X.rows(), X.cols()); // Resize U to match the number of rows in X and columns in X
        sigma.resize(X.cols()); // number of singular values is equal to the number of columns in X
        svdGPU(X.data(), X.rows(), X.cols(), U.data(), sigma.data());
    }else{ // CPU implementation
        Eigen::BDCSVD<Eigen::MatrixXd> svd(X, Eigen::ComputeThinU);
        U = svd.matrixU();
        sigma = svd.singularValues();
    }
    SVDTruncation(U, sigma, threshold);
}