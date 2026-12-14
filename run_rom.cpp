#include <iostream>
#include <Eigen/Dense>
#include "pod.h"
#include "IoData.h"

int main() {
    // build snapshot matrix S
    std::string timesFile = "data/snapshot_times.txt";
    Eigen::MatrixXd S = buildSnapshotMatrix(timesFile);

    // build reference vector uref
    Eigen::VectorXd uref = S.rowwise().mean();
    double threshold = 1 - 1e-7;

    Eigen::MatrixXd U; // POD basis matrix
    POD(S, uref, U, threshold);

    std::cout << "POD completed." << std::endl;
    std::cout << "U matrix: " << U.rows() << " x " << U.cols() << std::endl;
    std::cout << "|U^T U|: " << (Eigen::MatrixXd::Identity(U.cols(), U.cols()) - U.transpose() * U).norm() << std::endl;

    return 0;
}