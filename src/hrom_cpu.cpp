#include <vector>
#include <Eigen/Dense>
#include "hrom.h"
#include "params.h"
#include "physics.h"

struct idx{
    int i; // grid row index (1..nx-2)
    int j; // grid column index (1..ny-2)
};

static idx cellIdx(int k){
    /*
    Convert a global interior index k = (i-1) + (j-1)*(nx-2) to grid indices (i, j).

    Inputs:
        k (int): global interior cell index.

    Outputs:
        idx: grid indices (i, j), including the ghost-cell offset.
    */
    idx index;
    index.i = k % (nx-2) + 1;
    index.j = k / (nx-2) + 1;
    return index;
}

ReducedMesh buildReducedMesh(const Eigen::MatrixXd& V, const Eigen::VectorXd& uref, const Eigen::VectorXd& xi){
    /*
    Build the reduced mesh: sampled cells (xi != 0) plus their stencil neighbors.

    Inputs:
        V (Eigen::MatrixXd): POD basis on the interior cells (N x r).
        uref (Eigen::VectorXd): reference solution on the interior cells (N).
        xi (Eigen::VectorXd): ECSW weights on all interior cells (N), zero for dropped cells.

    Outputs:
        ReducedMesh: local-numbered reduced mesh with Vs, uref_s, neighbors and xiVs.
    */
    ReducedMesh rm;
    int N = xi.size();
    std::vector<int> globalToLocal(N, -1);

    // pass 1: sampled cells get local indices 0..nSample-1
    // Level 0 reduced mesh: sampled cells only, neighbors will be added in pass 2.
    for(int k = 0; k < N; k++){
        if(xi(k) != 0.0){
            globalToLocal[k] = rm.sampledCells.size();
            rm.sampledCells.push_back(k); // sampled cell global index
            rm.sampledCells_neighbors.push_back(k); // sampled cell global index
        }
    }
    rm.nSample = rm.sampledCells.size();

    // pass 2: neighbors, appended after the sampled cells if not already present.
    // A neighbor across a wall is replaced by the cell itself: equal u and alpha give zero flux (insulation).
    // Level 1 reduced mesh: sampled cells plus their neighbors.
    rm.neighbors.resize(rm.nSample, 4);
    for(int e = 0; e < rm.nSample; e++){
        int k = rm.sampledCells[e];
        idx c = cellIdx(k);
        int left = k - 1;
        int right = k + 1;
        int bottom = k - (nx-2);
        int top = k + (nx-2);
        if(c.i == 1){
            left = k;
        }
        if(c.i == nx-2){
            right = k;
        }
        if(c.j == 1){
            bottom = k;
        }
        if(c.j == ny-2){
            top = k;
        }

        int nb[4] = {left, right, top, bottom}; // order matches cellFluxDiv(uC, uL, uR, uT, uB, ...)
        for(int d = 0; d < 4; d++){
            if(globalToLocal[nb[d]] == -1){ // if this neighbor is not in reduced mesh yet, add it
                globalToLocal[nb[d]] = rm.sampledCells_neighbors.size();
                rm.sampledCells_neighbors.push_back(nb[d]);
            }
            rm.neighbors(e, d) = globalToLocal[nb[d]];
        }
    }

    rm.Vs = V(rm.sampledCells_neighbors, Eigen::all); // Vs ordered like [centers, neighbors]
    rm.uref_s = uref(rm.sampledCells_neighbors);
    Eigen::VectorXd xi_s = xi(rm.sampledCells);
    rm.xiVs = xi_s.asDiagonal() * rm.Vs.topRows(rm.nSample); // Vs.topRows(nSample) gives the rows of V corresponding to the sampled cells centers

    return rm;
}

void cellResidual(const ReducedMesh& rm, const Eigen::VectorXd& q, Eigen::VectorXd& R){
    /*
    Per-cell residuals R_e(uref + V q) at the sampled cells, without the factor dt.
    For the Galerkin mesh (all cells, xi = 1) local = global index, so R is the full interior residual.

    Inputs:
        rm (ReducedMesh): reduced mesh from buildReducedMesh.
        q (Eigen::VectorXd): reduced coordinates (r).

    Outputs:
        R (Eigen::VectorXd): residual of each sampled cell (nSample), in local order.
    */
    R.resize(rm.nSample);
    Eigen::VectorXd u_s = rm.uref_s + rm.Vs * q;

    // alpha once per reduced-mesh cell, as the FOM does with its alpha matrix
    Eigen::VectorXd alpha_s(u_s.size());
    for(int m = 0; m < u_s.size(); m++){
        alpha_s(m) = alpha(u_s(m));
    }

    // #pragma omp parallel for
    for(int e = 0; e < rm.nSample; e++){
        int iL = rm.neighbors(e, 0);
        int iR = rm.neighbors(e, 1);
        int iT = rm.neighbors(e, 2);
        int iB = rm.neighbors(e, 3);
        R(e) = cellFluxDiv(u_s(e), u_s(iL), u_s(iR), u_s(iT), u_s(iB),
                           alpha_s(e), alpha_s(iL), alpha_s(iR), alpha_s(iT), alpha_s(iB));
    }
}

void hromResidual(const ReducedMesh& rm, const Eigen::VectorXd& q, Eigen::VectorXd& Rq){
    /*
    Hyper-reduced residual Rq = sum_e xi_e V_e^T R_e(uref + V q), without the factor dt.

    Inputs:
        rm (ReducedMesh): reduced mesh from buildReducedMesh.
        q (Eigen::VectorXd): reduced coordinates (r).

    Outputs:
        Rq (Eigen::VectorXd): reduced residual (r).
    */
    Eigen::VectorXd R;
    cellResidual(rm, q, R);

    Rq = rm.xiVs.transpose() * R;
}

void hromStep(const ReducedMesh& rm, Eigen::VectorXd& q){
    /*
    One explicit Euler step of the hyper-reduced model: q <- q + dt * Rq.

    Inputs:
        rm (ReducedMesh): reduced mesh from buildReducedMesh.
        q (Eigen::VectorXd): reduced coordinates at step n (r).

    Outputs:
        q (Eigen::VectorXd): reduced coordinates at step n+1, updated in place.
    */
    Eigen::VectorXd Rq;
    hromResidual(rm, q, Rq);
    q += dt * Rq;
}