#pragma once

#include <Eigen/Dense>
#include "hrom.h"

struct ReducedMeshGPU{
    int nSample, nMesh, r;
    double* Vs; // sampled ROB, rows of V on sampledCells_neighbors (nMesh x r)
    double* uref_s; // nMesh, sampled reference solution
    int* neighbors; // nSample x 4, neighbors[e + d*nSample], d = 0,1,2,3 for L,R,T,B
    double* xiVs_transpose; // r x nSample, ECSW weights times sampled V rows, xi_e * V_e
};

ReducedMeshGPU uploadReducedMesh(const ReducedMesh& rm);

void freeReducedMeshGPU(ReducedMeshGPU& d_rm);

void hromStepGPU(const ReducedMeshGPU& rmGPU, double* q, double dt, int nSteps);