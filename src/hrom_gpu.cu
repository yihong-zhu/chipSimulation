#include "hrom_gpu.h"
#include "cuda_check.h"
#include "physics.h"

ReducedMeshGPU uploadReducedMesh(const ReducedMesh& rm){
    /*
    Copy the reduced mesh to the GPU. Eigen matrices are column-major, so the device arrays use the same layout

    Inputs:
        rm (ReducedMesh): reduced mesh from buildReducedMesh.

    Outputs:
        ReducedMeshGPU: sizes on the host, device pointers to Vs, uref_s, neighbors and xiVs.
    */
    ReducedMeshGPU rmGPU;
    rmGPU.nSample = rm.nSample;
    rmGPU.nMesh = rm.sampledCells_neighbors.size();
    rmGPU.r = rm.Vs.cols();

    CHECK_CUDA(cudaMalloc(&rmGPU.Vs, rm.Vs.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&rmGPU.uref_s, rm.uref_s.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&rmGPU.neighbors, rm.neighbors.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&rmGPU.xiVs_transpose, rm.xiVs.size() * sizeof(double)));

    CHECK_CUDA(cudaMemcpy(rmGPU.Vs, rm.Vs.data(), rm.Vs.size() * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(rmGPU.uref_s, rm.uref_s.data(), rm.uref_s.size() * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(rmGPU.neighbors, rm.neighbors.data(), rm.neighbors.size() * sizeof(int), cudaMemcpyHostToDevice));

    // copy the transpose of xiVs, and treat it as a column-major matrix to match the column-major layout on the device
    Eigen::MatrixXd xiVs_transpose = rm.xiVs.transpose();
    CHECK_CUDA(cudaMemcpy(rmGPU.xiVs_transpose, xiVs_transpose.data(), xiVs_transpose.size() * sizeof(double), cudaMemcpyHostToDevice)); 

    return rmGPU;
}

void freeReducedMeshGPU(ReducedMeshGPU& rmGPU){
    /*
    Free the device arrays of a reduced mesh.

    Inputs:
        rmGPU (ReducedMeshGPU): reduced mesh returned by uploadReducedMesh.

    Outputs:
        None.
    */
    CHECK_CUDA(cudaFree(rmGPU.Vs));
    CHECK_CUDA(cudaFree(rmGPU.uref_s));
    CHECK_CUDA(cudaFree(rmGPU.neighbors));
    CHECK_CUDA(cudaFree(rmGPU.xiVs_transpose));
}

__device__ void hromStep(const ReducedMeshGPU& rm, double* q, double dt, double* shmem){
    // one step of HROM integration on the GPU
    double* u_s = shmem; // shared memory for u_s
    double* alpha_s = shmem + rm.nMesh; // shared memory for alpha_s
    double* R = shmem + 2*rm.nMesh; // shared memory for R

    // phase 1: state and diffusivity on level 1 reduced mesh
    // neighboring threads touch neighboring cells, which is good for memory coalescing
    for(int m=threadIdx.x; m<rm.nMesh; m+=blockDim.x){ // blockDim.x = 256
        double u = rm.uref_s[m];
        for(int k=0; k<rm.r; ++k){
            u += rm.Vs[m + k*rm.nMesh] * q[k]; // Vs copied from Eigen, so column major, so Vs[m + k*nMesh] is the correct indexing
        }
        u_s[m] = u;
        alpha_s[m] = alpha(u); // compute alpha(u) for all reduced mesh cells
    }
    __syncthreads();

    // phase 2: compute residual at level 0 cells
    // Similarily, neighboring threads touch neighboring cells, which is good for memory coalescing
    for(int e = threadIdx.x; e<rm.nSample; e+=blockDim.x){
        int iL = rm.neighbors[e];                // left cell index
        int iR = rm.neighbors[e + rm.nSample];   // right cell index
        int iT = rm.neighbors[e + 2*rm.nSample]; // top cell index
        int iB = rm.neighbors[e + 3*rm.nSample]; // bottom cell index

        R[e] = cellFluxDiv(u_s[e], u_s[iL], u_s[iR], u_s[iT], u_s[iB], alpha_s[e], alpha_s[iL], alpha_s[iR], alpha_s[iT], alpha_s[iB]);
    }
    __syncthreads();

    // phase 3: compute reduced residual
    // Again, neighboring threads touch neighboring reduced coordinates, which is good for memory coalescing
    for(int k=threadIdx.x; k<rm.r; k+=blockDim.x){
        double Rq = 0.0;
        for(int e=0; e<rm.nSample; e++){
            Rq += rm.xiVs_transpose[k + e*rm.r] * R[e];
        }
        q[k] += dt * Rq; // update reduced coordinates
    }
    __syncthreads();
}

__global__ void hromMultiStepKernel(const ReducedMeshGPU rm, double* q, double dt, int nSteps){
    extern __shared__ double shmem[];
    double* q_s = shmem + 2*rm.nMesh + rm.nSample; 

    for(int k=threadIdx.x; k<rm.r; k+=blockDim.x){
        q_s[k] = q[k]; // copy reduced coordinates to shared memory
    }
    __syncthreads();

    for(int step=0; step<nSteps; ++step){
        hromStep(rm, q_s, dt, shmem);
    }

    for(int k=threadIdx.x; k<rm.r; k+=blockDim.x){
        q[k] = q_s[k]; // copy updated reduced coordinates back to global memory
    }
}

void hromStepGPU(const ReducedMeshGPU& rmGPU, double* q, double dt, int nSteps){
    /*
    Perform nSteps of HROM integration on the GPU.

    Inputs:
        rmGPU (ReducedMeshGPU): reduced mesh on the GPU.
        q (double*): reduced coordinates on the GPU.
        dt (double): time step size.
        nSteps (int): number of steps to perform.

    Outputs:
        None. The reduced coordinates q are updated in place.
    */
    int threadsPerBlock = 256;
    int sharedMemSize = (2 * rmGPU.nMesh + rmGPU.nSample + rmGPU.r) * sizeof(double); // u_s, alpha_s, R, q_s
    hromMultiStepKernel<<<1, threadsPerBlock, sharedMemSize>>>(rmGPU, q, dt, nSteps);
}