#include <cusolverDn.h>
#include "cuda_check.h"
#include "pod_gpu.h"
#include <cstdio>

/*
cusolverStatus_t cusolverDnDgesvd(
    cusolverDnHandle_t handle,
    signed char jobu,
    signed char jobvt,
    int m,
    int n,
    double *A,
    int lda,
    double *S,
    double *U,
    int ldu,
    double *VT,
    int ldvt,
    double *work,
    int lwork,
    double *rwork,
    int *devInfo
);
*/

void svdGPU(const double* X, int N, int m, double* U, double* sigma) {
    /*
    Thin SVD on GPU for X (N-by-m) using cuSOLVER. 
    Input:
        X (const double*): host array of size N*m
        N (int): number of rows
        m (int): number of columns
    Output:
        U (double*): host array of left singular vectors (N-by-m) 
        sigma (double*): host array of singular values (m) 
    */
    size_t bytes = N * m * sizeof(double);

    double *d_X, *d_U, *d_sigma;
    int *d_info;
    CHECK_CUDA(cudaMalloc(&d_X, bytes));
    CHECK_CUDA(cudaMalloc(&d_U, bytes));
    CHECK_CUDA(cudaMalloc(&d_sigma, m * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));

    // copy X to device for svd computation
    CHECK_CUDA(cudaMemcpy(d_X, X, bytes, cudaMemcpyHostToDevice));

    // Create cuSOLVER handle
    cusolverDnHandle_t handle;
    CHECK_CUSOLVER(cusolverDnCreate(&handle));

    int lwork;
    CHECK_CUSOLVER(cusolverDnDgesvd_bufferSize(handle, N, m, &lwork));
    double *d_work;
    CHECK_CUDA(cudaMalloc(&d_work, lwork * sizeof(double)));

    CHECK_CUSOLVER(cusolverDnDgesvd(handle, 'S', 'N', N, m, d_X, N, d_sigma, d_U, N, nullptr, m, d_work, lwork, nullptr, d_info));

    int info;
    CHECK_CUDA(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) {
        fprintf(stderr, "SVD failed with info = %d\n", info);
        exit(EXIT_FAILURE);
    }else{
        // Copy results back to host
        CHECK_CUDA(cudaMemcpy(U, d_U, bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sigma, d_sigma, m * sizeof(double), cudaMemcpyDeviceToHost));
    }
    // Clean up
    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_U));
    CHECK_CUDA(cudaFree(d_sigma));
    CHECK_CUDA(cudaFree(d_info));
    CHECK_CUDA(cudaFree(d_work));
    CHECK_CUSOLVER(cusolverDnDestroy(handle));
}
