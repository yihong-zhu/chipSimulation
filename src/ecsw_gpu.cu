#include <cublas_v2.h>
#include <Eigen/Dense>
#include "nnls.h"
#include "ecsw_gpu.h"
#include "cuda_check.h"
#include <chrono>
#include "params.h"

// Lawson-Hanson NNLS with the gradient w = C^T (d - Cx) computed on the GPU using cuBLAS
// Everything else stays on the CPU. 

class NNLSGPU : public Eigen::NNLS<Eigen::MatrixXd> {
    public:
        NNLSGPU(const Eigen::MatrixXd& C) : Eigen::NNLS<Eigen::MatrixXd>(C, -1, 0.0, ecsw_tol) {
            CHECK_CUBLAS(cublasCreate(&handle));
            CHECK_CUDA(cudaMalloc(&d_C, C.size() * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_res, C.rows() * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_w, C.cols() * sizeof(double)));
            CHECK_CUDA(cudaMemcpy(d_C, C.data(), C.size() * sizeof(double), cudaMemcpyHostToDevice));
        }

        ~NNLSGPU() {
            CHECK_CUBLAS(cublasDestroy(handle));
            CHECK_CUDA(cudaFree(d_C));
            CHECK_CUDA(cudaFree(d_res));
            CHECK_CUDA(cudaFree(d_w));
        }

    protected:
        void _updateGradient(const Eigen::VectorXd& res) override {
            int m = _A.rows();
            int N = _A.cols();
            double one = 1.0;
            double zero = 0.0;
            CHECK_CUDA(cudaMemcpy(d_res, res.data(), m * sizeof(double), cudaMemcpyHostToDevice));
            // C is column-major m-by-N with leading dimension m, same as Eigen
            CHECK_CUBLAS(cublasDgemv(handle, CUBLAS_OP_T, m, N, &one, d_C, m, d_res, 1, &zero, d_w, 1));
            CHECK_CUDA(cudaMemcpy(_w.data(), d_w, N * sizeof(double), cudaMemcpyDeviceToHost));
        }

        cublasHandle_t handle;
        double* d_C;   // device pointer for matrix C
        double* d_res; // device pointer for residual vector res
        double* d_w;   // device pointer for gradient vector w
};

Eigen::VectorXd solveNNLSGPU(const Eigen::MatrixXd& C, const Eigen::VectorXd& d) {
    NNLSGPU nnls(C);
    auto start_time = std::chrono::high_resolution_clock::now();
    nnls.solve(d);
    auto end_time = std::chrono::high_resolution_clock::now();
    std::cout << "GPU ECSW NNLS time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count() << " ms\n";
    return nnls.x();
}