#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <nvtx3/nvToolsExt.h>
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <iomanip>

// 矩阵大小 (1024 x 1024)
const int N = 1024;
// 块大小 (16 x 16)
const int BLOCK_SIZE = 16;

// 错误检查宏
#define CHECK_CUDA(call) \
    { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
            exit(1); \
        } \
    }

// 1. Naive 矩阵乘法 (未优化)
// 直接从全局内存读取，每次计算都需多次访问全局内存
__global__ void matrixMulNaive(const float* A, const float* B, float* C, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < width && col < width) {
        float sum = 0.0f;
        for (int k = 0; k < width; ++k) {
            sum += A[row * width + k] * B[k * width + col];
        }
        C[row * width + col] = sum;
    }
}

// 2. Shared Memory 矩阵乘法 (优化版)
// 利用共享内存分块 (Tiling) 减少全局内存带宽压力
__global__ void matrixMulShared(const float* A, const float* B, float* C, int width) {
    // 声明共享内存
    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    int row = by * BLOCK_SIZE + ty;
    int col = bx * BLOCK_SIZE + tx;

    float sum = 0.0f;

    // 循环遍历所有分块
    for (int m = 0; m < (width / BLOCK_SIZE); ++m) {
        // 将数据从全局内存加载到共享内存
        // 这里的 A 访问是合并的 (coalesced)，B 也是
        s_A[ty][tx] = A[row * width + (m * BLOCK_SIZE + tx)];
        s_B[ty][tx] = B[(m * BLOCK_SIZE + ty) * width + col];

        // 确保所有线程都加载完毕
        __syncthreads();

        // 在共享内存中计算
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            sum += s_A[ty][k] * s_B[k][tx];
        }

        // 确保计算完毕再加载下一块
        __syncthreads();
    }

    if (row < width && col < width) {
        C[row * width + col] = sum;
    }
}

void initMatrix(std::vector<float>& mat, int size) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    for (int i = 0; i < size * size; ++i) {
        mat[i] = dis(gen);
    }
}

void verifyResult(const std::vector<float>& h_C, const std::vector<float>& h_C_ref, int size) {
    float max_diff = 0.0f;
    for (int i = 0; i < size * size; ++i) {
        float diff = std::abs(h_C[i] - h_C_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    std::cout << "Max difference: " << max_diff << (max_diff < 1e-4 ? " [PASS]" : " [FAIL]") << std::endl;
}

int main() {
    size_t bytes = N * N * sizeof(float);
    std::vector<float> h_A(N * N);
    std::vector<float> h_B(N * N);
    std::vector<float> h_C_naive(N * N);
    std::vector<float> h_C_shared(N * N);

    initMatrix(h_A, N);
    initMatrix(h_B, N);

    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, bytes));
    CHECK_CUDA(cudaMalloc(&d_B, bytes));
    CHECK_CUDA(cudaMalloc(&d_C, bytes));

    // 使用 NVTX 标记内存拷贝阶段
    nvtxRangePush("Memory Copy H2D");
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
    nvtxRangePop();

    dim3 threads(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocks(N / BLOCK_SIZE, N / BLOCK_SIZE);

    std::cout << "Matrix Size: " << N << "x" << N << std::endl;

    // --- Naive Kernel ---
    std::cout << "Running Naive Kernel..." << std::endl;
    // Warmup
    matrixMulNaive<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 使用 NVTX 标记 Naive Kernel 执行
    nvtxRangePush("Naive Kernel Execution");
    matrixMulNaive<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK_CUDA(cudaDeviceSynchronize());
    nvtxRangePop();
    
    CHECK_CUDA(cudaMemcpy(h_C_naive.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // --- Optimized Kernel ---
    std::cout << "Running Shared Memory Kernel..." << std::endl;
    // Reset output
    CHECK_CUDA(cudaMemset(d_C, 0, bytes));
    
    // Warmup
    matrixMulShared<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 使用 NVTX 标记 Optimized Kernel 执行
    nvtxRangePush("Optimized Kernel Execution");
    matrixMulShared<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK_CUDA(cudaDeviceSynchronize());
    nvtxRangePop();

    CHECK_CUDA(cudaMemcpy(h_C_shared.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // Verify
    verifyResult(h_C_shared, h_C_naive, N);

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    return 0;
}
