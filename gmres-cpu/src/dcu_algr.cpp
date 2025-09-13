#include "gmres.hpp"
#include "dcu_algr.hpp"

#include "hip/hip_runtime.h"
#include <hip/hip_runtime.h>

__global__ void calculateNorm_kernel(const double* vec, uint N, double *o) {
    __shared__ double reduction[NORM_BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;
    reduction[tid] = (i < N) ? vec[i] * vec[i] : 0.0f;
    
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            reduction[tid] += reduction[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        o[blockIdx.x] = reduction[0];
    }
}
double calculateNorm_dcu(const double* vec, double* d_partial_sums, double *h_partial_sums, uint N) {
    dim3 threadsPerBlock(NORM_BLOCK_SIZE); 
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x);

    double total_sum = 0.0f;    

    calculateNorm_kernel<<<blocksPerGrid, threadsPerBlock>>>(vec, N, d_partial_sums);


    /* Add overlapping by async*/
    hipMemcpy(h_partial_sums, d_partial_sums, blocksPerGrid.x * sizeof(double), hipMemcpyDeviceToHost);

    for(int i = 0; i < blocksPerGrid.x; i++) {
        total_sum += h_partial_sums[i];
    }

    return std::sqrt(total_sum);
}

__global__ void spmv_kernel_v1(const uint* rowPtr, const uint* colInd, const double* values,
          const double* x, double* y, uint numRows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if(row < numRows) {
        double sum = 0;
        for(uint j = rowPtr[row]; j < rowPtr[row+1]; ++j) {
            sum += values[j] * x[colInd[j]];
        }
        y[row] = sum;            
    }

}

void spmv_dcu(const uint* d_rowPtr, const uint* d_colInd, const double* d_values,
          const double* d_x, double* d_y, uint numRows) {
    dim3 threadsPerBlock(256); 
    dim3 blocksPerGrid((numRows + threadsPerBlock.x - 1) / threadsPerBlock.x);
    spmv_kernel_v1<<<blocksPerGrid, threadsPerBlock>>>(d_rowPtr, d_colInd, d_values, d_x, d_y, numRows);
}

#define VEC_THREAD_LABOUR 4
/*
 * We use 'stride' strategy, each thread take care of number of `VEC_THREAD_LABOUR` elements,
 * and each block take care of number of `blockDim.x * VEC_THREAD_LABOUR` elements
 */
__global__ void daxpy_kernel(double alpha, const double* x, double* y, uint N) {
    int i;
    unsigned int block_st = (blockDim.x * blockIdx.x) * VEC_THREAD_LABOUR;

    for(
        i = block_st + threadIdx.x; 
        i < block_st + blockDim.x * VEC_THREAD_LABOUR && i < N; 
        i += blockDim.x
    ) {
        y[i] += alpha * x[i];
    }
}

void daxpy_dcu(double alpha, const double* x, double* y, uint N) {
    dim3 threadsPerBlock(256); 
    dim3 blocksPerGrid((N + (threadsPerBlock.x * VEC_THREAD_LABOUR) - 1) / 
                            (threadsPerBlock.x * VEC_THREAD_LABOUR) );

    daxpy_kernel<<<blocksPerGrid, threadsPerBlock>>>(alpha, x, y, N);
}

__global__ void dscal_kernel(double alpha, double* x, uint N) {
    int i;
    unsigned int block_st = (blockDim.x * blockIdx.x) * VEC_THREAD_LABOUR;

    for(
        i = block_st + threadIdx.x; 
        i < block_st + blockDim.x * VEC_THREAD_LABOUR && i < N; 
        i += blockDim.x
    ) {
        x[i] *= alpha;
    }
}

void dscal_dcu(double alpha, double* x, uint N) {
    dim3 threadsPerBlock(256); 
    dim3 blocksPerGrid((N + (threadsPerBlock.x * VEC_THREAD_LABOUR) - 1) / 
                            (threadsPerBlock.x * VEC_THREAD_LABOUR) );
    dscal_kernel<<<blocksPerGrid, threadsPerBlock>>>(alpha, x, N);
}