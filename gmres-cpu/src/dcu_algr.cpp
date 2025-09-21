#include "gmres.hpp"
#include "dcu_algr.hpp"

#include "hip/hip_runtime.h"
#include <hip/hip_runtime.h>

__global__ void calculateNorm_kernel(const double* __restrict__ vec, const uint N, double *o) {
    __shared__ double reduction[NORM_BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;
    reduction[tid] = (i < N) ? vec[i] * vec[i] : 0.0;
    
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

    double total_sum = 0.0;    

    calculateNorm_kernel<<<blocksPerGrid, threadsPerBlock>>>(vec, N, d_partial_sums);


    /* TODO(shiver): Overlapping through async-copy*/
    hipMemcpy(h_partial_sums, d_partial_sums, blocksPerGrid.x * sizeof(double), hipMemcpyDeviceToHost);

    for(int i = 0; i < blocksPerGrid.x; i++) {
        total_sum += h_partial_sums[i];
    }

    return std::sqrt(total_sum);
}

__global__ void dotProduct_kernel(const double* __restrict__ x, const double* __restrict__ y, double* o, const uint N) {
    __shared__ double reduction[DOTPRODUCT_BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;
    reduction[tid] = (i < N) ? x[i] * y[i] : 0.0;
    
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

double dotProduct_dcu(const double* x, const double* y, double* d_partial_sums, double *h_partial_sums, uint N) {
    dim3 threadsPerBlock(DOTPRODUCT_BLOCK_SIZE); 
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x);

    double total_sum = 0.0;    

    dotProduct_kernel<<<blocksPerGrid, threadsPerBlock>>>(x, y, d_partial_sums, N);


    /* TODO(shiver): Overlapping through async-copy*/
    hipMemcpy(h_partial_sums, d_partial_sums, blocksPerGrid.x * sizeof(double), hipMemcpyDeviceToHost);

    for(int i = 0; i < blocksPerGrid.x; i++) {
        total_sum += h_partial_sums[i];
    }

    return total_sum;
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
          const double* d_x, double* d_y, uint numRows, uint numCols, uint nnz, 
          hipsparseHandle_t handle, hipsparseSpMatDescr_t matA) {
    // dim3 threadsPerBlock(256); 
    // dim3 blocksPerGrid((numRows + threadsPerBlock.x - 1) / threadsPerBlock.x);
    // spmv_kernel_v1<<<blocksPerGrid, threadsPerBlock>>>(d_rowPtr, d_colInd, d_values, d_x, d_y, numRows);

    // 创建稠密向量描述符
    hipsparseDnVecDescr_t vecX, vecY;
    hipsparseCreateDnVec(&vecX, numCols, (void*)d_x, HIP_R_64F);
    hipsparseCreateDnVec(&vecY, numRows, (void*)d_y, HIP_R_64F);

    double alpha = 1.0, beta = 0.0;

    // 查询 buffer 大小
    size_t bufferSize = 0;
    void* dBuffer = nullptr;
    hipsparseSpMV_bufferSize(handle,
                             HIPSPARSE_OPERATION_NON_TRANSPOSE,
                             &alpha,
                             matA,
                             vecX,
                             &beta,
                             vecY,
                             HIP_R_64F,
                             HIPSPARSE_MV_ALG_DEFAULT,
                             &bufferSize);

    hipMalloc(&dBuffer, bufferSize);

    // 真正执行 SpMV
    hipsparseSpMV(handle,
                  HIPSPARSE_OPERATION_NON_TRANSPOSE,
                  &alpha,
                  matA,
                  vecX,
                  &beta,
                  vecY,
                  HIP_R_64F,
                  HIPSPARSE_MV_ALG_DEFAULT,
                  dBuffer);

    // 释放资源
    hipFree(dBuffer);
    hipsparseDestroyDnVec(vecX);
    hipsparseDestroyDnVec(vecY);

}

#define VEC_THREAD_LABOUR 4
/*
 * We use 'stride' strategy, each thread take care of number of `VEC_THREAD_LABOUR` elements,
 * and each block take care of number of `blockDim.x * VEC_THREAD_LABOUR` elements
 */
__global__ void daxpy_kernel(const double alpha, const double* __restrict__ x, double* y, uint N) {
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
__global__ void daxpy_kernel_p(const double *alpha, const double* __restrict__ x, double* y, uint N) {
    int i;
    unsigned int block_st = (blockDim.x * blockIdx.x) * VEC_THREAD_LABOUR;

    for(
        i = block_st + threadIdx.x; 
        i < block_st + blockDim.x * VEC_THREAD_LABOUR && i < N; 
        i += blockDim.x
    ) {
        y[i] += alpha[0] * x[i];
    }
}

void daxpy_dcu_p(const double* alpha, const double* x, double *y, uint N) {
    dim3 threadsPerBlock(256); 
    dim3 blocksPerGrid((N + (threadsPerBlock.x * VEC_THREAD_LABOUR) - 1) / 
                            (threadsPerBlock.x * VEC_THREAD_LABOUR) );
    daxpy_kernel_p<<<blocksPerGrid, threadsPerBlock>>>(alpha, x, y, N);
}

void daxpy_dcu(const double alpha, const double* x, double* y, uint N) {
    dim3 threadsPerBlock(256); 
    dim3 blocksPerGrid((N + (threadsPerBlock.x * VEC_THREAD_LABOUR) - 1) / 
                            (threadsPerBlock.x * VEC_THREAD_LABOUR) );

    daxpy_kernel<<<blocksPerGrid, threadsPerBlock>>>(alpha, x, y, N);
}

__global__ void dscal_kernel(const double alpha, double* x, uint N) {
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

__device__ void applyRotation_device(double &dx, double &dy, double &cs, double &sn)
{
    double temp = cs * dx + sn * dy;
    dy = (-sn) * dx + cs * dy;
    dx = temp;
}

__device__ void generateRotation_device(double &dx, double &dy, double &cs, double &sn)
{
    if (dx == 0.0)
    {
        cs = 0.0;
        sn = 1.0;
    }
    else
    {
        double scale = fabs(dx) + fabs(dy);
        double norm = scale * sqrt((dx / scale) * (dx / scale) +
                                   (dy / scale) * (dy / scale));
        double alpha = (dx > 0.0) ? 1.0 : -1.0; 
        cs = fabs(dx) / norm;
        sn = alpha * dy / norm;
    }
}

__global__ void rotation2_kernel(uint Am, double *H, double *cs, double *sn, double *s, uint i)
{
    for (uint k = 0; k < i; k++)
    {
        applyRotation_device(H[k * Am + i], H[(k + 1) * Am + i], cs[k], sn[k]);
    }

    double h_i = H[i * Am + i];
    double h_ip1 = H[(i + 1) * Am + i];

    double& cs_i = cs[i];
    double& sn_i = sn[i];

    generateRotation_device(h_i, h_ip1, cs_i, sn_i);

    applyRotation_device(h_i, h_ip1, cs_i, sn_i);
    H[i * Am + i] = h_i;
    H[(i + 1) * Am + i] = h_ip1;

    applyRotation_device(s[i], s[i + 1], cs_i, sn_i);
}


void rotation2_dcu(uint Am, double *H, double *cs, double *sn, double *s, uint i) {
    rotation2_kernel<<<1, 1>>> (Am, H, cs, sn, s, i);
}

__global__ void dfill_kernel(double *s, const double val) {
    s[threadIdx.x] = val;
}

void dfill_dcu(double *s, double val,int N) {
    if (N > 32) {
        printf("dfill_dcu for N > 32 Unimplemented");
        exit(1);
    }

    dfill_kernel<<<1, N>>>(s, val);


}

__global__ void solverTri_kernel(const int Am, const int i, const double* __restrict__ H, double* s) {
    // TODO(shiver): Use __shared__ memory store `s`
    // TODO(shiver): Use hipBlas implementation
    
    for (int j = i; j >= 0; j--) {
        if (threadIdx.x == 0) {
            s[j] /= H[Am * j + j];
        }
        __syncthreads();

        int k = threadIdx.x;
        if (k < j) {
            s[k] -= H[k * Am + j] * s[j];
            k += blockDim.x;
        }
        __syncthreads();
    }
}

void sovlerTri_dcu(const int Am, const int i, const double *H, double *s) {
    if (i > 32) {
        printf("sovlerTri_dcu for i > 32 Unimplemented");
        exit(1);
    }

    // TODO (shiver): use hipBlas implementation
    if(i > 0) {
        solverTri_kernel<<<1, i>>>(Am, i, H, s);        
    } else if(i == 0) {
        solverTri_kernel<<<1, 1>>>(Am, i, H, s);        
    }

}

void dcopy_dcu(const double* src, double* dst, uint N) {
    // ============== DEBUG =================
    // for(int i = 0; i < N; i++) {
    //     dst[i] = src[i];
    // }
    // ============== DEBUG =================

    hipMemcpy(dst, src, N * sizeof(double), hipMemcpyDeviceToDevice);
}


__global__ void sum_for_H_kernel(double *vals, double * output_1, double *output_2) {
    // Unimplemented!
    
    // int tid = threadIdx.x;
    // __shared__ double reduction[NORM_BLOCK_SIZE];

    // for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) {
    //         reduction[tid] += reduction[tid + s];
    //     }
    //     __syncthreads();
    // }

    // if (tid == 0) {
    //     output_1[blockIdx.x] = reduction[0];
    // }
}

void orthogonalize_steps_dcu(
    double* d_r0, const double* V, 
    double* d_partial_sums, double* h_partial_sums,
    double* alphas, double* d_tmp_H, double* h_tmp_H,
    int N, int steps
) { 
    dim3 dotproductThreads(DOTPRODUCT_BLOCK_SIZE); 
    dim3 dotproductBlocks((N + dotproductThreads.x - 1) / dotproductThreads.x);
    dim3 dotproductReductionThreads((N + dotproductThreads.x - 1) / dotproductThreads.x);

    dim3 daxpyThreads(256); 
    dim3 daxpyBlocks((N + (daxpyThreads.x * VEC_THREAD_LABOUR) - 1) / 
                            (daxpyThreads.x * VEC_THREAD_LABOUR) );

    for (int k = 0; k <= steps; k++) {
        dotProduct_kernel<<<dotproductBlocks, dotproductThreads>>>(d_r0, V + k * N, d_partial_sums, N);
        // sum_for_H_kernel<<<1, dotproductReductionThreads>>>(d_partial_sums, -1, d_tmp_H + k, alphas + k);
        daxpy_kernel_p<<<daxpyBlocks, daxpyThreads>>>(alphas + k, V + N * k, d_r0, N);
    }

    hipMemcpy(h_tmp_H, d_tmp_H, (steps + 1) * sizeof(double), hipMemcpyDeviceToHost);

    // for (int k = 0; k <= steps; k++) {
    //     H[k * RESTART_TIMES + steps] = h_tmp_H[k];
    // }
}



__global__ void dotProduct_kernel_v2(const double* __restrict__ x, const double* __restrict__ y, double* output, const uint N) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;
    
    double val = block_reduce(g_tid < N ? x[g_tid] * y[g_tid] : 0, Plus<double>());

    if (tid == 0) {
        output[bid] = val;
    }
}

__global__ void dotProduct_reduce_kernel_v2(
    const double* __restrict__ vals, 
    double* __restrict__ output, 
    const uint N
) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;
    
    double val = block_reduce(g_tid < N ? vals[g_tid] : 0, Plus<double>());

    if (tid == 0) {
        output[bid] = val;
    }
}

__global__ void dotProduct_output_kernel(
    const double* __restrict__ buffer,
    double* __restrict__ o1, double* __restrict__ o2
) {
    *o1 = buffer[0];
    *o2 = -buffer[0];
}

/*
 * buffer: on divice; used to store reduce buffer
 * o1, o2: o1: output, o2: negative of o2
 */
void dotProduct_dcu_v2(
    const double* __restrict__ x, const double* __restrict__ y, 
    double * __restrict__ buffer_1, double* __restrict__ buffer_2, 
    double* o1, double *o2, const uint N
) {
    dim3 threads(DOTPRODUCT_BLOCK_SIZE);
    dim3 blocks(
        (N + threads.x - 1)  / threads.x
    );
    int curN = N;

    // First Dotproduct
    dotProduct_kernel_v2<<<blocks, threads>>>(x, y, buffer_1, N);
    
    // ====================== DEBUG ======================
    double a;
    hipMemcpy(&a, buffer_1, sizeof(double), hipMemcpyDeviceToHost);
    printf("DEBUG: output: %f\n", a);



    // Then reduce
    curN = blocks.x;
    blocks.x =(curN + threads.x - 1) / threads.x;

    double* tmp_p;
    double* buffer_in = buffer_1;
    double* buffer_out = buffer_2;

    if (curN == 1) {
        dotProduct_output_kernel<<<1, 1>>>(buffer_1, o1, o2); 
        return ;
    }
    while(1) {
        dotProduct_reduce_kernel_v2<<<blocks, threads>>>(buffer_in, buffer_out, curN);

        hipDeviceSynchronize();

        if(blocks.x == 1) {
            break;
        }

        tmp_p = buffer_in;
        buffer_in = buffer_out;
        buffer_out = tmp_p;

        curN = blocks.x;
        blocks.x =(curN + threads.x - 1) / threads.x;
    }

    dotProduct_output_kernel<<<1, 1>>>(buffer_out, o1, o2); 
}