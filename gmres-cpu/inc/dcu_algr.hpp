#ifndef DCU_ALGR
#define DCU_ALGR

#include <stdio.h>
#include <assert.h>
#include <iostream>
#include <vector>
#include <tuple>
#include <cmath>
#include <cassert>
#include <chrono>
#include <cassert>

#include <hipsparse.h>
#include "sparseMatrix.hpp"

#define GPU_DEV __device__
#define GPU_KER __global__
// HIP 的 shuffle 没有 mask 版本（旧 ROCm），用无 mask 版本替代
#define GPU_SYNCWARP(mask) /* no-op on HIP */
template<typename T>
    __device__ inline T SHFL_DOWN(unsigned /*mask*/, T val, int offset) {
    return __shfl_down(val, offset);
}
using warp_mask_t = unsigned;
static constexpr warp_mask_t FULL_WARP_MASK = 0xffffffffu;

// Don't Change !!
#define WARP_SIZE 64
#define NUM_SM 120

template<typename T> struct Plus {
  GPU_DEV inline T operator()(const T& a, const T& b) const { return a + b; }
  static __host__ __device__ constexpr T identity(){ return T(0); }
};

const double REORTHOGONALIZE_THRESHOLD = 0.05;

/*
 * We assume NORM_BLOCK_SIZE and DOTPRODUCT_BLOCK_SIZE
 * be power of 2
 */
const int MAX_BLOCK_SIZE = 256;
const int NORM_BLOCK_SIZE = 256;
const int DOTPRODUCT_BLOCK_SIZE = 256;

const int RESTART_TIMES = 20;  // 禁止修改

void dscal_dcu(double alpha, double* x, uint N);

void daxpy_dcu(double alpha, const double* x, double* y, uint N);

void batched_daxpy_dcu(
    const double* alphas, 
    const double* mat_x, 
    double* y, 
    uint N, uint col
);

void spmv_dcu(const uint* d_rowPtr, const uint* d_colInd, const double* d_values,
          const double* d_x, double* d_y, uint numRows, uint numCols, uint nnz, 
          hipsparseDnVecDescr_t vecX, hipsparseDnVecDescr_t vecY, void* dBuffer,
          hipsparseHandle_t handle, hipsparseSpMatDescr_t matA);

double calculateNorm_dcu(const double* vec, double* d_partial_sums, double *h_partial_sums, uint N);

void rotation2_dcu(uint Am, double *H, double *cs, double *sn, double *s, uint i);

void dcopy_dcu(const double* src, double* dst, uint N);

void sovlerTri_dcu(int Am, int i, double *H, double *s);

double dotProduct_dcu(const double* x, const double* y, double* d_partial_sums, double *h_partial_sums, uint N);

void dfill_dcu(double *s, double val,int N);

void orthogonalize_steps_dcu(
    double* d_r0, const double* V, 
    double* dp_buffer_1, double* dp_buffer_2,
    double* alphas, double* d_tmp_H, double* h_tmp_H,
    double* H, int N, int steps
);

void dotProduct_dcu_v2(
    const double* __restrict__ x, const double* __restrict__ y, 
    double * __restrict__ buffer_1, double* __restrict__ buffer_2, 
    double* o1, double *o2, const uint N
);


template<typename T, typename Op> 
__device__ inline T warp_reduce(T val, Op op) {
    T other;
    #pragma unroll
    for(int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        other = __shfl_down(val, offset);
        val =  op(val, other);
    }
    // Only lane 0 return final results
    return val;
}

template<typename T, typename Op>
__device__ inline T block_reduce(T val, Op op) {
    // We assume maxium number of warps inside a block less than 32
    // Wich means 32 *64 = 1024 threads
    __shared__ T s_warp_sum[32];

    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    

    val = warp_reduce(val, op);

    if(lane == 0) {
        s_warp_sum[warp_id] = val;
    }
    __syncthreads();


    if(warp_id == 0) {    
        val = (threadIdx.x < (blockDim.x + WARP_SIZE -1) / WARP_SIZE ) ? s_warp_sum[threadIdx.x] : Op::identity();
        val = warp_reduce(val, op);
    } 

    // Only thread 0 have final results;
    return val;
}

// block_reduce_256 targeted at block size of 256
template<typename T, typename Op>
__device__ inline T block_reduce_256(T val, Op op) {
    // We assume maxium number of warps inside a block less than 32
    // Wich means 32 *64 = 1024 threads
    __shared__ T s_warp_sum[4];

    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    T other;

    

    val = warp_reduce(val, op);

    if(lane == 0) {
        s_warp_sum[warp_id] = val;
    }
    __syncthreads();

    // All in warp 0
    if (threadIdx.x < 4) {
        val = s_warp_sum[threadIdx.x];

        #pragma unroll
        for(int offset = 2; offset > 0; offset >>= 1) {
            other = __shfl_down(val, offset);
            val = op(val, other);
        }
    }

    return val;
}
#endif
