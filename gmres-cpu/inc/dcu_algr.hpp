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

#define HIPSPARSE_CHECK(status)                                           \
    do {                                                                  \
        hipsparseStatus_t _status = (status);                             \
        if (_status != HIPSPARSE_STATUS_SUCCESS) {                        \
            std::cerr << "hipSPARSE error: " << hipsparseGetErrorString(_status) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

inline const char* hipsparseGetErrorString(hipsparseStatus_t status) {
    switch (status) {
        case HIPSPARSE_STATUS_SUCCESS:
            return "HIPSPARSE_STATUS_SUCCESS";
        case HIPSPARSE_STATUS_NOT_INITIALIZED:
            return "HIPSPARSE_STATUS_NOT_INITIALIZED";
        case HIPSPARSE_STATUS_ALLOC_FAILED:
            return "HIPSPARSE_STATUS_ALLOC_FAILED";
        case HIPSPARSE_STATUS_INVALID_VALUE:
            return "HIPSPARSE_STATUS_INVALID_VALUE";
        case HIPSPARSE_STATUS_ARCH_MISMATCH:
            return "HIPSPARSE_STATUS_ARCH_MISMATCH";
        case HIPSPARSE_STATUS_MAPPING_ERROR:
            return "HIPSPARSE_STATUS_MAPPING_ERROR";
        case HIPSPARSE_STATUS_EXECUTION_FAILED:
            return "HIPSPARSE_STATUS_EXECUTION_FAILED";
        case HIPSPARSE_STATUS_INTERNAL_ERROR:
            return "HIPSPARSE_STATUS_INTERNAL_ERROR";
        case HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED:
            return "HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
        default:
            return "Unknown hipSPARSE error";
    }
}

template<typename T> struct Plus {
  GPU_DEV inline T operator()(const T& a, const T& b) const { return a + b; }
  static __host__ __device__ constexpr T identity(){ return T(0); }
};

const double REORTHOGONALIZE_THRESHOLD = 0.3;
const int ATOMIC_REDUCE_THRESHOLD = 4;
/*
 * We assume NORM_BLOCK_SIZE and DOTPRODUCT_BLOCK_SIZE
 * be power of 2
 */
const uint BLOCK_SIZE = 512;
const uint MAX_BLOCK_SIZE = 512;
const uint NORM_BLOCK_SIZE = 512;
const uint DOTPRODUCT_BLOCK_SIZE = 512;
const uint BATCHED_AXPY_NRM2_BLOCK_SIZE = 512;

const uint MAX_BATCHED_DAXPY_BLOCK_SIZE = 1024;

const int GROUP_SIZE = 3;

const int RESTART_TIMES = 20;  // 禁止修改

const hipsparseSpMVAlg_t HIP_SPARSE_ALGR = HIPSPARSE_SPMV_ALG_DEFAULT;
// const HIP_SPARSE_ALGR = HIPSPARSE_SPMV_CSR_ALG1;
// const HIP_SPARSE_ALGR = HIPSPARSE_SPMV_CSR_ALG2;

template<typename T>
void dscal_dcu(T alpha, T* x, uint N);

template<typename T>
void daxpy_dcu(T alpha, const T* x, T* y, uint N);

template<typename T>
void batched_daxpy_dcu(
    const T scale,
    const T* alphas, 
    const T* mat_x, 
    T* y, 
    uint N, uint col
);

template<typename T>
void spmv_dcu(const uint* d_rowPtr, const uint* d_colInd, const T* d_values,
          const T* d_x, T* d_y, uint numRows, uint numCols, uint nnz, 
          hipsparseDnVecDescr_t vecX, hipsparseDnVecDescr_t vecY, void* dBuffer,
          hipsparseHandle_t handle, hipsparseSpMatDescr_t matA);

template<typename T>
void calculateNorm_dcu(const T* vec, T* d_buffer_1, T *d_buffer_2, T* d_output, uint N);

template<typename T>
void rotation2_dcu(uint Am, T *H, T *cs, T *sn, T *s, uint i);

template<typename T>
void dcopy_dcu(const T* src, T* dst, uint N);

template<typename T>
void sovlerTri_dcu(int Am, int i, T *H, T *s);

template<typename T>
T dotProduct_dcu(const T* x, const T* y, T* d_partial_sums, T *h_partial_sums, uint N);

template<typename T>
void dfill_dcu(T *s, T val,int N);

template<typename T>
void orthogonalize_steps_dcu(
    T* d_r0, const T* V, 
    T* dp_buffer_1, T* dp_buffer_2,
    T* d_tmp_H,
    int N, int steps
);

template<typename T>
void dotProduct_dcu_v2(
    const T* __restrict__ x, const T* __restrict__ y, 
    T * __restrict__ buffer_1, T* __restrict__ buffer_2, 
    T* o1, T *o2, const uint N
);

template<typename Q, typename T>
void transform_dcu(const Q* src, T* dst, uint len);

template<typename T>
void d_divide_dcu(
    const T* alpha_p, 
    T* vec, 
    uint N
);

template<typename T>
void batched_dotProduct_dcu_vec(
    const T* x,
    const T* batched_y,
    T* batched_buffer_1, T* batched_buffer_2,
    T* batched_o,
    const uint N, const uint nbatch
);

template<typename T>
void batched_axpy_nrm2_dcu(
    uint N, uint col, const T scale,
    const T* alphas,
    const T* mat_x, 
    T* y,
    T* d_output,
    T* buffer_1, 
    T* buffer_2
);

template<typename T, typename Op> 
__device__ inline T warp_reduce(T val, Op op) {
    T other;
    #pragma unroll
    for(int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        other = __shfl_down(val, offset);
        val =  op(val, other);
    }
    return val;
}

template<typename T>
void DEBUG_print_device_mem(T* mem, int len) {
    if (len <= 0) {
        printf("[DEBUG] Invalid length: %d\n", len);
        return;
    }

    T* buffer = (T*) malloc(len * sizeof(T));
    if (!buffer) {
        printf("[DEBUG] Failed to allocate host buffer.\n");
        return;
    }

    hipDeviceSynchronize();
    hipMemcpy(buffer, mem, len * sizeof(T), hipMemcpyDeviceToHost);
    hipDeviceSynchronize();

    // 输出前 10 个元素
    printf("[DEBUG] Device memory (first %d elements):\n", (len < 10) ? len : 10);
    for (int i = 0; i < len && i < RESTART_TIMES + 1; i++) {
        if constexpr (std::is_same<T, double>::value)
            printf("%8.5f ", buffer[i]);
        else if constexpr (std::is_same<T, float>::value)
            printf("%8.5f ", buffer[i]);
        else if constexpr (std::is_integral<T>::value)
            printf("%d ", buffer[i]);
        else
            printf("<?> ");
    }
    printf("\n");

    free(buffer);
}

template<typename T, typename Op>
__device__ inline T block_reduce(T val, Op op) {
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
    return val;
}

template<typename T, typename Op>
__device__ inline T block_reduce_256(T val, Op op) {
    __shared__ T s_warp_sum[4];
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    T other;

    val = warp_reduce(val, op);

    if(lane == 0) {
        s_warp_sum[warp_id] = val;
    }
    __syncthreads();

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
