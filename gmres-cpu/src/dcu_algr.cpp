#include "gmres.hpp"
#include "dcu_algr.hpp"

#include "hip/hip_runtime.h"
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <type_traits>

// ---------- hipSPARSE/hip 类型分派 ----------
template<typename T> constexpr hipDataType hip_type_of();
template<> constexpr hipDataType hip_type_of<float>()  { return HIP_R_32F; }
template<> constexpr hipDataType hip_type_of<double>() { return HIP_R_64F; }

// ===================== Kernels & Functions (Templated) =====================

template<typename T>
__global__ void d_divide_kernel(
    const T* __restrict__ alpha_p,
    T* __restrict__ vec,
    uint N
) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    // TODO (shiver): Is this global read inefficient?
    T alpha = *alpha_p;

    for (size_t i = tid; i < N; i += stride) {
        vec[i] = vec[i] / alpha;
    }
}

template<typename T>
void d_divide_dcu(
    const T* alpha_p, 
    T* vec, 
    uint N) {
    dim3 threads(256); 
    dim3 blocks(std::min((int)((N + threads.x - 1)/ threads.x),
                              20 * NUM_SM ));

    // shared memory = col * sizeof(T)
    d_divide_kernel<T><<<blocks, threads>>>(alpha_p, vec, N);
}


template<typename T>
__global__ void reduce_kernel_v2(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N
) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;

    T val = block_reduce_256<T>(g_tid < N ? vals[g_tid] : T(0), Plus<T>());

    if (tid == 0) {
        output[bid] = val;
    }
}

template<typename T>
__global__ void reduce_kernel_v2_atomic(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N
) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;

    T val = block_reduce_256<T>(g_tid < N ? vals[g_tid] : T(0), Plus<T>());

    if (tid == 0) {
        atomicAdd(output, val);
    }
}

template<typename T>
__global__ void calculateNorm_kernel(const T* __restrict__ vec, const uint N, T *o) {
    __shared__ T reduction[NORM_BLOCK_SIZE];

    unsigned int l_tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + l_tid;
    T val = block_reduce_256<T>((i < N) ? vec[i] * vec[i] : T(0), Plus<T>());

    if (l_tid == 0) {
        o[blockIdx.x] = val;
    }
}

template<typename T>
__global__ void norm_output_kernel(const T* __restrict src, T* __restrict__ dst) {
    dst[threadIdx.x] = sqrt(src[threadIdx.x]);
}

template<typename T>
void calculateNorm_dcu(
    const T* vec, 
    T* buffer_1, 
    T* buffer_2, 
    T* d_output,
    uint N
) {
    dim3 threads(NORM_BLOCK_SIZE); 
    dim3 blocks((N + threads.x - 1) / threads.x);

    T total_sum = T(0);

    calculateNorm_kernel<T><<<blocks, threads>>>(vec, N, buffer_1);

    // Then reduce
    uint curN = blocks.x;
    blocks.x = (curN + threads.x - 1) / threads.x;

    T* tmp_p;
    T* buffer_in = buffer_1;
    T* buffer_out = buffer_2;

    if (curN == 1) {
        norm_output_kernel<T> <<<1, 1>>>(buffer_in, d_output);
        return ;
    }

    while (true) {
        if (blocks.x != 1 && blocks.x < ATOMIC_REDUCE_THRESHOLD) {
            hipMemsetAsync(buffer_out, 0, 1 * sizeof(T), 0);
            reduce_kernel_v2_atomic<<<blocks, threads>>>(buffer_in, buffer_out, curN);
            norm_output_kernel<T> <<<1, 1>>>(buffer_out, d_output);
            break;
        }

        if(blocks.x == 1) {
            reduce_kernel_v2<T><<<blocks, threads>>>(buffer_in, buffer_out, curN);
            norm_output_kernel<T> <<<1, 1>>>(buffer_out, d_output);
            break;
        } else {
            reduce_kernel_v2<T><<<blocks, threads>>>(buffer_in, buffer_out, curN);
        }

        // ping-pong
        tmp_p = buffer_in; buffer_in = buffer_out; buffer_out = tmp_p;
     
        curN = blocks.x;
        blocks.x = (curN + threads.x - 1) / threads.x;
    }

    return ;
}


// template<typename T>
// T calculateNorm_dcu_v2(const T* vec, T* d_partial_sums, uint N) {
//     dim3 threadsPerBlock(NORM_BLOCK_SIZE); 
//     dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x);

//     T total_sum = T(0);

//     calculateNorm_kernel<T><<<blocksPerGrid, threadsPerBlock>>>(vec, N, d_partial_sums);

//     // TODO(shiver): Overlap via async-copy;
//     // TODO(shiver): Optimize reduction

//     hipMemcpy(h_partial_sums, d_partial_sums, blocksPerGrid.x * sizeof(T), hipMemcpyDeviceToHost);

//     for (int i = 0; i < blocksPerGrid.x; i++) {
//         total_sum += h_partial_sums[i];
//     }
//     return sqrt(total_sum);
// }

template<typename T>
__global__ void dotProduct_kernel(const T* __restrict__ x, const T* __restrict__ y, T* o, const uint N) {
    __shared__ T reduction[DOTPRODUCT_BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;
    reduction[tid] = (i < N) ? x[i] * y[i] : T(0);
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

template<typename T>
__global__ void batched_dotProduct_kernel(
    const T* __restrict__ x,
    const T* __restrict__ batched_y,
    T* __restrict__ batched_o,
    const uint N, const uint nbatch
) {
    __shared__ T s_x[DOTPRODUCT_BLOCK_SIZE];

    unsigned int l_tid = threadIdx.x;
    unsigned int g_tid = blockIdx.x * blockDim.x + l_tid;

    s_x[l_tid] = (g_tid < N) ? x[g_tid] : T(0);
    __syncthreads();

    for (int b = 0; b < nbatch; b++) {
        T val = block_reduce_256<T>(g_tid < N ? s_x[l_tid] * batched_y[g_tid + b * N] : T(0), Plus<T>());

        if (l_tid == 0) {
            batched_o[blockIdx.x + b * gridDim.x] = val;
        }
    }
}

template<typename T>
struct VecType;
template<> struct VecType<float>  { using type = float4; static constexpr int width = 4; };
template<> struct VecType<double> { using type = double2; static constexpr int width = 2; };

template<typename T>
__global__ void batched_dotProduct_kernel_vec(
    const T* __restrict__ x,
    const T* __restrict__ batched_y,
    T* __restrict__ partial,
    const uint N, const uint nbatch
) {
    using VecT = typename VecType<T>::type;
    constexpr int W = VecType<T>::width;

    const uint vecN = N / W; 
    const uint l_tid = threadIdx.x;
    const uint g_tid = blockIdx.x * blockDim.x + l_tid;

    const VecT* __restrict__ xv = reinterpret_cast<const VecT*>(x);
    VecT x_vec = xv[g_tid];
    const T* x_s = reinterpret_cast<const T*>(&x_vec);

    for (uint b = 0; b < nbatch; ++b) {
        T sum = T(0);

        if (g_tid < vecN) {
            const VecT* __restrict__ yv = reinterpret_cast<const VecT*>(batched_y + b * N);

            VecT y_vec = yv[g_tid];
            
            const T* y_s = reinterpret_cast<const T*>(&y_vec);
#pragma unroll
            for (int k = 0; k < W; ++k) {
                sum += x_s[k] * y_s[k];
            }
        }
        T block_sum = block_reduce_256<T>(sum, Plus<T>());

        if (l_tid == 0) {
            if (blockIdx.x == 0) {
                T tail = T(0);
                for (uint i = vecN * W; i < N; ++i) {
                    tail += x[i] * batched_y[i + b * N];
                }
                block_sum += tail;
            }
            partial[blockIdx.x + b * gridDim.x] = block_sum;
        }
    }
}


template<typename T>
__global__ void batched_dotProduct_kernel_prefetch(
    const T* __restrict__ x,
    const T* __restrict__ batched_y,
    T* __restrict__ batched_o,
    const uint N, const uint nbatch
) {
    extern __shared__ unsigned char smem[];
    T* reduction = reinterpret_cast<T*>(smem);
    T* s_x = reduction + blockDim.x;

    const uint l_tid = threadIdx.x;
    const uint g_tid = blockIdx.x * blockDim.x + l_tid;
    const uint stride = blockDim.x * gridDim.x;

    // 缓存当前批次的 x 数据
    T vx = (g_tid < N) ? __builtin_nontemporal_load(&x[g_tid]) : T(0);
    s_x[l_tid] = vx;
    __syncthreads();

    // 遍历每个 batch 向量
    for (uint b = 0; b < nbatch; b++) {
        const uint base = b * N;

        // ==== L2 Prefetch ====
        // 预取下一个批次 (b + 1) 的数据，以隐藏访存延迟
        if (b + 1 < nbatch) {
            const uint next_base = (b + 1) * N;
            const uint next_idx  = g_tid;
            if (next_idx < N) {
                __builtin_nontemporal_load(&batched_y[next_base + next_idx]);
            }
        }

        // 当前批次的有效计算
        T vy = (g_tid < N) ? batched_y[base + g_tid] : T(0);
        T val = vx * vy;

        // Block 内归约
        val = block_reduce_256<T>(val, Plus<T>());

        if (l_tid == 0) {
            batched_o[blockIdx.x + b * gridDim.x] = val;
        }
    }
}

template<typename T>
__global__ void dotProduct_kernel_v2(const T* __restrict__ x, const T* __restrict__ y, T* output, const uint N) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;

    T val = block_reduce_256<T>(g_tid < N ? x[g_tid] * y[g_tid] : T(0), Plus<T>());

    if (tid == 0) {
        output[bid] = val;
    }
}

template<typename T>
__global__ void batched_dotProduct_reduce_kernel_v2(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N, const uint nbatch
) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;

    for (int b = 0; b < nbatch; b++) {
        T val = block_reduce_256<T>(g_tid < N ? vals[g_tid + b * N] : T(0), Plus<T>());
        if (tid == 0) {
            output[bid + b * gridDim.x] = val;
        }
        __syncthreads(); // TODO(shiver): Check necessity
    }
}

namespace cg = cooperative_groups;

__device__ float d_global_sum;

template<typename T>
__global__ void batched_dotProduct_reduce_kernel_atomic(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N, const uint nbatch
) {
    unsigned int tid = threadIdx.x;
    unsigned int col = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int row = blockIdx.y;
    
    T val = block_reduce_256<T>(col < N ? vals[col + row * N] : T(0), Plus<T>());
    
    if (tid == 0) {
        atomicAdd(output + row, val);
    }
}

template<typename T>
__global__ void dotProduct_output_kernel_v2(
    const T* __restrict__ buffer,
    T* __restrict__ o1, T* __restrict__ o2
) {
    *o1 = buffer[0];
    *o2 = -buffer[0];
}

template<typename T>
__global__ void batched_dotProduct_output_kernel_v2(
    const T* __restrict__ buffer,
    T* __restrict__ o1, T* __restrict__ o2
) {
    uint tid = threadIdx.x;
    o1[tid] = buffer[tid];
    o2[tid] = -buffer[tid];
}

template<typename T>
T dotProduct_dcu(const T* x, const T* y, T* d_partial_sums, T *h_partial_sums, uint N) {
    dim3 threadsPerBlock(DOTPRODUCT_BLOCK_SIZE); 
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x);

    T total_sum = T(0);

    dotProduct_kernel<T><<<blocksPerGrid, threadsPerBlock>>>(x, y, d_partial_sums, N);

    hipMemcpy(h_partial_sums, d_partial_sums, blocksPerGrid.x * sizeof(T), hipMemcpyDeviceToHost);

    for (int i = 0; i < blocksPerGrid.x; i++) {
        total_sum += h_partial_sums[i];
    }
    return total_sum;
}

/*
 * buffer: on device; used to store reduce buffer
 * o1, o2: o1: output, o2: negative of o1
 */
template<typename T>
void dotProduct_dcu_v2(
    const T* __restrict__ x, const T* __restrict__ y, 
    T * __restrict__ buffer_1, T* __restrict__ buffer_2, 
    T* o1, T *o2, const uint N
) {
    dim3 threads(DOTPRODUCT_BLOCK_SIZE);
    dim3 blocks((N + threads.x - 1) / threads.x);
    int curN = N;

    // First Dotproduct
    dotProduct_kernel<T><<<blocks, threads>>>(x, y, buffer_1, N);

    // Then reduce
    curN = blocks.x;
    blocks.x = (curN + threads.x - 1) / threads.x;

    T* tmp_p;
    T* buffer_in = buffer_1;
    T* buffer_out = buffer_2;

    if (curN == 1) {
        dotProduct_output_kernel_v2<T><<<1, 1>>>(buffer_1, o1, o2); 
        return;
    }
    while (true) {
        reduce_kernel_v2<T><<<blocks, threads>>>(buffer_in, buffer_out, curN);
        if (blocks.x == 1) break;

        tmp_p = buffer_in; buffer_in = buffer_out; buffer_out = tmp_p;
        curN = blocks.x;
        blocks.x = (curN + threads.x - 1) / threads.x;
    }
    dotProduct_output_kernel_v2<T><<<1, 1>>>(buffer_out, o1, o2); 
}

template<typename T>
void batched_dotProduct_dcu_vec(
    const T* x,
    const T* batched_y,
    T* batched_buffer_1, T* batched_buffer_2,
    T* batched_o,
    const uint N, const uint nbatch
) {
    assert(nbatch <= MAX_BLOCK_SIZE);

    constexpr int W = VecType<T>::width;      // 4 for float, 2 for double
    const uint vecN = N / W;
    dim3 threads(DOTPRODUCT_BLOCK_SIZE);

    dim3 blocks(std::max(1u, (vecN + threads.x - 1) / threads.x));

    size_t shmem_bytes_for_reduce = 0;

    batched_dotProduct_kernel_vec<T><<<blocks, threads, shmem_bytes_for_reduce>>>(
        x, batched_y, (blocks.x == 1 ? batched_o : batched_buffer_1), N, nbatch
    );
    if (blocks.x == 1) {
        // 只有 1 个 block，结果已直接写入 batched_o
        return;
    }

    uint curN = blocks.x;
    T* buffer_in  = batched_buffer_1;
    T* buffer_out = batched_buffer_2;

    blocks.x = (curN + threads.x - 1) / threads.x;

    while (true) {
        if (blocks.x != 1 && blocks.x < ATOMIC_REDUCE_THRESHOLD) {
            dim3 aBlocks(blocks.x, nbatch, 1);
            hipMemsetAsync(batched_o, 0, nbatch * sizeof(T), 0);

            batched_dotProduct_reduce_kernel_atomic<<<aBlocks, threads>>>(
                buffer_in, batched_o, curN, nbatch
            );
            break;
        }

        if (blocks.x == 1) {
            batched_dotProduct_reduce_kernel_v2<T><<<blocks, threads>>>(
                buffer_in, batched_o, curN, nbatch
            );
            break;
        } else {
            batched_dotProduct_reduce_kernel_v2<T><<<blocks, threads>>>(
                buffer_in, buffer_out, curN, nbatch
            );
        }

        // ping-pong
        std::swap(buffer_in, buffer_out);
        curN    = blocks.x;
        blocks.x = (curN + threads.x - 1) / threads.x;
    }
}

template<typename T>
void batched_dotProduct_dcu_v2(
    const T* x, 
    const T* batched_y, 
    T* batched_buffer_1, T* batched_buffer_2, 
    T* batched_o,
    const uint N, const uint nbatch
) {
    assert(nbatch <= MAX_BLOCK_SIZE);
    dim3 threads(DOTPRODUCT_BLOCK_SIZE);
    dim3 blocks((N + threads.x - 1) / threads.x);
    int curN = N;

    if(blocks.x == 1) {
        // First Dotproduct (shared = 2*blockDim.x elements)
        batched_dotProduct_kernel<T><<<blocks, threads>>>(
            x, batched_y, batched_o, N, nbatch);
        return ;
    }

    // First Dotproduct (shared = 2*blockDim.x elements)
    batched_dotProduct_kernel<T><<<blocks, threads>>>(
        x, batched_y, batched_buffer_1, N, nbatch);

    // Then reduce
    curN = blocks.x;
    blocks.x = (curN + threads.x - 1) / threads.x;

    T* tmp_p;
    T* buffer_in = batched_buffer_1;
    T* buffer_out = batched_buffer_2;

    while (true) {
        // // When num of block is too small, we choose atomic add
        if (blocks.x != 1 && blocks.x < ATOMIC_REDUCE_THRESHOLD) {
            blocks.y = nbatch;
            hipMemsetAsync(batched_o, 0, nbatch * sizeof(T), 0);
            batched_dotProduct_reduce_kernel_atomic<<<blocks, threads>>>(buffer_in, batched_o, curN, nbatch);
            break;
        }
        if(blocks.x == 1) {
            batched_dotProduct_reduce_kernel_v2<T><<<blocks, threads>>>(buffer_in, batched_o, curN, nbatch);
            break;
        } else {
            batched_dotProduct_reduce_kernel_v2<T><<<blocks, threads>>>(buffer_in, buffer_out, curN, nbatch);

        }

        // ping-pong
        tmp_p = buffer_in; buffer_in = buffer_out; buffer_out = tmp_p;
        curN = blocks.x;
        blocks.x = (curN + threads.x - 1) / threads.x;
    }
}

template<typename T>
__global__ void spmv_kernel_v1(const uint* rowPtr, const uint* colInd, const T* values,
          const T* x, T* y, uint numRows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < numRows) {
        T sum = T(0);
        for (uint j = rowPtr[row]; j < rowPtr[row+1]; ++j) {
            sum += values[j] * x[colInd[j]];
        }
        y[row] = sum;
    }
}

template<typename T>
void spmv_dcu(const uint* d_rowPtr, const uint* d_colInd, const T* d_values,
          const T* d_x, T* d_y, uint numRows, uint /*numCols*/, uint /*nnz*/, 
          hipsparseDnVecDescr_t vecX, hipsparseDnVecDescr_t vecY, void* dBuffer,
          hipsparseHandle_t handle, hipsparseSpMatDescr_t matA) {
    // 可切换回自写 kernel：
    // dim3 threadsPerBlock(256); 
    // dim3 blocksPerGrid((numRows + threadsPerBlock.x - 1) / threadsPerBlock.x);
    // spmv_kernel_v1<T><<<blocksPerGrid, threadsPerBlock>>>(d_rowPtr, d_colInd, d_values, d_x, d_y, numRows);

    T alpha = T(1), beta = T(0);
    hipsparseSpMV(handle,
                  HIPSPARSE_OPERATION_NON_TRANSPOSE,
                  &alpha,
                  matA,
                  vecX,
                  &beta,
                  vecY,
                  hip_type_of<T>(),
                  HIP_SPARSE_ALGR,
                  dBuffer);
}

#define VEC_THREAD_LABOUR 4

template<typename T>
__global__ void daxpy_kernel(const T alpha, const T* __restrict__ x, T* y, uint N) {
    unsigned int block_st = (blockDim.x * blockIdx.x) * VEC_THREAD_LABOUR;
    for (int i = block_st + threadIdx.x;
         i < block_st + blockDim.x * VEC_THREAD_LABOUR && i < int(N);
         i += blockDim.x) {
        y[i] += alpha * x[i];
    }
}

template<typename T>
__global__ void daxpy_kernel_p(
    const T* __restrict__ alpha_p, 
    const T* __restrict__ x, 
    T* __restrict__ y, 
    uint N) {
    T alpha = alpha_p[0];
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    for (size_t i = tid; i < N; i += stride) {
        // FMA
        y[i] = fma(alpha, x[i], y[i]);
    }
}

template<typename T>
__global__ void batched_daxpy_kernel(
    const T scale,
    const T* __restrict__ alphas,
    const T* __restrict__ mat_x,
    T *y,
    uint N, uint col
) {
    extern __shared__ unsigned char smem[]; 

    T* s_alphas = reinterpret_cast<T*>(smem);

    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = threadIdx.x; i < col; i += blockDim.x){
        if (i < col){
            s_alphas[i] = alphas[i];
        }
    }
    __syncthreads();

    for (size_t i = tid; i < N; i += stride) {
        T sum = T(0);
        for (size_t j = 0; j < col; j++) {
            sum += s_alphas[j] * mat_x[j * N + i];
        }
        y[i] += scale * sum;
    }
}

template<typename T>
void batched_daxpy_dcu(
    const T scale,
    const T* alphas, 
    const T* mat_x, 
    T* y, 
    uint N, uint col) {
    dim3 daxpyThreads(256); 
    dim3 daxpyBlocks(std::min((int)((N + daxpyThreads.x - 1)/ daxpyThreads.x),
                              20 * NUM_SM ));

    // shared memory = col * sizeof(T)
    batched_daxpy_kernel<T><<<daxpyBlocks, daxpyThreads, col * sizeof(T)>>>(
        scale, alphas, mat_x, y, N, col);
}

template<typename T>
void daxpy_dcu(const T alpha, const T* x, T* y, uint N) {
    dim3 threadsPerBlock(256); 
    dim3 blocksPerGrid((N + (threadsPerBlock.x * VEC_THREAD_LABOUR) - 1) /
                            (threadsPerBlock.x * VEC_THREAD_LABOUR));
    daxpy_kernel<T><<<blocksPerGrid, threadsPerBlock>>>(alpha, x, y, N);
}

template<typename T>
__global__ void dscal_kernel(const T alpha, T* x, uint N) {
    unsigned int block_st = (blockDim.x * blockIdx.x) * VEC_THREAD_LABOUR;
    for (int i = block_st + threadIdx.x;
         i < block_st + blockDim.x * VEC_THREAD_LABOUR && i < int(N);
         i += blockDim.x) {
        x[i] *= alpha;
    }
}

template<typename T>
void dscal_dcu(T alpha, T* x, uint N) {
    dim3 threadsPerBlock(256); 
    dim3 blocksPerGrid((N + (threadsPerBlock.x * VEC_THREAD_LABOUR) - 1) / 
                            (threadsPerBlock.x * VEC_THREAD_LABOUR));
    dscal_kernel<T><<<blocksPerGrid, threadsPerBlock>>>(alpha, x, N);
}

template<typename T>
__device__ void applyRotation_device(T &dx, T &dy, T &cs, T &sn)
{
    T temp = cs * dx + sn * dy;
    dy = (-sn) * dx + cs * dy;
    dx = temp;
}

template<typename T>
__device__ void generateRotation_device(T &dx, T &dy, T &cs, T &sn)
{
    if (dx == T(0)) {
        cs = T(0);
        sn = T(1);
    } else {
        T scale = fabs(dx) + fabs(dy);
        T norm = scale * sqrt((dx / scale) * (dx / scale) + (dy / scale) * (dy / scale));
        T alpha = (dx > T(0)) ? T(1) : T(-1);
        cs = fabs(dx) / norm;
        sn = alpha * dy / norm;
    }
}

template<typename T>
__global__ void rotation2_kernel(uint Am, T *H, T *cs, T *sn, T *s, uint i)
{
    for (uint k = 0; k < i; k++) {
        applyRotation_device<T>(H[k * Am + i], H[(k + 1) * Am + i], cs[k], sn[k]);
    }

    T h_i   = H[i * Am + i];
    T h_ip1 = H[(i + 1) * Am + i];

    T& cs_i = cs[i];
    T& sn_i = sn[i];

    generateRotation_device<T>(h_i, h_ip1, cs_i, sn_i);

    applyRotation_device<T>(h_i, h_ip1, cs_i, sn_i);
    H[i * Am + i] = h_i;
    H[(i + 1) * Am + i] = h_ip1;

    applyRotation_device<T>(s[i], s[i + 1], cs_i, sn_i);
}

template<typename T>
void rotation2_dcu(uint Am, T *H, T *cs, T *sn, T *s, uint i) {
    rotation2_kernel<T><<<1, 1>>>(Am, H, cs, sn, s, i);
}

template<typename T>
__global__ void dfill_kernel(T *s, const T val) {
    s[threadIdx.x] = val;
}

template<typename T>
void dfill_dcu(T *s, T val, int N) {
    if (N > 32) {
        printf("dfill_dcu for N > 32 Unimplemented");
        exit(1);
    }
    dfill_kernel<T><<<1, N>>>(s, val);
}

template<typename T>
__global__ void solverTri_kernel(const int Am, const int i, const T* __restrict__ H, T* s) {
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

template<typename T>
void sovlerTri_dcu(const int Am, const int i, const T *H, T *s) {
    if (i > 32) {
        printf("sovlerTri_dcu for i > 32 Unimplemented");
        exit(1);
    }
    if (i > 0) {
        solverTri_kernel<T><<<1, i>>>(Am, i, H, s);
    } else if (i == 0) {
        solverTri_kernel<T><<<1, 1>>>(Am, i, H, s);
    }
}

template<typename T>
void dcopy_dcu(const T* src, T* dst, uint N) {
    hipMemcpy(dst, src, N * sizeof(T), hipMemcpyDeviceToDevice);
}


__global__ void transform_f2d_kernel(const float* __restrict__ src,
                                     double* __restrict__ dst,
                                     unsigned int len) {
    using V4 = float4;
    const size_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = size_t(blockDim.x) * gridDim.x;

    const size_t n_vec = len / 4;
    auto src4 = reinterpret_cast<const V4*>(src);

    for (size_t i = tid; i < n_vec; i += stride) {
        V4 v = src4[i];
        size_t base = i * 4;
        dst[base + 0] = static_cast<double>(v.x);
        dst[base + 1] = static_cast<double>(v.y);
        dst[base + 2] = static_cast<double>(v.z);
        dst[base + 3] = static_cast<double>(v.w);
    }
    for (size_t idx = n_vec * 4 + tid; idx < len; idx += stride) {
        dst[idx] = static_cast<double>(src[idx]);
    }
}

// double -> float（读 double2，写 2 个 float）
__global__ void transform_d2f_kernel(const double* __restrict__ src,
                                     float* __restrict__ dst,
                                     unsigned int len) {
    using V2 = double2;
    const size_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = size_t(blockDim.x) * gridDim.x;

    const size_t n_vec = len / 2;
    auto src2 = reinterpret_cast<const V2*>(src);

    for (size_t i = tid; i < n_vec; i += stride) {
        V2 v = src2[i];
        size_t base = i * 2;
        dst[base + 0] = static_cast<float>(v.x);
        dst[base + 1] = static_cast<float>(v.y);
    }
    for (size_t idx = n_vec * 2 + tid; idx < len; idx += stride) {
        dst[idx] = static_cast<float>(src[idx]);
    }
}

// ======================= Launcher =======================

template<typename Q, typename T>
void transform_dcu(const Q* src, T* dst, unsigned int len) {
    const int threads = 256;

    auto launch = [&](int vec_width, void(*kernel)(const Q*, T*, unsigned int)) {
        int blocks = int(( (size_t(len) + threads * size_t(vec_width) - 1 ) / (threads * size_t(vec_width)) ));
        int maxBlocks = 32 * NUM_SM;
        if (blocks > maxBlocks) blocks = maxBlocks;
        kernel<<<blocks, threads>>>(src, dst, len);
    };

    if constexpr (std::is_same<Q,float>::value && std::is_same<T,double>::value) {
        launch(4, reinterpret_cast<void(*)(const Q*, T*, unsigned int)>(transform_f2d_kernel));
    } else if constexpr (std::is_same<Q,double>::value && std::is_same<T,float>::value) {
        launch(2, reinterpret_cast<void(*)(const Q*, T*, unsigned int)>(transform_d2f_kernel));
    } else {
        static_assert(sizeof(Q)==0, "Q and T must be float or double only.");
    }
}


template<typename T>
__global__ void batched_dotProduct_kernel_v3(
    const T* __restrict__ x,
    const T* __restrict__ batched_y,
    T* __restrict__ d_H,
    const uint N, const uint nbatch
) {
    unsigned int l_tid = threadIdx.x;
    unsigned int g_tid = blockIdx.x * blockDim.x + l_tid;
    unsigned int stride = blockDim.x * gridDim.x;

    for(int i = g_tid; i < N; i += stride) {
        T s_x = (i < N) ? x[i] : T(0);

        for (int b = 0; b < nbatch; b++) { 
            T cur_y = (i < N) ? batched_y[i + b * N]: T(0);

            T h = block_reduce_256<T>(i < N ? s_x * cur_y : T(0), Plus<T>());

            // NOTE: d_H should be set as 0 previously.
            if (l_tid == 0) {
                atomicAdd(d_H + b, h);
            }
            // __syncthreads();
        }
    }
}

template<typename T>
void batched_dotProduct_dcu_v3(
    const T* x, 
    const T* batched_y, 
    T* batched_buffer_1, T* batched_buffer_2, 
    T* batched_o1, T* batched_o2, 
    const uint N, const uint nbatch
) {
    dim3 threads(256);
    dim3 blocks( std::min(
        (unsigned int) (N + threads.x - 1) / threads.x,
        (unsigned int) 4 * NUM_SM)
    );

    hipMemsetAsync(batched_buffer_1, 0, nbatch * sizeof(T), 0);

    batched_dotProduct_kernel_v3<<<blocks, threads>>> (
        x, batched_y, batched_buffer_1, N, nbatch
    );

    batched_dotProduct_output_kernel_v2<T><<<1, nbatch>>>(batched_buffer_1, batched_o1, batched_o2);
}


template<typename T>
void orthogonalize_steps_dcu(
    T* d_r0, const T* V, 
    T* batched_buffer_1, T* batched_buffer_2,
    T* alphas, T* d_tmp_H, 
    int N, int steps
) { 
    batched_dotProduct_dcu_vec<T>(d_r0, V, batched_buffer_1, batched_buffer_2, d_tmp_H, N, steps + 1);
    batched_daxpy_dcu<T>(-1, d_tmp_H, V, d_r0, N, steps + 1);
}

// ===================== 显式实例化（可按需增删） =====================
template void calculateNorm_dcu<float >(const float*,  float*,  float*,  float*, uint);
template void calculateNorm_dcu<double>(const double*, double*, double*, double*, uint);

template float  dotProduct_dcu<float >(const float*,  const float*,  float*,  float*,  uint);
template double dotProduct_dcu<double>(const double*, const double*, double*, double*, uint);

template void dotProduct_dcu_v2<float >(const float*,  const float*,  float*,  float*,  float*,  float*,  const uint);
template void dotProduct_dcu_v2<double>(const double*, const double*, double*, double*, double*, double*, const uint);

template void batched_dotProduct_dcu_v2<float >(const float*,  const float*,  float*,  float*,  float*,  const uint, const uint);
template void batched_dotProduct_dcu_v2<double>(const double*, const double*, double*, double*, double*, const uint, const uint);

template void spmv_dcu<float >(const uint*, const uint*, const float*,  const float*,  float*,  uint, uint, uint, hipsparseDnVecDescr_t, hipsparseDnVecDescr_t, void*, hipsparseHandle_t, hipsparseSpMatDescr_t);
template void spmv_dcu<double>(const uint*, const uint*, const double*, const double*, double*, uint, uint, uint, hipsparseDnVecDescr_t, hipsparseDnVecDescr_t, void*, hipsparseHandle_t, hipsparseSpMatDescr_t);

template void daxpy_dcu<float >(const float,  const float*,  float*,  uint);
template void daxpy_dcu<double>(const double, const double*, double*, uint);

template void dscal_dcu<float >(float,  float*,  uint);
template void dscal_dcu<double>(double, double*, uint);

template void batched_daxpy_dcu<float >(const float, const float*,  const float*,  float*,  uint, uint);
template void batched_daxpy_dcu<double>(const double, const double*, const double*, double*, uint, uint);

template void rotation2_dcu<float >(uint, float*,  float*,  float*,  float*,  uint);
template void rotation2_dcu<double>(uint, double*, double*, double*, double*, uint);

template void dfill_dcu<float >(float*,  float,  int);
template void dfill_dcu<double>(double*, double, int);

template void sovlerTri_dcu<float >(const int, const int, const float*,  float*);
template void sovlerTri_dcu<double>(const int, const int, const double*, double*);

template void dcopy_dcu<float >(const float*,  float*,  uint);
template void dcopy_dcu<double>(const double*, double*, uint);

template void orthogonalize_steps_dcu<float >(float*,  const float*,  float*,  float*,  float*,  float*, int, int);
template void orthogonalize_steps_dcu<double>(double*, const double*, double*, double*, double*, double*, int, int);

template void transform_dcu<float, double>(const float* src, double* dst, uint len);
template void transform_dcu<double, float>(const double* src, float* dst, uint len);

template void d_divide_dcu<double>(const double*, double*, uint N);
template void d_divide_dcu<float>(const float*, float*, uint N);