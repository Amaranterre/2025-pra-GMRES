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
__global__  __launch_bounds__(BLOCK_SIZE)
void d_divide_kernel(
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
    dim3 threads(BLOCK_SIZE); 
    dim3 blocks(std::min((int)((N + threads.x - 1)/ threads.x),
                              20 * NUM_SM ));

    d_divide_kernel<T><<<blocks, threads>>>(alpha_p, vec, N);
}


template<typename T>
__global__  __launch_bounds__(NORM_BLOCK_SIZE)
void reduce_kernel_v2(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N
) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;

    T val = block_reduce<T>(g_tid < N ? vals[g_tid] : T(0), Plus<T>());

    if (tid == 0) {
        output[bid] = val;
    }
}

template<typename T>
__global__  __launch_bounds__(NORM_BLOCK_SIZE)
void reduce_kernel_v2_atomic(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N
) {
    unsigned int tid = threadIdx.x;
    unsigned int g_tid = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int bid = blockIdx.x;

    T val = block_reduce<T>(g_tid < N ? vals[g_tid] : T(0), Plus<T>());

    if (tid == 0) {
        atomicAdd(output, val);
    }
}

template<typename T, uint BLOCK_SIZE>
__global__ __launch_bounds__(NORM_BLOCK_SIZE)
void calculateNorm_kernel(const T* __restrict__ vec, const uint N, T *o) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0,
                "BLOCK_SIZE must be a multiple of WARP_SIZE.");
    static_assert(BLOCK_SIZE / WARP_SIZE <= WARP_SIZE,
                "Number of warps in a block should be less than warps size, so it can be warp reduced");

    extern __shared__ unsigned char smem[];
    T* s_warp_sums = (T*) smem;

    constexpr uint NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const uint l_tid = threadIdx.x;
    const uint i = blockIdx.x*2*blockDim.x + l_tid;
    const uint lane = threadIdx.x % WARP_SIZE;
    const uint warp_id = threadIdx.x / WARP_SIZE;

    T val = (i<N) ? vec[i] : T(0);
    T other = ((i+blockDim.x)<N) ? vec[i+blockDim.x] : T(0);
    val = val*val + other*other;

    val = warp_reduce(val, Plus<T>());

    if(lane == 0) {
        s_warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (threadIdx.x < NUM_WARPS) {
        val = s_warp_sums[threadIdx.x];

#pragma unroll
        for(int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
            other = __shfl_down(val, offset);
            val = val + other;
        }
    }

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
    static_assert(NORM_BLOCK_SIZE % WARP_SIZE == 0,
                "BLOCK_SIZE must be a multiple of WARP_SIZE.");
    static_assert(NORM_BLOCK_SIZE / WARP_SIZE <= WARP_SIZE,
                "Number of warps in a block should be less than warps size, so it can be warp reduced");

    constexpr uint NUM_WARPS = NORM_BLOCK_SIZE / WARP_SIZE;
    constexpr uint smem_size = NUM_WARPS * sizeof(T);

    dim3 threads(NORM_BLOCK_SIZE); 
    // 让每个block处理 2*BLOCK_SIZE 个元素，这样第一次块内归约，所有的块内线程都可以参与计算
    dim3 blocks((N + 2*threads.x - 1) / (2*threads.x));

    T total_sum = T(0);

    calculateNorm_kernel<T, NORM_BLOCK_SIZE><<<blocks, threads, smem_size>>>(vec, N, buffer_1);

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
            // 当需要的归约 block很少 (2, 3)个，直接使用 atomic 一次性归约完毕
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

template<typename T, uint BLOCK_SIZE>
__global__ __launch_bounds__(MAX_BATCHED_DAXPY_BLOCK_SIZE)
void batched_axpy_nrm2_kernel(
    uint N, uint col,
    const T scale,
    const T* __restrict__ alphas,
    const T* __restrict__ mat_x, 
    T* __restrict__ y,
    T* __restrict__ d_output
) {
    constexpr uint NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    extern __shared__ unsigned char smem[]; 

    T* s_alphas = reinterpret_cast<T*>(smem);
    T* s_warp_sums = reinterpret_cast<T*>(smem+col*sizeof(T));

    const size_t l_tid = threadIdx.x;
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    const uint lane = threadIdx.x % WARP_SIZE;
    const uint warp_id = threadIdx.x / WARP_SIZE;

    for (size_t i = threadIdx.x; i < col; i += blockDim.x){
        if (i < col){
            s_alphas[i] = alphas[i];
        }
    }
    __syncthreads();

    T sum = T(0);
    T cur_y;
    T val, other;

    // Update y, get value
    if(tid < N) {
        for (size_t j = 0; j < col; j++) {
            sum += s_alphas[j] * mat_x[j * N + tid];
        }
        cur_y = y[tid];
        cur_y += (scale * sum);
        y[tid] = cur_y;            
    } else {
        cur_y = T(0);
    }

    val = cur_y*cur_y;
    val = warp_reduce(val, Plus<T>());

    if(lane == 0) {
        s_warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (threadIdx.x < NUM_WARPS) {
        val = s_warp_sums[threadIdx.x];

#pragma unroll
        for(int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
            other = __shfl_down(val, offset);
            val = val + other;
        }
    }

    if (l_tid == 0) {
        d_output[blockIdx.x] = val;
    }
}

template<typename T>
void batched_axpy_nrm2_dcu(
    uint N, uint col, const T scale,
    const T* alphas,
    const T* mat_x, T* y,
    T* d_output,
    T* buffer_1, 
    T* buffer_2
) {
    static_assert(BATCHED_AXPY_NRM2_BLOCK_SIZE % WARP_SIZE == 0,
                "BLOCK_SIZE must be a multiple of WARP_SIZE.");
    static_assert(BATCHED_AXPY_NRM2_BLOCK_SIZE / WARP_SIZE <= WARP_SIZE,
                "Number of warps in a block should be less than warps size, so it can be warp reduced");

    constexpr uint NUM_WARPS = BATCHED_AXPY_NRM2_BLOCK_SIZE / WARP_SIZE;
    const uint smem_size = col*sizeof(T) + NUM_WARPS*sizeof(T);

    dim3 threads(BATCHED_AXPY_NRM2_BLOCK_SIZE); 
    dim3 blocks((N + threads.x - 1) / threads.x);

    T total_sum = T(0);

    batched_axpy_nrm2_kernel<T, BATCHED_AXPY_NRM2_BLOCK_SIZE><<<blocks, threads, smem_size>>>(
        N, col, scale,
        alphas, mat_x, y,
        buffer_1
    );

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
            // 当需要的归约 block很少 (2, 3)个，直接使用 atomic 一次性归约完毕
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

template<typename T, uint BLOCK_SIZE, uint NBATCH>
__global__  __launch_bounds__(DOTPRODUCT_BLOCK_SIZE)
 void batched_dotProduct_kernel_vec(
    const T* __restrict__ x,
    const T* __restrict__ batched_y,
    T* __restrict__ partial,
    const uint N
) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0,
                    "BLOCK_SIZE must be a multiple of WARP_SIZE.");

    constexpr uint NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const uint warp_id = threadIdx.x / WARP_SIZE;
    const uint lane = threadIdx.x % WARP_SIZE;

    using VecT = typename VecType<T>::type;
    constexpr int W = VecType<T>::width;

    extern __shared__ unsigned char smem[];
    T* s_warp_sums= (T*) smem;


    const uint vecN = N / W; 
    const uint l_tid = threadIdx.x;
    const uint g_tid = blockIdx.x * blockDim.x + l_tid;

    const VecT* __restrict__ xv = reinterpret_cast<const VecT*>(x);
    VecT x_vec;
    if(g_tid < vecN) {
        x_vec = xv[g_tid];
    } else {
        x_vec = VecT(0);
    }

    const T* x_s = reinterpret_cast<const T*>(&x_vec);

#pragma unroll
    for (uint b = 0; b < NBATCH; ++b) {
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

        sum = warp_reduce(sum, Plus<T>());
        if(lane == 0) {
            s_warp_sums[b * NUM_WARPS + warp_id] = sum;
        }
        
        if (l_tid == 0) {
            if (blockIdx.x == 0) {
                T tail = T(0);
                // TODO (shiver): Parallelize This place
                for (uint i = vecN * W; i < N; ++i) {
                    tail += x[i] * batched_y[i + b * N];
                }
                s_warp_sums[b * NUM_WARPS + warp_id] += tail;
            }
        }
    }

    __syncthreads();

    if (threadIdx.x < NUM_WARPS) {
#pragma unroll
        for(int b = 0; b < NBATCH; b++) {
            T val = s_warp_sums[threadIdx.x + b * NUM_WARPS];
            #pragma unroll
            for(int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
                T other = __shfl_down(val, offset);
                val = val + other;
            }
            if(threadIdx.x == 0) {
                partial[blockIdx.x + b * gridDim.x] = val;            
            }
        }
    }
}

template<typename T, uint BLOCK_SIZE, uint NB>
struct DotLauncherNB {
  static void run(const T* x,
                  const T* batched_y,
                  T* partial,
                  uint N,
                  dim3 blocks, dim3 threads,
                  hipStream_t stream) {
    constexpr uint NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const size_t shmem_bytes = size_t(NUM_WARPS) * NB * sizeof(T);
    hipLaunchKernelGGL(
      HIP_KERNEL_NAME(batched_dotProduct_kernel_vec<T, BLOCK_SIZE, NB>),
      blocks, threads, shmem_bytes, stream,
      x, batched_y, partial, N
    );
  }
};

// 将一组可支持的 NBATCH 值打包进 integer_sequence
template<typename T, uint BLOCK_SIZE, uint... NBs>
bool dispatch_by_nbatch(uint nbatch,
                        std::integer_sequence<uint, NBs...>,
                        const T* x, const T* batched_y, T* partial,
                        uint N, dim3 blocks, dim3 threads,
                        hipStream_t stream) {
  // 命中一个就发射相应的模板 kernel
  bool hit = ((nbatch == NBs ? (DotLauncherNB<T, BLOCK_SIZE, NBs>::run(
                  x, batched_y, partial, N, blocks, threads, stream
                ), true) : false) || ...);
  return hit;
}

template<typename T, uint BLOCK_SIZE>
__global__ __launch_bounds__(DOTPRODUCT_BLOCK_SIZE)
 void batched_dotProduct_reduce_kernel_v2(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N, const uint nbatch
) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0,
                    "BLOCK_SIZE must be a multiple of WARP_SIZE.");

    constexpr uint NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const uint warp_id = threadIdx.x / WARP_SIZE;
    const uint lane = threadIdx.x % WARP_SIZE;

    extern __shared__ unsigned char smem[];
    T* s_warp_sums= (T*) smem;


    const uint l_tid = threadIdx.x;
    const uint g_tid = blockIdx.x * blockDim.x + l_tid;

    T val;
    T sum;

#pragma unroll
    for (uint b = 0; b < nbatch; ++b) {
        val = (g_tid<N) ? vals[b*N+g_tid] : T(0);

        sum = warp_reduce(val, Plus<T>());
        if(lane == 0) {
            s_warp_sums[b*NUM_WARPS+warp_id] = sum;
        }
    }

    __syncthreads();

    if (threadIdx.x < NUM_WARPS) {
#pragma unroll
        for(int b = 0; b < nbatch; b++) {
            T val = s_warp_sums[threadIdx.x + b * NUM_WARPS];
            #pragma unroll
            for(int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
                T other = __shfl_down(val, offset);
                val = val + other;
            }
            if(threadIdx.x == 0) {
                output[blockIdx.x + b * gridDim.x] = val;            
            }
        }
    }
}

template<typename T>
__global__ __launch_bounds__(DOTPRODUCT_BLOCK_SIZE)
void batched_dotProduct_reduce_kernel_atomic(
    const T* __restrict__ vals, 
    T* __restrict__ output, 
    const uint N, const uint nbatch
) {
    unsigned int tid = threadIdx.x;
    unsigned int col = blockDim.x * blockIdx.x + threadIdx.x;
    unsigned int row = blockIdx.y;
    
    T val = block_reduce<T>(col < N ? vals[col + row * N] : T(0), Plus<T>());
    
    if (tid == 0) {
        atomicAdd(output + row, val);
    }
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

    constexpr uint NUM_WARPS = DOTPRODUCT_BLOCK_SIZE / WARP_SIZE;
    size_t shmem_bytes_for_reduce = NUM_WARPS * nbatch * sizeof(T);


    // 这里列出你希望“静态展开”的 NBATCH 值集合：
    // 可按使用场景扩展，比如 {1,2,3,4,8,16,32} 等
    constexpr auto NBSEQ = std::integer_sequence<uint, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21>{};

    // 1) 先尝试命中静态 NBATCH 集合，拿到展开优化
    bool launched = dispatch_by_nbatch<T, DOTPRODUCT_BLOCK_SIZE>(
        nbatch, NBSEQ, x, batched_y, (blocks.x == 1 ? batched_o : batched_buffer_1), N, blocks, threads, 0
    );

    // batched_dotProduct_kernel_vec<T, DOTPRODUCT_BLOCK_SIZE><<<blocks, threads, shmem_bytes_for_reduce>>>(
    //     x, batched_y, (blocks.x == 1 ? batched_o : batched_buffer_1), N, nbatch
    // );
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
            batched_dotProduct_reduce_kernel_v2<T, DOTPRODUCT_BLOCK_SIZE><<<blocks, threads, shmem_bytes_for_reduce>>>(
                buffer_in, batched_o, curN, nbatch
            );
            break;
        } else {
            batched_dotProduct_reduce_kernel_v2<T, DOTPRODUCT_BLOCK_SIZE><<<blocks, threads, shmem_bytes_for_reduce>>>(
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

    constexpr uint NUM_WARPS = DOTPRODUCT_BLOCK_SIZE / WARP_SIZE;
    size_t shmem_bytes_for_reduce = NUM_WARPS * nbatch * sizeof(T);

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
            batched_dotProduct_reduce_kernel_v2<T, DOTPRODUCT_BLOCK_SIZE><<<blocks, threads, shmem_bytes_for_reduce>>>(
                buffer_in, batched_o, curN, nbatch
            );
            break;
        } else {
            batched_dotProduct_reduce_kernel_v2<T, DOTPRODUCT_BLOCK_SIZE><<<blocks, threads, shmem_bytes_for_reduce>>>(
                buffer_in, buffer_out, curN, nbatch
            );

        }

        // ping-pong
        tmp_p = buffer_in; buffer_in = buffer_out; buffer_out = tmp_p;
        curN = blocks.x;
        blocks.x = (curN + threads.x - 1) / threads.x;
    }
}

template<typename T>
void spmv_dcu(const uint* d_rowPtr, const uint* d_colInd, const T* d_values,
          const T* d_x, T* d_y, uint numRows, uint /*numCols*/, uint /*nnz*/, 
          hipsparseDnVecDescr_t vecX, hipsparseDnVecDescr_t vecY, void* dBuffer,
          hipsparseHandle_t handle, hipsparseSpMatDescr_t matA) {
    T alpha = T(1), beta = T(0);
    HIPSPARSE_CHECK(hipsparseSpMV(handle,
                  HIPSPARSE_OPERATION_NON_TRANSPOSE,
                  &alpha,
                  matA,
                  vecX,
                  &beta,
                  vecY,
                  hip_type_of<T>(),
                  HIP_SPARSE_ALGR,
                  &dBuffer));
}

template<typename T>
__global__ __launch_bounds__(MAX_BATCHED_DAXPY_BLOCK_SIZE)
void batched_daxpy_kernel(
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
    uint N, uint col
) {
    const int BLOCK_SIZE = N>(1 << 20) ? 1024 : 512; 

    dim3 daxpyThreads(BLOCK_SIZE); 
    dim3 daxpyBlocks(std::min((int)((N + daxpyThreads.x - 1)/ daxpyThreads.x),
                              20 * NUM_SM ));
    batched_daxpy_kernel<T><<<daxpyBlocks, daxpyThreads, col * sizeof(T)>>>(
        scale, alphas, mat_x, y, N, col);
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
void dcopy_dcu(const T* src, T* dst, uint N) {
    hipMemcpy(dst, src, N * sizeof(T), hipMemcpyDeviceToDevice);
}


__global__  __launch_bounds__(BLOCK_SIZE) 
void transform_f2d_kernel(const float* __restrict__ src,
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

__global__  __launch_bounds__(BLOCK_SIZE) 
void transform_d2f_kernel(const double* __restrict__ src,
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

template<typename Q, typename T>
void transform_dcu(const Q* src, T* dst, unsigned int len) {
    const int threads = BLOCK_SIZE;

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
void orthogonalize_steps_dcu(
    T* d_r0, const T* V, 
    T* batched_buffer_1, T* batched_buffer_2,
    T* d_tmp_H,  
    int N, int steps
) { 
    batched_dotProduct_dcu_vec<T>(d_r0, V, batched_buffer_1, batched_buffer_2, d_tmp_H, N, steps + 1);
    batched_daxpy_dcu<T>(-1, d_tmp_H, V, d_r0, N, steps + 1);
}

// ===================== 显式实例化（可按需增删） =====================
template void calculateNorm_dcu<float >(const float*,  float*,  float*,  float*, uint);
template void calculateNorm_dcu<double>(const double*, double*, double*, double*, uint);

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

template void dcopy_dcu<float >(const float*,  float*,  uint);
template void dcopy_dcu<double>(const double*, double*, uint);

template void orthogonalize_steps_dcu<float >(float*,  const float*,  float*,  float*,  float*, int, int);
template void orthogonalize_steps_dcu<double>(double*, const double*, double*, double*, double*, int, int);

template void transform_dcu<float, double>(const float* src, double* dst, uint len);
template void transform_dcu<double, float>(const double* src, float* dst, uint len);

template void d_divide_dcu<double>(const double*, double*, uint N);
template void d_divide_dcu<float>(const float*, float*, uint N);

template void batched_axpy_nrm2_dcu<float>(uint N, uint col, const float scale, const float* alphas, const float* mat_x, float* y, float* d_output, float* buffer_1, float* buffer_2);
