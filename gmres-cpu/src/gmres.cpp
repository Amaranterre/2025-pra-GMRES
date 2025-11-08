#include <stdio.h>
#include <assert.h>
#include <iostream>
#include <vector>
#include <tuple>
#include <cmath>
#include <cassert>
#include <chrono>
#include <hipsparse.h>
#include "sparseMatrix.hpp"
#include "gmres.hpp"
#include "dcu_algr.hpp"

#include "hip/hip_runtime.h"
#include <hip/hip_runtime.h>

using namespace std;

const double REL_RESID_LIMIT = 1e-6; // 禁止修改
const int ITERATION_LIMIT = 10000; // 禁止修改

template<typename T>
void applyRotation(T &dx, T &dy, T &cs, T &sn)
{
    T temp = cs * dx + sn * dy;
    dy = (-sn) * dx + cs * dy;
    dx = temp;
}

template<typename T>
void generateRotation(T &dx, T &dy, T &cs, T &sn)
{
    if (dx == T(0))
    {
        cs = T(0);
        sn = T(1);
    }
    else
    {
        T scale = fabs(dx) + fabs(dy);
        T norm = scale * std::sqrt(fabs(dx / scale) * fabs(dx / scale) +
                                        fabs(dy / scale) * fabs(dy / scale));
        T alpha = dx / fabs(dx);
        cs = fabs(dx) / norm;
        sn = alpha * dy / norm;
    }
}

template<typename T>
void rotation2(uint Am, T *H, T *cs, T *sn, T *s, uint i)
{
    for (uint k = 0; k < i; k++)
    {
        applyRotation(H[k * Am + i], H[(k + 1) * Am + i], cs[k], sn[k]);
    }
    generateRotation(H[i * Am + i], H[(i + 1) * Am + i], cs[i], sn[i]);
    applyRotation(H[i * Am + i], H[(i + 1) * Am + i], cs[i], sn[i]);
    applyRotation(s[i], s[i + 1], cs[i], sn[i]);
}


double calculateNorm(const double* vec, uint N) {
    double sum = 0.0;
    for (uint i = 0; i < N; ++i) {
        sum += vec[i] * vec[i];
    }
    return std::sqrt(sum);
}


void spmv(const uint* rowPtr, const uint* colInd, const double* values,
          const double* x, double* y, uint numRows) {
    for (uint i = 0; i < numRows; ++i) {
        double sum = 0.0;
        for (uint j = rowPtr[i]; j < rowPtr[i+1]; ++j) {
            sum += values[j] * x[colInd[j]];
        }
        y[i] = sum;
    }
}


double dotProduct(const double* x, const double* y, uint N) {
    double sum = 0.0;
    for (uint i = 0; i < N; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}


void daxpy(double alpha, const double* x, double* y, uint N) {
    for (uint i = 0; i < N; ++i) {
        y[i] += alpha * x[i];
    }
}

void dscal(double alpha, double* x, uint N) {
    for (uint i = 0; i < N; ++i) {
        x[i] *= alpha;
    }
}

void dcopy(const double* src, double* dst, uint N) {
    for (uint i = 0; i < N; ++i) {
        dst[i] = src[i];
    }
}

void sovlerTri(int Am, int i, double *H, double *s)
{
    for (int j = i; j >= 0; j--)
    {
        s[j] /= H[Am * j + j];
        for (int k = j - 1; k >= 0; k--)
        {
            s[k] -= H[k * Am + j] * s[j];
        }
    }
}

RESULT gmres_core(SpM<double> *A_d, double *x_d, double *_b)
{
    // 稀疏矩阵A_d需默认以CSR格式压缩存储，使用DCU优化时，该矩阵A和右端向量b传输到DCU端的开销，以及结果向量x传输到CPU端的开销可不算在计时范围
    // 若要采用其他的稀疏矩阵压缩格式，需从DCU端的CSR矩阵开始转换，且格式转换的代码必须包含到计时范围内
    const uint N = A_d->nrows;

    double *V = NULL;
    hipMalloc((void**) &V, (RESTART_TIMES + 2) * N * sizeof(double));
    hipMemset(V, 0, (RESTART_TIMES + 2) * N * sizeof(double));

    double *s = NULL;
    s = (double*) calloc((RESTART_TIMES + 1), sizeof(double));

    double *H = NULL;
    H = (double*) calloc((RESTART_TIMES + 1) * RESTART_TIMES, sizeof(double));

    double *cs = NULL;
    cs = (double*) calloc(RESTART_TIMES, sizeof(double));

    double *sn = NULL;
    sn = (double*)calloc(RESTART_TIMES, sizeof(double));

    double H_cpu;
    double beta_cpu;

    double alpha;
    float f16_alpha;
    
    double beta;
    beta = calculateNorm(_b, N);            // 禁止修改
    double RESID_LIMIT = REL_RESID_LIMIT * beta;// 禁止修改
    double init_res = beta;                     // 禁止修改

    int i, j, k;
    double resid;
    int iteration = 0;

    const int NORM_BLOCKS_PER_GRID = (N + NORM_BLOCK_SIZE - 1) / NORM_BLOCK_SIZE;
    const int DOTPRODUCT_BLOCKS_PER_GRID = (N + NORM_BLOCK_SIZE - 1) / NORM_BLOCK_SIZE;

    // =============== Prepare DCU resources
    uint nrows = A_d -> nrows;
    uint ncols = A_d -> ncols;
    uint nnz = A_d -> nnz;
    
    uint *d_rows = NULL;
    uint *d_cols = NULL;
    double *d_vals = NULL;
    double *d_x_d = NULL;
    double *d_r0 = NULL;
    double *_d_b = NULL;
    double *d_partial_sums = NULL;
    double *h_partial_sums = NULL;
    float *d_alphas = NULL;


    float *d_tmp_t_H_dummy = NULL;
    hipMalloc((void **) &d_tmp_t_H_dummy, (RESTART_TIMES + 2) * sizeof(float));
    
    float *h_tmp_H;
    float *d_tmp_t_H;
    h_tmp_H = (float*) malloc((RESTART_TIMES + 2) * RESTART_TIMES * sizeof(float));
    hipMalloc((void **) &d_tmp_t_H, (RESTART_TIMES + 2) * RESTART_TIMES * sizeof(float));


    int orth_dp_max_blocks = (N + DOTPRODUCT_BLOCK_SIZE - 1) / DOTPRODUCT_BLOCK_SIZE;
    float* d_orth_dp_buf1 = NULL;
    float* d_orth_dp_buf2 = NULL;
    hipMalloc((void**)&d_orth_dp_buf1, orth_dp_max_blocks * (RESTART_TIMES + 1) * sizeof(float));
    hipMalloc((void**)&d_orth_dp_buf2, orth_dp_max_blocks * (RESTART_TIMES + 1) * sizeof(float));

    double* f64_norm_buf1 = NULL;
    double* f64_norm_buf2 = NULL;
    int norm_max_blocks = (N + NORM_BLOCK_SIZE - 1) / NORM_BLOCK_SIZE;
    hipMalloc((void**)&f64_norm_buf1, norm_max_blocks * sizeof(double));
    hipMalloc((void**)&f64_norm_buf2, norm_max_blocks * sizeof(double));

    hipMalloc((void **) &d_rows, (nrows + 1) * sizeof(uint));
    hipMalloc((void **) &d_cols, nnz * sizeof(uint));
    hipMalloc((void **) &d_vals, nnz * sizeof(double));
    hipMalloc((void **) &d_x_d, nrows * sizeof(double));
    hipMalloc((void **) &d_r0, nrows * sizeof(double));
    hipMalloc((void **) &_d_b, nrows * sizeof(double));
    hipMalloc((void **) &d_partial_sums, NORM_BLOCKS_PER_GRID * sizeof(double));
    h_partial_sums = (double*) malloc(NORM_BLOCKS_PER_GRID * sizeof(double));

    hipMalloc((void **) &d_alphas, (RESTART_TIMES + 1) * sizeof(float));

    double* d_s = NULL;
    hipMalloc((void**) &d_s, (RESTART_TIMES + 1) * sizeof(double));

    hipMemcpy(d_x_d, x_d, nrows * sizeof(double), hipMemcpyHostToDevice);
    hipMemcpy(d_rows, A_d->rows, (nrows + 1) * sizeof(uint), hipMemcpyHostToDevice);
    hipMemcpy(d_cols, A_d->cols, nnz * sizeof(uint), hipMemcpyHostToDevice);
    hipMemcpy(d_vals, A_d->vals, nnz * sizeof(double), hipMemcpyHostToDevice);
    hipMemcpy(_d_b, _b, nrows * sizeof(double), hipMemcpyHostToDevice);

    hipMemset(d_r0, 0, nrows * sizeof(double));


    float* q_d_r0 = NULL;
    float* q_V = NULL;
    hipMalloc((void**) &q_d_r0, N * sizeof(float));
    hipMalloc((void**) &q_V, N * (RESTART_TIMES + 2) * sizeof(float));

    double * f64_d_tmp_v = NULL;
    hipMalloc((void**) &f64_d_tmp_v, sizeof(double));

    // ================= Prepare for hipSparse SPMV ====================
    hipsparseSpMatDescr_t hipsparse_matA;
    hipsparseCreateCsr(&hipsparse_matA,
                       nrows, ncols, nnz,
                       (void*)d_rows, (void*)d_cols, (void*)d_vals,
                       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I,
                       HIPSPARSE_INDEX_BASE_ZERO,
                       HIP_R_64F);   // 数据类型 double

    hipsparseHandle_t hipsparse_handle;
    hipsparseCreate(&hipsparse_handle);

    hipsparseDnVecDescr_t desc_d_x_d, desc_d_r0;
    hipsparseCreateDnVec(&desc_d_x_d, ncols, (void*)d_x_d, HIP_R_64F);
    hipsparseCreateDnVec(&desc_d_r0, N, (void*)d_r0, HIP_R_64F);

    hipsparseDnVecDescr_t desc_V[RESTART_TIMES + 2];

    for(int i = 0; i < RESTART_TIMES + 2; i++) {
        hipsparseCreateDnVec(&desc_V[i], N, (void*) ( V + i * N), HIP_R_64F);
    }

    hipsparseDnVecDescr_t desc_q_V[RESTART_TIMES + 2];

    for(int i = 0; i < RESTART_TIMES + 2; i++) {
        hipsparseCreateDnVec(&desc_q_V[i], N, (void*) ( q_V + i * N), HIP_R_32F);
    }

    double hipsparse_alpha = 1.0, hipsparse_beta = 0.0;
    float hipsparse_alpha_32 = 1.0, hipsparse_beta_32 = 0.0;

    // =======如果已移植为DCU代码，请更换为下列计时==========
    hipEvent_t test_start_event, test_stop_event;
    hipEventCreate(&test_start_event);
    hipEventCreate(&test_stop_event);
    hipEventRecord(test_start_event, 0);

    size_t hipsparse_bufferSize = 0;
    void* hipsparse_dBuffer = nullptr;
    hipsparseSpMV_bufferSize(hipsparse_handle,
                             HIPSPARSE_OPERATION_NON_TRANSPOSE,
                             &hipsparse_alpha,
                             hipsparse_matA,
                             desc_d_x_d,
                             &hipsparse_beta,
                             desc_d_r0,
                             HIP_R_64F,
                             HIP_SPARSE_ALGR,
                             &hipsparse_bufferSize);

    hipMalloc(&hipsparse_dBuffer, hipsparse_bufferSize);

    hipsparseSpMV_preprocess(hipsparse_handle,
                             HIPSPARSE_OPERATION_NON_TRANSPOSE,
                             &hipsparse_alpha,
                             hipsparse_matA,
                             desc_d_x_d,
                             &hipsparse_beta,
                             desc_d_r0,
                             HIP_R_64F,
                             HIP_SPARSE_ALGR,
                             &hipsparse_dBuffer);

    float* d_vals_f32 = NULL;
    hipMalloc((void **) &d_vals_f32, nnz * sizeof(float));
    transform_dcu<double, float>(d_vals, d_vals_f32, nnz);
    hipDeviceSynchronize();

    hipsparseSpMatDescr_t hipsparse_matA_f32;
    hipsparseCreateCsr(&hipsparse_matA_f32,
                       nrows, ncols, nnz,
                       (void*)d_rows, (void*)d_cols, (void*)d_vals_f32,
                       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I,
                       HIPSPARSE_INDEX_BASE_ZERO,
                       HIP_R_32F);

    size_t hipsparse_bufferSize_f32 = 0;
    void* hipsparse_dBuffer_f32 = nullptr;
    hipsparseSpMV_bufferSize(hipsparse_handle,
                             HIPSPARSE_OPERATION_NON_TRANSPOSE,
                             &hipsparse_alpha_32,
                             hipsparse_matA_f32,
                             desc_q_V[0],
                             &hipsparse_beta_32,
                             desc_q_V[1],
                             HIP_R_32F,
                             HIP_SPARSE_ALGR,
                             &hipsparse_bufferSize_f32);

    hipMalloc(&hipsparse_dBuffer_f32, hipsparse_bufferSize_f32);

    hipsparseSpMV_preprocess(hipsparse_handle,
                             HIPSPARSE_OPERATION_NON_TRANSPOSE,
                             &hipsparse_alpha_32,
                             hipsparse_matA_f32,
                             desc_q_V[0],
                             &hipsparse_beta_32,
                             desc_q_V[1],
                             HIP_R_32F,
                             HIP_SPARSE_ALGR,
                             &hipsparse_dBuffer_f32);

    const uint REORTH_NUMS = N > (1 << 20) ? 1 : 2;
 
    // 任何对稀疏矩阵的预处理操作，如稀疏矩阵压缩格式转换、非零元数组或向量的精度转换、稀疏矩阵的非零元特征计算等，均需放在计时范围内，相关内存申请和释放除外

    /****GMRES计算过程****/
    do
    {
                // ==========外迭代============
        spmv_dcu<double>(
            d_rows, d_cols, d_vals,
            d_x_d, V, N, ncols, nnz, 
            desc_d_x_d, desc_V[0], hipsparse_dBuffer,
            hipsparse_handle, hipsparse_matA
        );  // 不可修改此步操作中相关数据的存储精度和SpMV计算精度

        alpha = -1.0;

        // TODO (Shiver): Consider fusing
        daxpy_dcu<double>(alpha, _d_b, V, N);
        

        calculateNorm_dcu<double>(V, f64_norm_buf1, f64_norm_buf2, f64_d_tmp_v, N);

        hipMemcpy(&beta, f64_d_tmp_v, sizeof(double), hipMemcpyDeviceToHost);

        if(beta < (1e-6 - 1e-9) * init_res) {
            break;
        }

        alpha = -1.0 / beta;
        dscal_dcu<double>(alpha, V, N);
        transform_dcu<double, float>(V, q_V, N);

        // 初始化残差向量
        // We choose to fill s[1:RESTART_TIMES]
        memset(s, 0, (RESTART_TIMES + 1) * sizeof(double));
        s[0] = beta;

        resid = std::abs(beta);
        i = -1;

        if (iteration >= ITERATION_LIMIT)
        {
            break;
        }
        do
        {
            i++;
            iteration++;

            // 我们将重正交化需要的 prev_norm 放在 d_tmp_t_H，这样能合并一次 Memcpy
            float* d_prev_norm = d_tmp_t_H + i * (RESTART_TIMES + 2) + RESTART_TIMES + 1;
            float* h_prev_norm = h_tmp_H + i * (RESTART_TIMES + 2) + RESTART_TIMES + 1;

            // 我们直接将 V_{i+1} 作为 r0 的物理存储位置（尽管逻辑上他们不相联），
            // 这样可以节省在内迭代末尾将 r0 复制回 V 的操作 
            double* const d_r0 = V + (i + 1) * N;

            // q_d_r0 即float 精度的 d_r0。通过降精度可以降低 dotProduct 这种
            // Memory-Bound 算子的延迟
            float* const q_d_r0 = q_V + (i + 1) * N;

            // 我们将 RESTART_TIMES 次数的内迭代分了组，只有在每组末尾才会判断 resid 是否满足退出门槛
            // 这样组内就不会有 DeviceToHost 的 Memcopy，减少了global的同步
            const int work_idx = i % GROUP_SIZE;
            const int group_idx = i / GROUP_SIZE;

            uint end_of_group = (work_idx == (GROUP_SIZE - 1) || (i + 1 >= RESTART_TIMES));
            uint need_reorth = (work_idx == (GROUP_SIZE - 1) || (i + 1 >= RESTART_TIMES));

            // 使用 hipSparse的 spmv 实现
            spmv_dcu<float>(
                d_rows, d_cols, d_vals_f32,
                q_V + i * N, q_d_r0, N, ncols, nnz, 
                desc_q_V[i], desc_q_V[i + 1], hipsparse_dBuffer_f32,
                hipsparse_handle, hipsparse_matA_f32
            );

            
            // 我们只会在每组末尾进行重正交化，因此这时需要计算重正交前的norm，与重正交后的norm作对比
            if(need_reorth) {
                calculateNorm_dcu<float>(
                    q_d_r0,
                    (float*) f64_norm_buf1,
                    (float*) f64_norm_buf2,
                    d_prev_norm,
                    N
                );
            }

            batched_dotProduct_dcu_vec<float>(
                q_d_r0, q_V, 
                d_orth_dp_buf1, d_orth_dp_buf2,
                d_tmp_t_H + i * (RESTART_TIMES + 2), N, i + 1
            );

            batched_axpy_nrm2_dcu<float>(
                N, i+1, -1,
                d_tmp_t_H + i * (RESTART_TIMES + 2),
                q_V, q_d_r0, 
                d_tmp_t_H + i * (RESTART_TIMES + 2) + (i + 1),
                (float*) f64_norm_buf1,
                (float*) f64_norm_buf2
            );

            if(!end_of_group) {
                d_divide_dcu<float>(d_tmp_t_H + i * (RESTART_TIMES + 2) + (i + 1), q_d_r0, N);
            }

            // 在组的末尾计算 residue，并进行重正交化
            if(end_of_group) {
                // Write back h_tmp_H
                const int group_st = group_idx * GROUP_SIZE;
                const int group_ed = i;

                // 将缓存的 H 矩阵写回 Host
                hipMemcpy(
                    h_tmp_H + group_st * (RESTART_TIMES + 2), 
                    d_tmp_t_H + group_st * (RESTART_TIMES + 2), 
                    (group_ed - group_st + 1) * (RESTART_TIMES + 2) * sizeof(float), 
                    hipMemcpyDeviceToHost
                );

                // 从该组的第一个迭代开始，回溯性计算 resid
                for(int idx = group_st; idx <= group_ed; idx++) {
                    const int cur_i = i - (group_ed - idx);

                    // 在组末尾进行重正交化
                    if(idx == group_ed) {
                        // 如果正交化前后 norm 损失太多，就进行重正交化
                        if (h_tmp_H[cur_i * (RESTART_TIMES + 2) + cur_i + 1] < REORTHOGONALIZE_THRESHOLD * h_prev_norm[0]) {
                            // orthogonalize_steps_dcu<float>(
                            //     q_d_r0, q_V, d_orth_dp_buf1, d_orth_dp_buf2,
                            //     d_tmp_t_H_dummy, N, cur_i
                            // );
                        
                            // calculateNorm_dcu<float>(
                            //     q_d_r0, 
                            //     (float* ) f64_norm_buf1, 
                            //     (float* ) f64_norm_buf2,
                            //     d_tmp_t_H  + cur_i * (RESTART_TIMES + 2) + cur_i + 1,
                            //     N
                            // );
                            // printf("DEBUG: reorth\n");
                            
                            for(int i = 0; i < REORTH_NUMS; i++) {
                                batched_dotProduct_dcu_vec<float>(
                                    q_d_r0, q_V, 
                                    d_orth_dp_buf1, d_orth_dp_buf2,
                                    d_tmp_t_H_dummy, N, cur_i+1
                                );

                                batched_axpy_nrm2_dcu<float>(
                                    N, cur_i+1, -1,
                                    d_tmp_t_H_dummy,
                                    q_V, q_d_r0, 
                                    d_tmp_t_H  + cur_i * (RESTART_TIMES + 2) + cur_i + 1,
                                    (float*) f64_norm_buf1,
                                    (float*) f64_norm_buf2
                                );

                                // DEBUG_print_device_mem(d_tmp_t_H_dummy, cur_i+1);

                                daxpy_dcu<float>(1.0, d_tmp_t_H_dummy, d_tmp_t_H + cur_i * (RESTART_TIMES + 2), cur_i + 1);
                            }
                        }
                        hipMemcpy(
                                h_tmp_H + cur_i * (RESTART_TIMES + 2), 
                                d_tmp_t_H + cur_i * (RESTART_TIMES + 2), 
                                (cur_i + 2) * sizeof(float), 
                                hipMemcpyDeviceToHost
                            );
                        
                        d_divide_dcu<float>(d_tmp_t_H + cur_i * (RESTART_TIMES + 2) + (cur_i + 1), q_V + (cur_i + 1) * N, N);
                        transform_dcu<float, double>(q_V + (cur_i + 1) * N, V + (cur_i + 1) * N, N); 
                    }

                    for (int k = 0; k <= cur_i + 1; k++) {
                        // printf("h_tmp_H[cur_i * (RESTART_TIMES + 1) + k]: %f\n", h_tmp_H[cur_i * (RESTART_TIMES + 1) + k]);
                        H[k * RESTART_TIMES + cur_i] = h_tmp_H[cur_i * (RESTART_TIMES + 2) + k];
                    }

                    rotation2(RESTART_TIMES, H, cs, sn, s, cur_i);
                    resid = std::abs(s[cur_i + 1]);
// std::cout << "iter: " << iteration << " resid: " << resid << std::endl;
                }

                if (resid <= RESID_LIMIT * 0.98) {
                    // std::cout << "jump out of inner iter" << std::endl;
                    break;
                }
            }

            if (iteration >= ITERATION_LIMIT)
            {
                break;
            }
        } while (i + 1 < RESTART_TIMES && iteration <= ITERATION_LIMIT);

        // 求解上三角系统
        sovlerTri(RESTART_TIMES, i, H, s);

        transform_dcu<float, double>(q_V, V, (i+1)*N);

        hipMemcpy(d_s, s, (i + 1) * sizeof(double), hipMemcpyHostToDevice);
        batched_daxpy_dcu<double>(1.0, d_s, V, d_x_d, N, (i + 1));
    } while (iteration <= ITERATION_LIMIT);

    // auto stop = std::chrono::high_resolution_clock::now();                  //禁止修改
    // std::chrono::duration<float, std::milli> duration = stop - start;       //禁止修改
    // float test_time = duration.count();                                     //禁止修改
    // =======如果已移植为DCU代码，请更换为下列计时==========
    hipEventRecord(test_stop_event, 0);                                  //禁止修改  
    hipEventSynchronize(test_stop_event);                                //禁止修改
    float test_time = 0.0;                                               //禁止修改
    hipEventElapsedTime(&test_time, test_start_event, test_stop_event);  //禁止修改

    hipMemcpy(x_d, d_x_d, N * sizeof(double), hipMemcpyDeviceToHost);

    hipFree(d_rows);
    hipFree(d_cols);
    hipFree(d_vals);
    hipFree(d_x_d);
    hipFree(d_r0);
    hipFree(_d_b);
    hipFree(d_partial_sums);
    hipFree(d_orth_dp_buf1);
    hipFree(d_orth_dp_buf2);
    hipFree(f64_norm_buf1);
    hipFree(f64_norm_buf2);

    hipFree(d_s);

    hipFree(q_d_r0);
    hipFree(q_V);

    free(h_partial_sums);

    hipFree(sn);hipFree(cs);hipFree(H);
    hipFree(s);hipFree(V);
    hipsparseDestroy(hipsparse_handle);
    hipsparseDestroySpMat(hipsparse_matA);
    hipsparseDestroySpMat(hipsparse_matA_f32);
    hipsparseDestroyDnVec(desc_d_x_d);
    hipsparseDestroyDnVec(desc_d_r0);
    for(int i = 0; i < RESTART_TIMES + 1; i++) {
        hipsparseDestroyDnVec(desc_V[i]);
        hipsparseDestroyDnVec(desc_q_V[i]);
    }

    hipFree(d_tmp_t_H);
    free(h_tmp_H);

    hipFree(d_tmp_t_H_dummy);

    hipFree(d_alphas);
    hipFree(hipsparse_dBuffer);
    hipFree(f64_d_tmp_v);
    


    return make_tuple(iteration, test_time, resid / init_res);              //禁止修改
}

RESULT gmres(SpM<double> *A_d, double *x_d, double *_b) {
    const uint N = A_d->nrows;

    double* x_d_tmp = NULL;
    x_d_tmp = (double*) malloc(N * sizeof(double));
    for(int i = 0; i < N; i++) {
        x_d_tmp[i] = x_d[i];
    }
    // Warm-up
    gmres_core(A_d, x_d_tmp, _b);

    free(x_d_tmp);

    return gmres_core(A_d, x_d, _b);
}

template void rotation2<float >(uint Am, float *H, float *cs, float *sn, float *s, uint i);
template void rotation2<double>(uint Am, double *H, double *cs, double *sn, double *s, uint i);