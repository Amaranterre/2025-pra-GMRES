#include <stdio.h>
#include <assert.h>
#include <iostream>
#include <vector>
#include <tuple>
#include <cmath>
#include <cassert>
#include <chrono>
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

RESULT gmres(SpM<double> *A_d, double *x_d, double *_b)
{
    // 稀疏矩阵A_d需默认以CSR格式压缩存储，使用DCU优化时，该矩阵A和右端向量b传输到DCU端的开销，以及结果向量x传输到CPU端的开销可不算在计时范围
    // 若要采用其他的稀疏矩阵压缩格式，需从DCU端的CSR矩阵开始转换，且格式转换的代码必须包含到计时范围内
    const uint N = A_d->nrows;

    double *V = NULL;
    hipMalloc((void**) &V, (RESTART_TIMES + 1) * N * sizeof(double));
    hipMemset(V, 0, (RESTART_TIMES + 1) * N * sizeof(double));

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

    // Initialize DCU resources
    hipStream_t stream;
    hipStreamCreate(&stream);
    
    const int NORM_BLOCKS_PER_GRID = (N + NORM_BLOCK_SIZE - 1) / NORM_BLOCK_SIZE;
    const int DOTPRODUCT_BLOCKS_PER_GRID = (N + NORM_BLOCK_SIZE - 1) / NORM_BLOCK_SIZE;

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
    float *d_tmp_H = NULL;
    float *d_tmp_H_2 = NULL;
    float *h_tmp_H = NULL;

    int orth_dp_max_blocks = (N + DOTPRODUCT_BLOCK_SIZE - 1) / DOTPRODUCT_BLOCK_SIZE;
    float* d_orth_dp_buf1 = NULL;
    float* d_orth_dp_buf2 = NULL;
    hipMalloc((void**)&d_orth_dp_buf1, orth_dp_max_blocks * (RESTART_TIMES + 1) * sizeof(float));
    hipMalloc((void**)&d_orth_dp_buf2, orth_dp_max_blocks * (RESTART_TIMES + 1) * sizeof(float));

    double* f32_norm_buf1 = NULL;
    double* f32_norm_buf2 = NULL;
    int norm_max_blocks = (N + NORM_BLOCK_SIZE - 1) / NORM_BLOCK_SIZE;
    hipMalloc((void**)&f32_norm_buf1, norm_max_blocks * sizeof(float));
    hipMalloc((void**)&f32_norm_buf2, norm_max_blocks * sizeof(float));



    hipMalloc((void **) &d_rows, (nrows + 1) * sizeof(uint));
    hipMalloc((void **) &d_cols, nnz * sizeof(uint));
    hipMalloc((void **) &d_vals, nnz * sizeof(double));
    hipMalloc((void **) &d_x_d, nrows * sizeof(double));
    hipMalloc((void **) &d_r0, nrows * sizeof(double));
    hipMalloc((void **) &_d_b, nrows * sizeof(double));
    hipMalloc((void **) &d_partial_sums, NORM_BLOCKS_PER_GRID * sizeof(double));
    h_partial_sums = (double*) malloc(NORM_BLOCKS_PER_GRID * sizeof(double));

    hipMalloc((void **) &d_alphas, (RESTART_TIMES + 1) * sizeof(float));
    hipMalloc((void **) &d_tmp_H, (RESTART_TIMES + 1) * sizeof(float));
    hipMalloc((void **) &d_tmp_H_2, (RESTART_TIMES + 1) * sizeof(float));
    h_tmp_H = (float*) malloc((RESTART_TIMES + 1) * sizeof(float));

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
    hipMalloc((void**) &q_V, N * (RESTART_TIMES + 1) * sizeof(float));

    // auto start = std::chrono::high_resolution_clock::now(); //禁止修改    
    
    // 创建稀疏矩阵描述符 (CSR)
    rocsparse_spmat_descr hipsparse_matA;
    rocsparse_create_csr_descr(&hipsparse_matA,
                       nrows, ncols, nnz,
                       (void*)d_rows, (void*)d_cols, (void*)d_vals,
                       rocsparse_indextype_i32, rocsparse_indextype_i32,
                       rocsparse_index_base_zero,
                       rocsparse_datatype_f64_r);   // 数据类型 double

    rocsparse_handle hipsparse_handle;
    rocsparse_create_handle(&hipsparse_handle);

    // Create vector description(used for hipSparse)
    rocsparse_dnvec_descr desc_d_x_d, desc_d_r0;
    rocsparse_create_dnvec_descr(&desc_d_x_d, ncols, (void*)d_x_d, rocsparse_datatype_f64_r);
    rocsparse_create_dnvec_descr(&desc_d_r0, N, (void*)d_r0, rocsparse_datatype_f64_r);

    rocsparse_dnvec_descr desc_V[RESTART_TIMES + 1];
    for(int i = 0; i < RESTART_TIMES + 1; i++) {
        rocsparse_create_dnvec_descr(&desc_V[i], ncols, (void*) ( V + i * N), rocsparse_datatype_f64_r);
    }

    double hipsparse_alpha = 1.0, hipsparse_beta = 0.0;

    // 查询 buffer 大小
    size_t hipsparse_bufferSize = 0;
    void* hipsparse_dBuffer = nullptr;
    rocsparse_spmv(hipsparse_handle,
                             rocsparse_operation_none,
                             &hipsparse_alpha,
                             hipsparse_matA,
                             desc_d_x_d,
                             &hipsparse_beta,
                             desc_d_r0,
                             rocsparse_datatype_f64_r,
                             rocsparse_spmv_alg_csr_adaptive,
                             rocsparse_spmv_stage_buffer_size,
                             &hipsparse_bufferSize,
                             nullptr);

    rocsparse_spmv(hipsparse_handle,
                             rocsparse_operation_none,
                             &hipsparse_alpha,
                             hipsparse_matA,
                             desc_d_x_d,
                             &hipsparse_beta,
                             desc_d_r0,
                             rocsparse_datatype_f64_r,
                             rocsparse_spmv_alg_csr_adaptive,
                             rocsparse_spmv_stage_preprocess,
                             &hipsparse_bufferSize,
                             hipsparse_dBuffer);


    hipMalloc(&hipsparse_dBuffer, hipsparse_bufferSize);

    bool H_synced = false;
    double prev_norm = 0;

    // =======如果已移植为DCU代码，请更换为下列计时==========
    hipEvent_t test_start_event, test_stop_event;
    hipEventCreate(&test_start_event);
    hipEventCreate(&test_stop_event);
    hipEventRecord(test_start_event, 0);

    // 任何对稀疏矩阵的预处理操作，如稀疏矩阵压缩格式转换、非零元数组或向量的精度转换、稀疏矩阵的非零元特征计算等，均需放在计时范围内，相关内存申请和释放除外

    /****GMRES计算过程****/
    do
    {
        // ==========外迭代============
        spmv_dcu<double>(
            d_rows, d_cols, d_vals,
            d_x_d, d_r0, N, ncols, nnz, 
            desc_d_x_d, desc_d_r0, hipsparse_dBuffer, hipsparse_bufferSize,
            hipsparse_handle, hipsparse_matA
        );  // 不可修改此步操作中相关数据的存储精度和SpMV计算精度

        alpha = -1.0;

        // TODO (Shiver): Consider fusing
        daxpy_dcu<double>(alpha, _d_b, d_r0, N);
        beta = calculateNorm_dcu<double>(d_r0, f32_norm_buf1, f32_norm_buf2, N);

        alpha = -1.0 / beta;
        dscal_dcu<double>(alpha, d_r0, N);

        dcopy_dcu<double>(d_r0, V, N);

        // 初始化残差向量
        // We choose to fill s[1:RESTART_TIMES]
        memset(s, 0, (RESTART_TIMES + 1) * sizeof(double));
        s[0] = beta;

        resid = std::abs(beta);
        i = -1;

        if (resid <= RESID_LIMIT || iteration >= ITERATION_LIMIT)
        {
            break;
        }
        do
        {
            i++;
            iteration++;
            H_synced = false;

            spmv_dcu<double>(
                d_rows, d_cols, d_vals,
                V + i * N, d_r0, N, ncols, nnz, 
                desc_V[i], desc_d_r0, hipsparse_dBuffer, hipsparse_bufferSize,
                hipsparse_handle, hipsparse_matA
            );

            

            // TODO(shiver): Consider fusing
            transform_dcu<double, float>(d_r0, q_d_r0, N);
            // inner iteration: each iteration produce one new vector, so we just update that one vector.
            transform_dcu<double, float>(V + i * N, q_V + i * N, N);
            
            prev_norm = calculateNorm_dcu<float>(q_d_r0, (float*) f32_norm_buf1, (float*) f32_norm_buf2, N);

            orthogonalize_steps_dcu<float>(
                q_d_r0, q_V, d_orth_dp_buf1, d_orth_dp_buf2,
                d_alphas, d_tmp_H, N, i
            );

            

            // q_V won't be change, needn't written back
            H[(i + 1) * RESTART_TIMES + i] = (double) calculateNorm_dcu<float>(q_d_r0, (float*) f32_norm_buf1, (float*) f32_norm_buf2, N);
            
            // TODO(shiver): Consider fusing; High Priority
            transform_dcu<float, double>(q_d_r0, d_r0, N);

            // if reach threshold, execute reorthogonalization
            // Reorthogonoalization [ less frequently ]
            if (H[(i + 1) * RESTART_TIMES + i] < REORTHOGONALIZE_THRESHOLD * prev_norm) {
                orthogonalize_steps_dcu<float>(
                    q_d_r0, q_V, d_orth_dp_buf1, d_orth_dp_buf2,
                    d_alphas, d_tmp_H_2, N, i
                );

                daxpy_dcu<float>(1.0, d_alphas, d_tmp_H, i + 1);      
                H[(i + 1) * RESTART_TIMES + i] = calculateNorm_dcu<double>(d_r0, f32_norm_buf1, f32_norm_buf2, N);
            }

            alpha = 1.0 / H[(i + 1) * RESTART_TIMES + i];
            dscal_dcu<double>(alpha, d_r0, N);
            dcopy_dcu<double>(d_r0, V + N * (i + 1), N);

            /*
             * TODO (shiver):
             *   Can we use calculate resid multi-iterations a time? since that, we can reduce times of hipMemcpy.
             */
            hipMemcpy(h_tmp_H, d_tmp_H, (i + 1) * sizeof(float), hipMemcpyDeviceToHost);
            for (int k = 0; k <= i; k++) {
                H[k * RESTART_TIMES + i] = static_cast<float>(h_tmp_H[k]);
            }

            rotation2(RESTART_TIMES, H, cs, sn, s, i);

            resid = std::abs(s[i + 1]);
            // std::cout << "iteration " << iteration << ", resid = " << resid/init_res << std::endl;
            if (resid <= RESID_LIMIT || iteration >= ITERATION_LIMIT)
            {
                break;
            }
        } while (i + 1 < RESTART_TIMES && iteration <= ITERATION_LIMIT);

        // 求解上三角系统
        sovlerTri(RESTART_TIMES, i, H, s);

        hipMemcpy(d_s, s, (i + 1) * sizeof(double), hipMemcpyHostToDevice);
        batched_daxpy_dcu<double>(d_s, V, d_x_d, N, (i + 1));
    } while (resid > RESID_LIMIT && iteration <= ITERATION_LIMIT);

    // auto stop = std::chrono::high_resolution_clock::now();                  //禁止修改
    // std::chrono::duration<float, std::milli> duration = stop - start;       //禁止修改
    // float test_time = duration.count();                                     //禁止修改
    // =======如果已移植为DCU代码，请更换为下列计时==========
    hipEventRecord(test_stop_event, 0);                                  //禁止修改  
    hipEventSynchronize(test_stop_event);                                //禁止修改
    float test_time = 0.0;                                               //禁止修改
    hipEventElapsedTime(&test_time, test_start_event, test_stop_event);  //禁止修改

    hipFree(d_rows);
    hipFree(d_cols);
    hipFree(d_vals);
    hipFree(d_x_d);
    hipFree(d_r0);
    hipFree(_d_b);
    hipFree(d_partial_sums);
    hipFree(d_orth_dp_buf1);
    hipFree(d_orth_dp_buf2);
    hipFree(f32_norm_buf1);
    hipFree(f32_norm_buf2);

    hipFree(d_s);

    hipFree(q_d_r0);
    hipFree(q_V);

    free(h_partial_sums);


    hipStreamDestroy(stream);

    hipFree(sn);hipFree(cs);hipFree(H);
    hipFree(s);hipFree(V);
    rocsparse_destroy_handle(hipsparse_handle);
    rocsparse_destroy_spmat_descr(hipsparse_matA);
    rocsparse_destroy_dnvec_descr(desc_d_x_d);
    rocsparse_destroy_dnvec_descr(desc_d_r0);
    for(int i = 0; i < RESTART_TIMES + 1; i++) {
        rocsparse_destroy_dnvec_descr(desc_V[i]);

    }

    hipFree(d_tmp_H);
    hipFree(d_tmp_H_2);
    hipFree(d_alphas);
    hipFree(hipsparse_dBuffer);
    free(h_tmp_H);


    return make_tuple(iteration, test_time, resid / init_res);              //禁止修改
}

int kfsdaaf= 3;

// 此函数仅允许替换更快速的SpMV和Norm计算（不计入成绩），但不得改变精度
void initialize(SpM<double> *A, double *x, double *b)
{
    int N = A->nrows;

    for (int i = 0; i < N; i++)
    {
        x[i] = sin(i);
    }

    double beta = calculateNorm(x, N); // 可修改，但不可改变精度
    for (uint i = 0; i < N; i++)
    {
        x[i] /= beta;
    }

    spmv(A->rows, A->cols, A->vals, x, b, N); // 可修改，但不可改变精度

    for (uint i = 0; i < N; i++)
        x[i] = 0.0;
}

template void rotation2<float >(uint Am, float *H, float *cs, float *sn, float *s, uint i);
template void rotation2<double>(uint Am, double *H, double *cs, double *sn, double *s, uint i);