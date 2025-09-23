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

void applyRotation(double &dx, double &dy, double &cs, double &sn)
{
    double temp = cs * dx + sn * dy;
    dy = (-sn) * dx + cs * dy;
    dx = temp;
}

void generateRotation(double &dx, double &dy, double &cs, double &sn)
{
    if (dx == double(0))
    {
        cs = double(0);
        sn = double(1);
    }
    else
    {
        double scale = fabs(dx) + fabs(dy);
        double norm = scale * std::sqrt(fabs(dx / scale) * fabs(dx / scale) +
                                        fabs(dy / scale) * fabs(dy / scale));
        double alpha = dx / fabs(dx);
        cs = fabs(dx) / norm;
        sn = alpha * dy / norm;
    }
}


void rotation2(uint Am, double *H, double *cs, double *sn, double *s, uint i)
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
    // hipMalloc((void**) &s, (RESTART_TIMES + 1) * sizeof(double));

    double *H = NULL;
    H = (double*) calloc((RESTART_TIMES + 1) * RESTART_TIMES, sizeof(double));
    // hipMalloc((void**) &H, (RESTART_TIMES + 1) * RESTART_TIMES * sizeof(double));

    double *cs = NULL;
    cs = (double*) calloc(RESTART_TIMES, sizeof(double));
    // hipMalloc((void**) &cs, RESTART_TIMES * sizeof(double));

    double *sn = NULL;
    sn = (double*)calloc(RESTART_TIMES, sizeof(double));
    // hipMalloc((void**) &sn, RESTART_TIMES * sizeof(double));

    double H_cpu;
    double beta_cpu;

    double alpha;
    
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
    double *d_alphas = NULL;
    double *d_tmp_H = NULL;
    double *h_tmp_H = NULL;

    int orth_dp_max_blocks = (N + DOTPRODUCT_BLOCK_SIZE - 1) / DOTPRODUCT_BLOCK_SIZE;
    double* d_orth_dp_buf1 = NULL;
    double* d_orth_dp_buf2 = NULL;
    hipMalloc((void**)&d_orth_dp_buf1, orth_dp_max_blocks * sizeof(double));
    hipMalloc((void**)&d_orth_dp_buf2, orth_dp_max_blocks * sizeof(double));


    hipMalloc((void **) &d_rows, (nrows + 1) * sizeof(uint));
    hipMalloc((void **) &d_cols, nnz * sizeof(uint));
    hipMalloc((void **) &d_vals, nnz * sizeof(double));
    hipMalloc((void **) &d_x_d, nrows * sizeof(double));
    hipMalloc((void **) &d_r0, nrows * sizeof(double));
    hipMalloc((void **) &_d_b, nrows * sizeof(double));
    hipMalloc((void **) &d_partial_sums, NORM_BLOCKS_PER_GRID * sizeof(double));
    h_partial_sums = (double*) malloc(NORM_BLOCKS_PER_GRID * sizeof(double));

    hipMalloc((void **) &d_alphas, (RESTART_TIMES + 1) * sizeof(double));
    hipMalloc((void **) &d_tmp_H, (RESTART_TIMES + 1) * sizeof(double));
    h_tmp_H = (double*) malloc((RESTART_TIMES + 1) * sizeof(double));


    hipMemcpy(d_x_d, x_d, nrows * sizeof(double), hipMemcpyHostToDevice);
    hipMemcpy(d_rows, A_d->rows, (nrows + 1) * sizeof(uint), hipMemcpyHostToDevice);
    hipMemcpy(d_cols, A_d->cols, nnz * sizeof(uint), hipMemcpyHostToDevice);
    hipMemcpy(d_vals, A_d->vals, nnz * sizeof(double), hipMemcpyHostToDevice);
    hipMemcpy(_d_b, _b, nrows * sizeof(double), hipMemcpyHostToDevice);

    hipMemset(d_r0, 0, nrows * sizeof(double));

     
    // auto start = std::chrono::high_resolution_clock::now(); //禁止修改    
    
    // 创建稀疏矩阵描述符 (CSR)
    hipsparseSpMatDescr_t hipsparse_matA;
    hipsparseCreateCsr(&hipsparse_matA,
                       nrows, ncols, nnz,
                       (void*)d_rows, (void*)d_cols, (void*)d_vals,
                       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I,
                       HIPSPARSE_INDEX_BASE_ZERO,
                       HIP_R_64F);   // 数据类型 double

    hipsparseHandle_t hipsparse_handle;
    hipsparseCreate(&hipsparse_handle);

    // Create vector description(used for hipSparse)
    hipsparseDnVecDescr_t desc_d_x_d, desc_d_r0;
    hipsparseCreateDnVec(&desc_d_x_d, ncols, (void*)d_x_d, HIP_R_64F);
    hipsparseCreateDnVec(&desc_d_r0, N, (void*)d_r0, HIP_R_64F);

    hipsparseDnVecDescr_t desc_V[RESTART_TIMES + 1];
    for(int i = 0; i < RESTART_TIMES + 1; i++) {
        hipsparseCreateDnVec(&desc_V[i], ncols, (void*) ( V + i * N), HIP_R_64F);
    }

    double hipsparse_alpha = 1.0, hipsparse_beta = 0.0;

    // 查询 buffer 大小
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
                             HIPSPARSE_MV_ALG_DEFAULT,
                             &hipsparse_bufferSize);

    hipMalloc(&hipsparse_dBuffer, hipsparse_bufferSize);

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
        spmv_dcu(
            d_rows, d_cols, d_vals,
            d_x_d, d_r0, N, ncols, nnz, 
            desc_d_x_d, desc_d_r0, hipsparse_dBuffer,
            hipsparse_handle, hipsparse_matA
        );  // 不可修改此步操作中相关数据的存储精度和SpMV计算精度

        alpha = -1.0;
        daxpy_dcu(alpha, _d_b, d_r0, N);

        // calculateNorm_dcu synchronize automatically
        beta = calculateNorm_dcu(d_r0, d_partial_sums, h_partial_sums, N);

        alpha = -1.0 / beta;
        dscal_dcu(alpha, d_r0, N);

        dcopy_dcu(d_r0, V, N);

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

            spmv_dcu(
                d_rows, d_cols, d_vals, 
                V + i * N, d_r0, N, ncols, nnz, 
                desc_V[i], desc_d_r0, hipsparse_dBuffer,
                hipsparse_handle, hipsparse_matA
            );

            // =========== DEBUG ===========
            // hipDeviceSynchronize();
            // printf("d_r0: ");
            // double *h_r0 = NULL;
            // h_r0 = (double*) malloc(10 * sizeof(double));
            // hipMemcpy(h_r0, d_r0, 10 * sizeof(double), hipMemcpyDeviceToHost);
            // for(int i = 0; i < 10; i++) {
            //     printf("%f ", h_r0[i]);
            // }
            // printf("\n");
            // free(h_r0);
            // =========== DEBUG ===========

            orthogonalize_steps_dcu(
                d_r0, V, d_orth_dp_buf1, d_orth_dp_buf2,
                d_alphas, d_tmp_H, h_tmp_H, H, N, i
            );
            // for (k = 0; k <= i; k++)
            // {
            //     // `dotProduct_dcu` synchronize automatically
            //     H[k * RESTART_TIMES + i] = dotProduct_dcu(d_r0, V + k * N, d_partial_sums, h_partial_sums, N);
            //     hipDeviceSynchronize();
                
            //     alpha = -H[k * RESTART_TIMES + i];
            //     // printf("alpha: %f\n", alpha);

            //     daxpy_dcu(alpha, V + N * k, d_r0, N);
            // }

            H[(i + 1) * RESTART_TIMES + i] = calculateNorm_dcu(d_r0,d_partial_sums, h_partial_sums, N);

            alpha = 1.0 / H[(i + 1) * RESTART_TIMES + i];
            dscal_dcu(alpha, d_r0, N);
            dcopy_dcu(d_r0, V + N * (i + 1), N);

            rotation2(RESTART_TIMES, H, cs, sn, s, i);
            hipDeviceSynchronize();

            resid = std::abs(s[i + 1]);
            // std::cout << "iteration " << iteration << ", resid = " << resid/init_res << std::endl;

            if (resid <= RESID_LIMIT || iteration >= ITERATION_LIMIT)
            {
                break;
            }

        } while (i + 1 < RESTART_TIMES && iteration <= ITERATION_LIMIT);


        // *********** DEBUG ***********
        // std::cout << "First ten elements of s: " <<std::endl;
        // for(int i = 0; i < 10; i++) {
        //     printf("%f ", s[i]);
        // } 
        // std::cout << std::endl << std::endl;

        // std::cout << "First ten elements of H: " <<std::endl;
        // for(int i = 0; i < 10; i++) {
        //     printf("%f ", H[i]);
        // } 
        // std::cout << std::endl << std::endl;
        // ************ DEBUG ********** 

        // TODO(Shiver): remove this if plausible
        hipDeviceSynchronize();

        // 求解上三角系统
        sovlerTri(RESTART_TIMES, i, H, s);

        // 更新解
        for (j = 0; j <= i; j++)
        {
            daxpy_dcu(s[j], V + j * N, d_x_d, N);
        }

        // TODO(Shiver): remove this if plausible
        hipDeviceSynchronize();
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


    free(h_partial_sums);


    hipStreamDestroy(stream);

    hipFree(sn);hipFree(cs);hipFree(H);
    hipFree(s);hipFree(V);
    hipsparseDestroy(hipsparse_handle);
    hipsparseDestroySpMat(hipsparse_matA);
    hipsparseDestroyDnVec(desc_d_x_d);
    hipsparseDestroyDnVec(desc_d_r0);
    for(int i = 0; i < RESTART_TIMES + 1; i++) {
        hipsparseDestroyDnVec(desc_V[i]);

    }

    hipFree(d_tmp_H);
    hipFree(d_alphas);
    hipFree(hipsparse_dBuffer);
    free(h_tmp_H);

    return make_tuple(iteration, test_time, resid / init_res);              //禁止修改
}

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
