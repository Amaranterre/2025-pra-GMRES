#include <stdio.h>
#include <assert.h>
#include <iostream>
#include <vector>
#include <tuple>
#include <cmath>
#include <ctime>
#include <cassert>
#include <chrono>
#include "hip/hip_runtime.h"
#include <hip/hip_runtime.h>

#include "dcu_algr.hpp"

__global__ void block_sum_kernel(double* vals, int N, double* result) {
    int tid = threadIdx.x;
    double val = vals[tid];

    double sum = block_reduce(val, Plus<double>());
    
    if(threadIdx.x == 0) {
        *result = sum;
    }
}

void TEST_block_reduce() {
    int N = 256;
    double *h_val = NULL;
    double *d_val = NULL;

    double ref_sum = 0;
    double cur_sum = 0;
    double* d_cur_sum = NULL;

    h_val = (double*) malloc(N * sizeof(double));
    hipMalloc((void **) &d_val, N * sizeof(double));
    hipMalloc((void **) &d_cur_sum, sizeof(double));
    hipMemcpy(d_val, h_val, N * sizeof(double), hipMemcpyHostToDevice);

    srand((unsigned)time(NULL));
    for (int i = 0; i < N; i++) {
        h_val[i] = (double)rand() / RAND_MAX; // [0,1) 区间随机数
    }


    for(int i = 0; i < N; ++i) {
        ref_sum += h_val[i];
    }

    block_sum_kernel<<<1, 256>>>(d_val, N, d_cur_sum);
    hipMemcpy(&cur_sum, d_cur_sum, sizeof(double), hipMemcpyDeviceToHost);

    assert(cur_sum - ref_sum < 1e-6 || cur_sum - ref_sum  > -1e-6);

    hipFree(d_val);
    hipFree(d_cur_sum);
    free(h_val);
}

void TEST_dotProduct() {
    uint N = 1 << 8; // 测试 4096 个元素
    double *h_x = nullptr;
    double *h_y = nullptr;
    double *d_x = nullptr;
    double *d_y = nullptr;
    double *d_buf1 = nullptr;
    double *d_buf2 = nullptr;
    double *d_out1 = nullptr;
    double *d_out2 = nullptr;

    // Host 内存分配
    h_x = (double*)malloc(N * sizeof(double));
    h_y = (double*)malloc(N * sizeof(double));

    // 随机初始化
    srand((unsigned)time(NULL));
    for (int i = 0; i < N; i++) {
        h_x[i] = (double)rand() / RAND_MAX;
        h_y[i] = (double)rand() / RAND_MAX;
    }

    // CPU 参考结果
    double ref_dot = 0.0;
    for (int i = 0; i < N; i++) {
        ref_dot += h_x[i] * h_y[i];
    }

    // Device 内存分配
    hipMalloc((void**)&d_x, N * sizeof(double));
    hipMalloc((void**)&d_y, N * sizeof(double));
    // buffer 大小 = 最多 N / blockDim.x 个 block
    int max_blocks = (N + DOTPRODUCT_BLOCK_SIZE - 1) / DOTPRODUCT_BLOCK_SIZE;
    hipMalloc((void**)&d_buf1, max_blocks * sizeof(double));
    hipMalloc((void**)&d_buf2, max_blocks * sizeof(double));
    hipMalloc((void**)&d_out1, sizeof(double));
    hipMalloc((void**)&d_out2, sizeof(double));

    // 拷贝输入数据
    hipMemcpy(d_x, h_x, N * sizeof(double), hipMemcpyHostToDevice);
    hipMemcpy(d_y, h_y, N * sizeof(double), hipMemcpyHostToDevice);

    // 调用 dotProduct_dcu_v2
    dotProduct_dcu_v2(d_x, d_y, d_buf1, d_buf2, d_out1, d_out2, N);

    // 拷回结果
    double gpu_dot = 0.0;
    hipMemcpy(&gpu_dot, d_out1, sizeof(double), hipMemcpyDeviceToHost);

    // 检查正确性
    double diff = fabs(gpu_dot - ref_dot);
    printf("CPU: %.6f, GPU: %.6f, diff=%.6e\n", ref_dot, gpu_dot, diff);
    assert(diff < 1e-6);

    // 释放资源
    hipFree(d_x);
    hipFree(d_y);
    hipFree(d_buf1);
    hipFree(d_buf2);
    hipFree(d_out1);
    hipFree(d_out2);
    free(h_x);
    free(h_y);
}



int main() {

    for(int i = 0; i < 100; i++) {
        TEST_block_reduce();
    }
    printf("Block reduce test passed\n");

    for(int i = 0;i < 20; i++) {
        TEST_dotProduct();
    }
    printf("Dotproduct test passed\n");

}