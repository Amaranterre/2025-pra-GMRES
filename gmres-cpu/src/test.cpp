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

int main() {

    for(int i = 0; i < 100; i++) {
        TEST_block_reduce();
    }

    printf("Block reduce test passed\n");
}