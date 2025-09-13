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
#include "sparseMatrix.hpp"

const int NORM_BLOCK_SIZE = 1024;

void dscal_dcu(double alpha, double* x, uint N);

void daxpy_dcu(double alpha, const double* x, double* y, uint N);

void spmv_dcu(const uint* d_rowPtr, const uint* d_colInd, const double* d_values,
          const double* d_x, double* d_y, uint numRows);

double calculateNorm_dcu(const double* vec, double* d_partial_sums, double *h_partial_sums, uint N);
#endif
