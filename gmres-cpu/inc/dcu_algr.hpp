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
#include <hipsparse.h>
#include "sparseMatrix.hpp"


/*
 * We assume NORM_BLOCK_SIZE and DOTPRODUCT_BLOCK_SIZE
 * be power of 2
 */
const int NORM_BLOCK_SIZE = 256;
const int DOTPRODUCT_BLOCK_SIZE = 256;

void dscal_dcu(double alpha, double* x, uint N);

void daxpy_dcu(double alpha, const double* x, double* y, uint N);

void spmv_dcu(const uint* d_rowPtr, const uint* d_colInd, const double* d_values,
          const double* d_x, double* d_y, uint numRows, uint numCols, uint nnz, 
          hipsparseHandle_t handle, hipsparseSpMatDescr_t matA);

double calculateNorm_dcu(const double* vec, double* d_partial_sums, double *h_partial_sums, uint N);

void rotation2_dcu(uint Am, double *H, double *cs, double *sn, double *s, uint i);

void dcopy_dcu(const double* src, double* dst, uint N);

void sovlerTri_dcu(int Am, int i, double *H, double *s);

double dotProduct_dcu(const double* x, const double* y, double* d_partial_sums, double *h_partial_sums, uint N);

void dfill_dcu(double *s, double val,int N);

#endif
