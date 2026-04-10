#ifndef MATRIX_H
#define MATRIX_H

/*
 * matrix.h — Matrix type and BLAS/LAPACK wrapper declarations
 *
 * All matrices are stored in column-major (Fortran) order to match LAPACK
 * conventions. Element (i, j) is at: data[j * rows + i]
 *
 * This layout means the leading dimension (lda) passed to BLAS/LAPACK is
 * always equal to `rows`, NOT `cols`. This is the single most common source
 * of bugs when using LAPACK from C.
 */

#include <stddef.h>

/* -------------------------------------------------------------------------
 * Core type
 * ---------------------------------------------------------------------- */

typedef struct {
    double *data;  /* heap-allocated, column-major */
    int     rows;
    int     cols;
} Matrix;

/* Index element (i, j) — column-major */
#define MAT(m, i, j)  ((m)->data[(j) * (m)->rows + (i)])

/* -------------------------------------------------------------------------
 * Lifecycle
 * ---------------------------------------------------------------------- */

Matrix *matrix_alloc(int rows, int cols);        /* uninitialized */
Matrix *matrix_alloc_zeros(int rows, int cols);  /* zero-initialized */
Matrix *matrix_copy(const Matrix *src);
void    matrix_free(Matrix *m);

/* -------------------------------------------------------------------------
 * Utilities
 * ---------------------------------------------------------------------- */

void    matrix_print(const char *label, const Matrix *m);
void    matrix_set_identity(Matrix *m);          /* must be square */
Matrix *matrix_transpose(const Matrix *m);       /* returns new matrix */

/* Frobenius norm: sqrt(sum of squared elements) */
double  matrix_frobenius_norm(const Matrix *m);

/* Element-wise nonlinearities used in FastICA */
void    matrix_tanh_inplace(Matrix *m);           /* m[i] = tanh(m[i]) */
void    matrix_tanh_deriv_inplace(Matrix *m);     /* m[i] = 1 - tanh^2(m[i]) */

/* -------------------------------------------------------------------------
 * BLAS level-1 wrappers
 *
 * These wrap the Fortran BLAS routines. All BLAS/LAPACK arguments must be
 * passed by pointer — even scalars and integer dimensions.
 * ---------------------------------------------------------------------- */

/* y += alpha * x  (daxpy_) */
void   vec_axpy(int n, double alpha, const double *x, double *y);

/* x *= alpha  (dscal_) */
void   vec_scal(int n, double alpha, double *x);

/* dst = src  (dcopy_) */
void   vec_copy(int n, const double *src, double *dst);

/* return x · y  (ddot_) */
double vec_dot(int n, const double *x, const double *y);

/* return ||x||_2  (dnrm2_) */
double vec_nrm2(int n, const double *x);

/* -------------------------------------------------------------------------
 * BLAS level-2/3 wrappers
 * ---------------------------------------------------------------------- */

/*
 * mat_gemm — general matrix multiply via dgemm_
 *
 *   C = alpha * op(A) * op(B) + beta * C
 *
 * transa/transb: 'N' for no transpose, 'T' for transpose
 * Dimensions of op(A): m×k, op(B): k×n, C: m×n
 *
 * IMPORTANT: lda = A->rows, ldb = B->rows, ldc = C->rows (column-major rule)
 */
void mat_gemm(char transa, char transb,
              double alpha, const Matrix *A, const Matrix *B,
              double beta,  Matrix *C);

/*
 * mat_gemv — matrix-vector multiply via dgemv_
 *
 *   y = alpha * op(A) * x + beta * y
 *
 * trans: 'N' or 'T'
 */
void mat_gemv(char trans,
              double alpha, const Matrix *A, const double *x,
              double beta,  double *y);

/*
 * mat_syev — symmetric eigendecomposition via dsyev_
 *
 * A must be a square symmetric matrix.
 * On return: A is overwritten with eigenvectors as columns (ascending order),
 *            eigenvalues[] is filled with eigenvalues in ascending order.
 * eigenvalues must be pre-allocated with A->rows elements.
 */
void mat_syev(Matrix *A, double *eigenvalues);

#endif /* MATRIX_H */
