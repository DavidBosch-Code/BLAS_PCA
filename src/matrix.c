#include "matrix.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * BLAS/LAPACK Fortran prototypes
 *
 * Every argument is passed by pointer in Fortran calling convention.
 * Integer dimensions must be int* (or INTEGER*4 on the Fortran side).
 * ======================================================================= */

extern void dgemm_(char *transa, char *transb,
                   int *m, int *n, int *k,
                   double *alpha, const double *A, int *lda,
                   const double *B, int *ldb,
                   double *beta,  double *C, int *ldc);

extern void dgemv_(char *trans,
                   int *m, int *n,
                   double *alpha, const double *A, int *lda,
                   const double *x, int *incx,
                   double *beta,  double *y, int *incy);

extern void daxpy_(int *n, double *alpha,
                   const double *x, int *incx,
                   double *y, int *incy);

extern void dscal_(int *n, double *alpha, double *x, int *incx);

extern void dcopy_(int *n,
                   const double *x, int *incx,
                   double *y, int *incy);

extern double ddot_(int *n,
                    const double *x, int *incx,
                    const double *y, int *incy);

extern double dnrm2_(int *n, const double *x, int *incx);

extern void dsyev_(char *jobz, char *uplo, int *n,
                   double *A, int *lda, double *w,
                   double *work, int *lwork, int *info);

/* =========================================================================
 * Lifecycle
 * ======================================================================= */

Matrix *matrix_alloc(int rows, int cols)
{
    Matrix *m = malloc(sizeof(Matrix));
    if (!m) { perror("matrix_alloc: malloc"); exit(1); }
    m->rows = rows;
    m->cols = cols;
    m->data = malloc((size_t)rows * cols * sizeof(double));
    if (!m->data) { perror("matrix_alloc: data malloc"); exit(1); }
    return m;
}

Matrix *matrix_alloc_zeros(int rows, int cols)
{
    Matrix *m = matrix_alloc(rows, cols);
    memset(m->data, 0, (size_t)rows * cols * sizeof(double));
    return m;
}

Matrix *matrix_copy(const Matrix *src)
{
    Matrix *dst = matrix_alloc(src->rows, src->cols);
    memcpy(dst->data, src->data,
           (size_t)src->rows * src->cols * sizeof(double));
    return dst;
}

void matrix_free(Matrix *m)
{
    if (m) {
        free(m->data);
        free(m);
    }
}

/* =========================================================================
 * Utilities
 * ======================================================================= */

void matrix_print(const char *label, const Matrix *m)
{
    printf("%s  [%d x %d]\n", label, m->rows, m->cols);
    for (int i = 0; i < m->rows; i++) {
        printf("  ");
        for (int j = 0; j < m->cols; j++) {
            printf("%10.5f", MAT(m, i, j));
        }
        printf("\n");
    }
}

void matrix_set_identity(Matrix *m)
{
    memset(m->data, 0, (size_t)m->rows * m->cols * sizeof(double));
    int diag = (m->rows < m->cols) ? m->rows : m->cols;
    for (int i = 0; i < diag; i++)
        MAT(m, i, i) = 1.0;
}

Matrix *matrix_transpose(const Matrix *m)
{
    Matrix *t = matrix_alloc(m->cols, m->rows);
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            MAT(t, j, i) = MAT(m, i, j);
    return t;
}

double matrix_frobenius_norm(const Matrix *m)
{
    int n   = m->rows * m->cols;
    int inc = 1;
    return dnrm2_(&n, m->data, &inc);
}

void matrix_tanh_inplace(Matrix *m)
{
    int n = m->rows * m->cols;
    for (int i = 0; i < n; i++)
        m->data[i] = tanh(m->data[i]);
}

void matrix_tanh_deriv_inplace(Matrix *m)
{
    /* g'(u) = 1 - tanh^2(u) */
    int n = m->rows * m->cols;
    for (int i = 0; i < n; i++) {
        double t = tanh(m->data[i]);
        m->data[i] = 1.0 - t * t;
    }
}

/* =========================================================================
 * BLAS level-1 wrappers
 * ======================================================================= */

void vec_axpy(int n, double alpha, const double *x, double *y)
{
    int inc = 1;
    daxpy_(&n, &alpha, x, &inc, y, &inc);
}

void vec_scal(int n, double alpha, double *x)
{
    int inc = 1;
    dscal_(&n, &alpha, x, &inc);
}

void vec_copy(int n, const double *src, double *dst)
{
    int inc = 1;
    dcopy_(&n, src, &inc, dst, &inc);
}

double vec_dot(int n, const double *x, const double *y)
{
    int inc = 1;
    return ddot_(&n, x, &inc, y, &inc);
}

double vec_nrm2(int n, const double *x)
{
    int inc = 1;
    return dnrm2_(&n, x, &inc);
}

/* =========================================================================
 * BLAS level-2/3 wrappers
 * ======================================================================= */

/*
 * mat_gemm: C = alpha * op(A) * op(B) + beta * C
 *
 * Column-major rule: lda = A->rows (the number of rows in physical storage),
 * regardless of whether we are transposing or not.
 */
void mat_gemm(char transa, char transb,
              double alpha, const Matrix *A, const Matrix *B,
              double beta,  Matrix *C)
{
    /* m = rows of op(A) = rows of C */
    int m = (transa == 'N' || transa == 'n') ? A->rows : A->cols;
    /* n = cols of op(B) = cols of C */
    int n = (transb == 'N' || transb == 'n') ? B->cols : B->rows;
    /* k = cols of op(A) = rows of op(B) */
    int k = (transa == 'N' || transa == 'n') ? A->cols : A->rows;

    int lda = A->rows;  /* leading dim = physical row count (column-major) */
    int ldb = B->rows;
    int ldc = C->rows;

    assert(C->rows == m && "mat_gemm: C row count doesn't match op(A) rows");
    assert(C->cols == n && "mat_gemm: C col count doesn't match op(B) cols");

    dgemm_(&transa, &transb, &m, &n, &k,
           &alpha, A->data, &lda,
           B->data, &ldb,
           &beta, C->data, &ldc);
}

/*
 * mat_gemv: y = alpha * op(A) * x + beta * y
 */
void mat_gemv(char trans,
              double alpha, const Matrix *A, const double *x,
              double beta,  double *y)
{
    int m   = A->rows;
    int n   = A->cols;
    int lda = A->rows;
    int inc = 1;
    dgemv_(&trans, &m, &n, &alpha, A->data, &lda, x, &inc, &beta, y, &inc);
}

/*
 * mat_syev: symmetric eigendecomposition via dsyev_
 *
 * A is overwritten with eigenvectors (columns) on return.
 * eigenvalues[] is filled in ascending order.
 * Uses the two-call workspace-query pattern required by LAPACK.
 */
void mat_syev(Matrix *A, double *eigenvalues)
{
    assert(A->rows == A->cols && "mat_syev: matrix must be square");

    int n    = A->rows;
    int lda  = n;
    int info = 0;
    char jobz = 'V', uplo = 'U';

    /* Step 1: workspace size query (lwork = -1) */
    int lwork = -1;
    double wq;
    dsyev_(&jobz, &uplo, &n, A->data, &lda, eigenvalues, &wq, &lwork, &info);
    if (info != 0) {
        fprintf(stderr, "mat_syev: workspace query failed (info=%d)\n", info);
        exit(1);
    }

    /* Step 2: compute */
    lwork = (int)wq;
    double *work = malloc((size_t)lwork * sizeof(double));
    if (!work) { perror("mat_syev: malloc work"); exit(1); }

    dsyev_(&jobz, &uplo, &n, A->data, &lda, eigenvalues, work, &lwork, &info);
    free(work);
    if (info != 0) {
        fprintf(stderr, "mat_syev: dsyev_ failed (info=%d)\n", info);
        exit(1);
    }
}
