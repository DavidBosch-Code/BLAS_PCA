#include "pca.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Helpers
 * ======================================================================= */

/* Reverse both eigenvalue array and eigenvector columns in-place so that
 * the result is in descending order (largest eigenvalue first). */
static void reverse_eigen(double *eigenvalues, Matrix *eigenvectors, int p)
{
    /* Reverse eigenvalue array */
    for (int i = 0; i < p / 2; i++) {
        double tmp       = eigenvalues[i];
        eigenvalues[i]   = eigenvalues[p - 1 - i];
        eigenvalues[p-1-i] = tmp;
    }
    /* Reverse eigenvector columns: swap col i with col (p-1-i) */
    double *buf = malloc((size_t)p * sizeof(double));
    if (!buf) { perror("reverse_eigen: malloc"); exit(1); }
    for (int i = 0; i < p / 2; i++) {
        double *col_i   = eigenvectors->data + (size_t)i       * p;
        double *col_j   = eigenvectors->data + (size_t)(p-1-i) * p;
        memcpy(buf,   col_i, p * sizeof(double));
        memcpy(col_i, col_j, p * sizeof(double));
        memcpy(col_j, buf,   p * sizeof(double));
    }
    free(buf);
}

/* =========================================================================
 * PCA implementation
 * ======================================================================= */

PCAResult *pca_fit(const Matrix *X, int n_components)
{
    assert(X->rows >= 1 && "pca_fit: X must have at least 1 feature");
    assert(X->cols >= 2 && "pca_fit: X must have at least 2 samples");

    int p = X->rows;  /* number of features */
    int n = X->cols;  /* number of samples  */

    if (n_components <= 0 || n_components > p)
        n_components = p;

    /* --- 1. Compute column means --- */
    double *mean = calloc((size_t)p, sizeof(double));
    if (!mean) { perror("pca_fit: calloc mean"); exit(1); }
    for (int j = 0; j < n; j++)
        for (int i = 0; i < p; i++)
            mean[i] += MAT(X, i, j);
    for (int i = 0; i < p; i++)
        mean[i] /= n;

    /* --- 2. Center X_c = X - mean (working copy) --- */
    Matrix *Xc = matrix_copy(X);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < p; i++)
            MAT(Xc, i, j) -= mean[i];

    /* --- 3. Covariance matrix C = Xc * Xc^T / (n-1)  [p×p] --- */
    Matrix *C = matrix_alloc_zeros(p, p);
    double alpha = 1.0 / (n - 1), beta = 0.0;
    mat_gemm('N', 'T', alpha, Xc, Xc, beta, C);

    matrix_free(Xc);

    /* --- 4. Eigendecomposition of C --- */
    double *eigenvalues = malloc((size_t)p * sizeof(double));
    if (!eigenvalues) { perror("pca_fit: malloc eigenvalues"); exit(1); }

    /* mat_syev overwrites C->data with eigenvectors (ascending order) */
    mat_syev(C, eigenvalues);

    /* --- 5. Reverse to descending order --- */
    reverse_eigen(eigenvalues, C, p);

    /* --- 6. Pack result --- */
    PCAResult *r = malloc(sizeof(PCAResult));
    if (!r) { perror("pca_fit: malloc result"); exit(1); }
    r->eigenvectors = C;   /* C now holds eigenvectors as columns */
    r->eigenvalues  = eigenvalues;
    r->mean         = mean;
    r->n_components = n_components;
    r->p            = p;

    return r;
}

void pca_center(const PCAResult *pca, Matrix *X)
{
    assert(X->rows == pca->p && "pca_center: X row count must match number of features");
    for (int j = 0; j < X->cols; j++)
        for (int i = 0; i < pca->p; i++)
            MAT(X, i, j) -= pca->mean[i];
}

Matrix *pca_transform(const PCAResult *pca, const Matrix *X)
{
    assert(X->rows == pca->p && "pca_transform: X row count must match number of features");

    int k = pca->n_components;
    int n = X->cols;
    int p = pca->p;

    /* Center a working copy */
    Matrix *Xc = matrix_copy(X);
    pca_center(pca, Xc);

    /*
     * Build V_k: a p×k matrix whose columns are the top k eigenvectors.
     * The eigenvectors are stored as columns in pca->eigenvectors (p×p).
     * We only need the first k columns.
     */
    Matrix Vk;  /* shallow view — do not free .data */
    Vk.data = pca->eigenvectors->data;
    Vk.rows = p;
    Vk.cols = k;

    /* Z = V_k^T * Xc   [k×n] */
    Matrix *Z = matrix_alloc(k, n);
    double alpha = 1.0, beta = 0.0;
    mat_gemm('T', 'N', alpha, &Vk, Xc, beta, Z);

    matrix_free(Xc);
    return Z;
}

Matrix *pca_reconstruct(const PCAResult *pca, const Matrix *Z)
{
    assert(Z->rows == pca->n_components && "pca_reconstruct: Z row count must match n_components");

    int k = pca->n_components;
    int n = Z->cols;
    int p = pca->p;

    /* Shallow view of first k eigenvectors */
    Matrix Vk;
    Vk.data = pca->eigenvectors->data;
    Vk.rows = p;
    Vk.cols = k;

    /* X_hat = V_k * Z   [p×n] */
    Matrix *Xhat = matrix_alloc(p, n);
    double alpha = 1.0, beta = 0.0;
    mat_gemm('N', 'N', alpha, &Vk, Z, beta, Xhat);

    /* Add mean back */
    for (int j = 0; j < n; j++)
        for (int i = 0; i < p; i++)
            MAT(Xhat, i, j) += pca->mean[i];

    return Xhat;
}

double pca_explained_variance(const PCAResult *pca, int k)
{
    double total = 0.0, partial = 0.0;
    for (int i = 0; i < pca->p; i++)
        total += pca->eigenvalues[i];
    for (int i = 0; i < k; i++)
        partial += pca->eigenvalues[i];
    return (total > 0.0) ? partial / total : 0.0;
}

void pca_result_free(PCAResult *r)
{
    if (r) {
        matrix_free(r->eigenvectors);
        free(r->eigenvalues);
        free(r->mean);
        free(r);
    }
}
