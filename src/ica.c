#include "ica.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal helpers
 * ======================================================================= */

/*
 * ica_symmetric_orthogonalize — W = (W * W^T)^{-1/2} * W  in-place
 *
 * Steps:
 *   1. S = W * W^T                         [p×p, symmetric]
 *   2. Eigendecompose S = U * diag(d) * U^T via dsyev_
 *   3. S^{-1/2} = U * diag(1/sqrt(d)) * U^T
 *   4. W = S^{-1/2} * W
 */
void ica_symmetric_orthogonalize(Matrix *W)
{
    assert(W->rows == W->cols && "ica_symmetric_orthogonalize: W must be square");

    int p = W->rows;

    /* Step 1: S = W * W^T  [p×p] */
    Matrix *S = matrix_alloc(p, p);
    mat_gemm('N', 'T', 1.0, W, W, 0.0, S);

    /* Step 2: eigendecompose S via mat_syev (overwrites S with eigenvectors) */
    double *d = malloc((size_t)p * sizeof(double));
    if (!d) { perror("ica_symorth: malloc d"); exit(1); }
    mat_syev(S, d);
    /* S->data now holds eigenvectors U as columns; d holds eigenvalues ascending */

    /*
     * Step 3: compute S^{-1/2} = U * diag(1/sqrt(d)) * U^T
     *
     * Intermediate T = U * diag(1/sqrt(d))  [p×p]
     * Then S^{-1/2} = T * U^T
     */
    Matrix *T = matrix_copy(S);  /* copy of U */
    for (int j = 0; j < p; j++) {
        double scale = 1.0 / sqrt(d[j]);
        /* Scale column j of T by scale */
        for (int i = 0; i < p; i++)
            MAT(T, i, j) *= scale;
    }
    free(d);

    /* Sinv = T * U^T  =  S^{-1/2} */
    Matrix *Sinv = matrix_alloc(p, p);
    mat_gemm('N', 'T', 1.0, T, S, 0.0, Sinv);
    matrix_free(T);
    matrix_free(S);

    /* Step 4: W_new = Sinv * W  — store into W */
    Matrix *Wnew = matrix_alloc(p, W->cols);
    mat_gemm('N', 'N', 1.0, Sinv, W, 0.0, Wnew);
    matrix_free(Sinv);

    /* Copy Wnew into W in-place */
    memcpy(W->data, Wnew->data, (size_t)p * W->cols * sizeof(double));
    matrix_free(Wnew);
}

void ica_random_init(Matrix *W, unsigned int seed)
{
    srand(seed ? seed : 42);
    int n = W->rows * W->cols;
    for (int i = 0; i < n; i++)
        W->data[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    ica_symmetric_orthogonalize(W);
}

/*
 * ica_build_whitening_matrix — W_white = D^{-1/2} * V^T
 *
 * V is p×k (first k eigenvectors stored as columns in pca->eigenvectors).
 * D is diagonal with top k eigenvalues.
 *
 * Returns a k×p matrix.
 */
Matrix *ica_build_whitening_matrix(const PCAResult *pca, int n_components)
{
    assert(n_components > 0 && "ica_build_whitening_matrix: n_components must be > 0");
    assert(n_components <= pca->n_components && "ica_build_whitening_matrix: n_components exceeds fitted PCA components");

    int p = pca->p;
    int k = n_components;

    /* V_k: shallow view of first k columns of eigenvectors (p×k) */
    Matrix Vk;
    Vk.data = pca->eigenvectors->data;
    Vk.rows = p;
    Vk.cols = k;

    /* W_white = D^{-1/2} * V_k^T  — start with V_k^T (k×p) */
    Matrix *Ww = matrix_alloc(k, p);
    /* Ww = V_k^T */
    for (int i = 0; i < k; i++)
        for (int j = 0; j < p; j++)
            MAT(Ww, i, j) = MAT(&Vk, j, i);

    /* Scale each row i by 1/sqrt(eigenvalue[i]) */
    for (int i = 0; i < k; i++) {
        double scale = 1.0 / sqrt(pca->eigenvalues[i]);
        for (int j = 0; j < p; j++)
            MAT(Ww, i, j) *= scale;
    }

    return Ww;
}

/* =========================================================================
 * FastICA
 * ======================================================================= */

ICAResult *ica_fit(const Matrix *X, const PCAResult *pca,
                   int n_components, double tol, int max_iter,
                   unsigned int seed)
{
    assert(X->rows == pca->p && "ica_fit: X row count must match pca feature count");
    assert(n_components > 0 && "ica_fit: n_components must be > 0");
    assert(n_components <= pca->n_components && "ica_fit: n_components exceeds fitted PCA components");

    int p = X->rows;
    int n = X->cols;
    int k = n_components;

    /* --- 1. Center X --- */
    Matrix *Xc = matrix_copy(X);
    pca_center(pca, Xc);

    /* --- 2. Whiten: Z = W_white * Xc  [k×n] --- */
    Matrix *Ww = ica_build_whitening_matrix(pca, k);
    Matrix *Z  = matrix_alloc(k, n);
    mat_gemm('N', 'N', 1.0, Ww, Xc, 0.0, Z);
    matrix_free(Xc);

    /* --- 3. Initialize W (k×k) randomly and orthogonalize --- */
    Matrix *W = matrix_alloc(k, k);
    ica_random_init(W, seed);

    /* Storage for previous W to check convergence */
    Matrix *W_prev = matrix_alloc(k, k);

    /* Temporary matrices reused each iteration */
    Matrix *U    = matrix_alloc(k, n);  /* U = W * Z */
    Matrix *G    = matrix_alloc(k, n);  /* tanh(U) */
    Matrix *Gp   = matrix_alloc(k, n);  /* 1 - tanh^2(U) */
    Matrix *Wnew = matrix_alloc(k, k);

    int    converged  = 0;
    int    iterations = 0;

    for (int iter = 0; iter < max_iter; iter++) {
        /* Save current W */
        memcpy(W_prev->data, W->data, (size_t)k * k * sizeof(double));

        /* a. U = W * Z  [k×n] */
        mat_gemm('N', 'N', 1.0, W, Z, 0.0, U);

        /* b. G = tanh(U), Gp = 1 - tanh^2(U) */
        memcpy(G->data,  U->data, (size_t)k * n * sizeof(double));
        memcpy(Gp->data, U->data, (size_t)k * n * sizeof(double));
        matrix_tanh_inplace(G);
        matrix_tanh_deriv_inplace(Gp);

        /*
         * c. W_new = (1/n) * G * Z^T - diag(rowmean(Gp)) * W
         *
         * First term: (1/n) * G * Z^T  via dgemm_
         */
        mat_gemm('N', 'T', 1.0 / n, G, Z, 0.0, Wnew);

        /*
         * Second term: subtract diag(rowmean(Gp)) * W row by row.
         * rowmean(Gp)[i] = (1/n) * sum_j Gp[i,j]
         * For row i of W_new: W_new[i,:] -= rowmean * W[i,:]
         */
        for (int i = 0; i < k; i++) {
            double rm = 0.0;
            for (int j = 0; j < n; j++)
                rm += MAT(Gp, i, j);
            rm /= n;

            /* W_new row i (stride = k, column-major): W_new[i, 0..k-1] */
            for (int j = 0; j < k; j++)
                MAT(Wnew, i, j) -= rm * MAT(W, i, j);
        }

        /* d. Symmetric orthogonalize Wnew */
        ica_symmetric_orthogonalize(Wnew);

        /* e. Check convergence: max_i |1 - |w_i_new . w_i_prev|| */
        double max_delta = 0.0;
        for (int i = 0; i < k; i++) {
            /*
             * Row i of W in column-major has stride k.
             * w_new[i] = Wnew->data + i  (stride k)
             * w_prev[i] = W_prev->data + i (stride k)
             */
            double dot = 0.0;
            for (int j = 0; j < k; j++)
                dot += MAT(Wnew, i, j) * MAT(W_prev, i, j);
            double delta = fabs(1.0 - fabs(dot));
            if (delta > max_delta) max_delta = delta;
        }

        /* Update W */
        memcpy(W->data, Wnew->data, (size_t)k * k * sizeof(double));
        iterations = iter + 1;

        if (max_delta < tol) {
            converged = 1;
            break;
        }
    }

    if (!converged)
        fprintf(stderr,
                "ica_fit: did not converge in %d iterations "
                "(final delta may still be small)\n", max_iter);

    /* --- 4. Full unmixing: A = W * W_white  [k×p] --- */
    Matrix *A = matrix_alloc(k, p);
    mat_gemm('N', 'N', 1.0, W, Ww, 0.0, A);

    /* --- 5. Recover sources: S = A * Xc_fresh  [k×n] --- */
    /* Recompute centered X */
    Matrix *Xc2 = matrix_copy(X);
    pca_center(pca, Xc2);
    Matrix *sources = matrix_alloc(k, n);
    mat_gemm('N', 'N', 1.0, A, Xc2, 0.0, sources);
    matrix_free(Xc2);

    /* --- Cleanup temporaries --- */
    matrix_free(U);
    matrix_free(G);
    matrix_free(Gp);
    matrix_free(Wnew);
    matrix_free(W_prev);
    matrix_free(Z);

    /* --- Pack result --- */
    ICAResult *r = malloc(sizeof(ICAResult));
    if (!r) { perror("ica_fit: malloc result"); exit(1); }
    r->W            = A;
    r->W_white      = Ww;
    r->sources      = sources;
    r->n_components = k;
    r->max_iter     = max_iter;
    r->tol          = tol;
    r->converged    = converged;
    r->iterations   = iterations;

    matrix_free(W);
    return r;
}

Matrix *ica_transform(const ICAResult *ica, const Matrix *X)
{
    /* We need the PCA mean to center X — but ICAResult doesn't store it.
     * The caller should pass already-centered data, or use ica->W directly. */
    int k = ica->n_components;
    int n = X->cols;
    Matrix *out = matrix_alloc(k, n);
    mat_gemm('N', 'N', 1.0, ica->W, X, 0.0, out);
    return out;
}

void ica_result_free(ICAResult *r)
{
    if (r) {
        matrix_free(r->W);
        matrix_free(r->W_white);
        matrix_free(r->sources);
        free(r);
    }
}
