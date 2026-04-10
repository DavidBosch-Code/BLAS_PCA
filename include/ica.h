#ifndef ICA_H
#define ICA_H

/*
 * ica.h — Independent Component Analysis via symmetric FastICA
 *
 * Algorithm (symmetric FastICA with tanh nonlinearity):
 *   1. Center and whiten data using PCA result
 *      W_white = D^{-1/2} * V^T   (whitening matrix)
 *      Z = W_white * X_c           (whitened data; covariance ≈ I)
 *   2. Initialize W (p×p) randomly, symmetrically orthogonalize
 *   3. Iterate until convergence:
 *      a. U      = W * Z
 *      b. G      = tanh(U)           (element-wise nonlinearity)
 *      c. Gp     = 1 - tanh^2(U)     (derivative of g)
 *      d. W_new  = (1/n)*G*Z^T - diag(rowmean(Gp))*W
 *      e. W      = (W_new*W_new^T)^{-1/2} * W_new  (symmetric orthogonalize)
 *      f. converged if max_i |1 - |w_i · w_i_prev|| < tol
 *
 * After convergence the unmixing matrix is: A = W * W_white
 * Recovered sources: S = A * X_c
 *
 * Data layout: X is p×n, column-major (one sample per column).
 */

#include "matrix.h"
#include "pca.h"

typedef struct {
    Matrix *W;            /* p×p final unmixing matrix (W * W_white) */
    Matrix *W_white;      /* p×p whitening matrix */
    Matrix *sources;      /* n_components×n recovered source signals */
    int     n_components;
    int     max_iter;
    double  tol;
    int     converged;    /* 1 if fixed-point loop converged */
    int     iterations;   /* actual iterations run */
} ICAResult;

/*
 * ica_fit — run FastICA on X (p×n, column-major).
 *
 * Uses pca to build the whitening transform internally.
 * pca must have been fitted on the same X with n_components >= n_components arg.
 *
 * seed: random seed for W initialisation (use 0 for default 42)
 */
ICAResult *ica_fit(const Matrix *X, const PCAResult *pca,
                   int n_components, double tol, int max_iter,
                   unsigned int seed);

/*
 * ica_transform — apply learned unmixing matrix to new data X (p×n).
 * Returns sources (n_components×n).
 */
Matrix *ica_transform(const ICAResult *ica, const Matrix *X);

void ica_result_free(ICAResult *r);

/* --- Exposed internals (useful for testing) --- */

/* Build whitening matrix W_white = D^{-1/2} * V^T from PCA result */
Matrix *ica_build_whitening_matrix(const PCAResult *pca, int n_components);

/*
 * Symmetric orthogonalization in-place:
 *   W = (W * W^T)^{-1/2} * W
 * Uses dsyev_ to compute the matrix square-root inverse.
 */
void ica_symmetric_orthogonalize(Matrix *W);

/* Initialize W with random values, then symmetrically orthogonalize */
void ica_random_init(Matrix *W, unsigned int seed);

#endif /* ICA_H */
