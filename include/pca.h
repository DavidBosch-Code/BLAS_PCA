#ifndef PCA_H
#define PCA_H

/*
 * pca.h — Principal Component Analysis using LAPACK dsyev_
 *
 * Algorithm:
 *   1. Center data: X_c = X - mean(X, axis=columns)
 *   2. Covariance:  C = X_c * X_c^T / (n-1)   [p×p symmetric]
 *   3. Eigendecomp: C = V * diag(lambda) * V^T  via dsyev_
 *      (dsyev_ returns eigenvalues ascending; we reverse to descending)
 *   4. Transform:   Z = V_k^T * X_c             [k×n projection]
 *   5. Reconstruct: X_hat = V_k * Z + mean
 *
 * Data layout: X is p×n, column-major (one sample per column).
 */

#include "matrix.h"

typedef struct {
    Matrix *eigenvectors;  /* p×p; columns are eigenvectors, descending order */
    double *eigenvalues;   /* length p, descending */
    double *mean;          /* length p, column means of original data */
    int     n_components;  /* number of PCs retained */
    int     p;             /* number of original features */
} PCAResult;

/*
 * pca_fit — compute PCA on data matrix X (p×n, column-major).
 *
 * n_components: PCs to retain; pass 0 to keep all p components.
 * Returns a heap-allocated PCAResult; free with pca_result_free().
 */
PCAResult *pca_fit(const Matrix *X, int n_components);

/*
 * pca_transform — project X (p×n) onto the top-k eigenvectors.
 * Returns Z (k×n): Z = V_k^T * (X - mean)
 */
Matrix *pca_transform(const PCAResult *pca, const Matrix *X);

/*
 * pca_reconstruct — recover data from k-component projection Z (k×n).
 * Returns X_hat (p×n): X_hat = V_k * Z + mean
 */
Matrix *pca_reconstruct(const PCAResult *pca, const Matrix *Z);

/*
 * pca_explained_variance — fraction of total variance in first k components.
 * Returns value in [0, 1].
 */
double pca_explained_variance(const PCAResult *pca, int k);

/*
 * pca_center — subtract stored mean from X in-place.
 * X must have the same number of rows as pca->p.
 */
void pca_center(const PCAResult *pca, Matrix *X);

void pca_result_free(PCAResult *r);

#endif /* PCA_H */
