#include "matrix.h"
#include "pca.h"
#include "ica.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846

/* =========================================================================
 * Synthetic data generation
 *
 * Three independent source signals, 1000 time steps.
 * Mixed by a known 3×3 matrix so we can verify recovery.
 * ======================================================================= */

static void generate_sources(Matrix *S)
{
    /* S is 3×n, column-major. One source per row. */
    int n = S->cols;
    for (int t = 0; t < n; t++) {
        double x = (double)t / n;
        /* s1: sine wave */
        MAT(S, 0, t) = sin(2.0 * PI * 1.0 * x);
        /* s2: square wave (sign of sine) */
        MAT(S, 1, t) = (sin(2.0 * PI * 2.0 * x) >= 0.0) ? 1.0 : -1.0;
        /* s3: sawtooth wave */
        MAT(S, 2, t) = 2.0 * (x - floor(x + 0.5));
    }
}

/* Mix S (3×n) with A_true (3×3) to produce X (3×n): X = A_true * S */
static void mix_signals(const Matrix *S, const Matrix *A_true, Matrix *X)
{
    mat_gemm('N', 'N', 1.0, A_true, S, 0.0, X);
}

/* =========================================================================
 * Verification helpers
 * ======================================================================= */

/* Frobenius norm of (A - I) for a square matrix A */
static double deviation_from_identity(const Matrix *A)
{
    int p = A->rows;
    double sum = 0.0;
    for (int i = 0; i < p; i++)
        for (int j = 0; j < p; j++) {
            double v = MAT(A, i, j) - (i == j ? 1.0 : 0.0);
            sum += v * v;
        }
    return sqrt(sum);
}

/* Pearson correlation between two length-n vectors */
static double pearson(const double *a, const double *b, int n)
{
    double ma = 0.0, mb = 0.0;
    for (int i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;

    double num = 0.0, da2 = 0.0, db2 = 0.0;
    for (int i = 0; i < n; i++) {
        double da = a[i] - ma, db = b[i] - mb;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    double denom = sqrt(da2) * sqrt(db2);
    return (denom > 1e-12) ? num / denom : 0.0;
}

/* =========================================================================
 * Main demo
 * ======================================================================= */

int main(void)
{
    const int n = 1000;
    const int p = 3;

    printf("=== PCA + ICA demo using BLAS/LAPACK ===\n\n");

    /* ------------------------------------------------------------------ */
    /* 1. Generate synthetic data                                           */
    /* ------------------------------------------------------------------ */

    Matrix *S_true = matrix_alloc(p, n);
    generate_sources(S_true);

    /* Known mixing matrix — not orthogonal so ICA has real work to do */
    double A_vals[9] = {
        0.5, 0.2, 0.7,   /* column 0 (column-major!) */
        0.8, 0.6, 0.1,   /* column 1 */
        0.3, 0.9, 0.5    /* column 2 */
    };
    Matrix A_true = { A_vals, 3, 3 };

    Matrix *X = matrix_alloc(p, n);
    mix_signals(S_true, &A_true, X);

    printf("True mixing matrix A_true:\n");
    matrix_print("A_true", &A_true);
    printf("\n");

    /* ------------------------------------------------------------------ */
    /* 2. PCA                                                              */
    /* ------------------------------------------------------------------ */

    printf("--- PCA ---\n");
    PCAResult *pca = pca_fit(X, p);  /* retain all 3 components */

    printf("Eigenvalues (descending): ");
    for (int i = 0; i < p; i++) printf("%.4f  ", pca->eigenvalues[i]);
    printf("\n");

    printf("Explained variance (k=1): %.1f%%\n",
           pca_explained_variance(pca, 1) * 100.0);
    printf("Explained variance (k=2): %.1f%%\n",
           pca_explained_variance(pca, 2) * 100.0);
    printf("Explained variance (k=3): %.1f%%\n",
           pca_explained_variance(pca, 3) * 100.0);

    /* Verify eigenvector orthogonality: V^T * V should be ≈ I */
    Matrix *VtV = matrix_alloc(p, p);
    mat_gemm('T', 'N', 1.0, pca->eigenvectors, pca->eigenvectors, 0.0, VtV);
    printf("‖V^T*V - I‖_F = %.2e  (should be ~0)\n",
           deviation_from_identity(VtV));
    matrix_free(VtV);

    /* Reconstruction error for full-rank projection */
    Matrix *Z    = pca_transform(pca, X);
    Matrix *Xhat = pca_reconstruct(pca, Z);
    /* Xhat - X */
    double err = 0.0;
    for (int i = 0; i < p * n; i++) {
        double d = Xhat->data[i] - X->data[i];
        err += d * d;
    }
    printf("PCA reconstruction error (k=%d): %.2e  (should be ~0)\n\n", p, sqrt(err));
    matrix_free(Z);
    matrix_free(Xhat);

    /* ------------------------------------------------------------------ */
    /* 3. Whitening sanity check                                           */
    /* ------------------------------------------------------------------ */

    printf("--- Whitening sanity check ---\n");
    Matrix *Ww = ica_build_whitening_matrix(pca, p);

    /* Xc = X - mean */
    Matrix *Xc = matrix_copy(X);
    pca_center(pca, Xc);

    /* Z_white = Ww * Xc  [k×n] */
    Matrix *Zw = matrix_alloc(p, n);
    mat_gemm('N', 'N', 1.0, Ww, Xc, 0.0, Zw);

    /* Covariance of whitened data: (1/n) * Zw * Zw^T  should ≈ I */
    Matrix *Cw = matrix_alloc(p, p);
    mat_gemm('N', 'T', 1.0 / n, Zw, Zw, 0.0, Cw);
    printf("‖(1/n)*Z_white*Z_white^T - I‖_F = %.2e  (should be ~0)\n\n",
           deviation_from_identity(Cw));

    matrix_free(Ww);
    matrix_free(Xc);
    matrix_free(Zw);
    matrix_free(Cw);

    /* ------------------------------------------------------------------ */
    /* 4. ICA                                                              */
    /* ------------------------------------------------------------------ */

    printf("--- ICA (symmetric FastICA) ---\n");
    ICAResult *ica = ica_fit(X, pca, p,
                             /*tol=*/1e-4,
                             /*max_iter=*/200,
                             /*seed=*/42);

    printf("Converged: %s  (iterations: %d)\n",
           ica->converged ? "YES" : "NO", ica->iterations);

    /* ------------------------------------------------------------------ */
    /* 5. Verify source recovery via Pearson correlation                   */
    /* ------------------------------------------------------------------ */

    printf("\nCorrelation matrix |corr(recovered_i, true_j)|:\n");
    printf("          s1_true  s2_true  s3_true\n");
    for (int i = 0; i < p; i++) {
        printf("rec_%d:  ", i + 1);
        for (int j = 0; j < p; j++) {
            double *ri_buf = malloc((size_t)n * sizeof(double));
            double *tj_buf = malloc((size_t)n * sizeof(double));
            for (int t = 0; t < n; t++) {
                ri_buf[t] = MAT(ica->sources, i, t);
                tj_buf[t] = MAT(S_true,       j, t);
            }
            printf("  %6.3f ", fabs(pearson(ri_buf, tj_buf, n)));
            free(ri_buf);
            free(tj_buf);
        }
        printf("\n");
    }
    printf("(Each row should have one entry ≈ 1.0, others ≈ 0.0)\n\n");

    /* ------------------------------------------------------------------ */
    /* 6. Export data files for plotting                                   */
    /* ------------------------------------------------------------------ */

    FILE *f_src = fopen("true_sources.dat",   "w");
    FILE *f_rec = fopen("recovered_sources.dat", "w");
    FILE *f_mix = fopen("mixed_signals.dat",  "w");

    if (f_src && f_rec && f_mix) {
        fprintf(f_src, "# t  s1  s2  s3\n");
        fprintf(f_rec, "# t  r1  r2  r3\n");
        fprintf(f_mix, "# t  x1  x2  x3\n");

        for (int t = 0; t < n; t++) {
            fprintf(f_src, "%d  %.6f  %.6f  %.6f\n",
                    t, MAT(S_true, 0, t), MAT(S_true, 1, t), MAT(S_true, 2, t));
            fprintf(f_rec, "%d  %.6f  %.6f  %.6f\n",
                    t, MAT(ica->sources, 0, t),
                       MAT(ica->sources, 1, t),
                       MAT(ica->sources, 2, t));
            fprintf(f_mix, "%d  %.6f  %.6f  %.6f\n",
                    t, MAT(X, 0, t), MAT(X, 1, t), MAT(X, 2, t));
        }
        fclose(f_src);
        fclose(f_rec);
        fclose(f_mix);
        printf("Exported: true_sources.dat, recovered_sources.dat, mixed_signals.dat\n");
    } else {
        fprintf(stderr, "Could not open output files\n");
    }

    /* ------------------------------------------------------------------ */
    /* 7. Cleanup                                                          */
    /* ------------------------------------------------------------------ */

    matrix_free(S_true);
    matrix_free(X);
    pca_result_free(pca);
    ica_result_free(ica);

    return 0;
}
