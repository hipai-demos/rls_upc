/*
 * File: coremark_M4.c
 *
 * Description:
 *     CoreMark matrix-by-matrix multiplication semantic source for the UPU
 *     implementation. A and B retain their original row-major layouts.
 *
 * Revision:
 *     r0p0: Add the N x N matrix multiplication semantic source.
 *            ym+gpt5.6 sol medium, 2026/08/13
 *
 * ToDo:
 *     Generalize the verified UPU implementation beyond N=4.
 */

// ============================================================================
// 1. Matrix multiplication semantic contract
// ============================================================================

void matrix_mul_matrix(unsigned int N, int C[], int A[], int B[])
{
    unsigned int i;
    unsigned int j;
    unsigned int k;

    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            int acc = 0;
            for (k = 0; k < N; k++)
                acc += A[i * N + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
    }
}
