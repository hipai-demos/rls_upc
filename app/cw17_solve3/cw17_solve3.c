#include "cw_int.h"

/* 3x3 Gaussian elimination, truncating integer division.
 * Pivot threshold 1e-8 becomes 0. Returns -1 when a pivot is 0.
 */
int32_t solve3(int32_t A[3][3], int32_t b[3], int32_t x[3])
{
    int32_t M[3][4];
    int32_t i, j, k;

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) M[i][j] = A[i][j];
        M[i][3] = b[i];
    }
    for (k = 0; k < 3; k++) {
        int32_t piv = k;
        int32_t diag;
        for (i = k + 1; i < 3; i++) {
            int32_t ai = M[i][k] < 0 ? -M[i][k] : M[i][k];
            int32_t ap = M[piv][k] < 0 ? -M[piv][k] : M[piv][k];
            if (ai > ap) piv = i;
        }
        if (M[piv][k] == 0) return -1;
        if (piv != k) {
            for (j = k; j < 4; j++) {
                int32_t t = M[k][j];
                M[k][j] = M[piv][j];
                M[piv][j] = t;
            }
        }
        diag = M[k][k];
        for (j = k; j < 4; j++)
            M[k][j] = cw_sat32((int64_t)M[k][j] / diag);
        for (i = 0; i < 3; i++) {
            int32_t f;
            if (i == k) continue;
            f = M[i][k];
            for (j = k; j < 4; j++)
                M[i][j] = cw_sat32((int64_t)M[i][j] - (int64_t)f * M[k][j]);
        }
    }
    for (i = 0; i < 3; i++) x[i] = M[i][3];
    return 0;
}
