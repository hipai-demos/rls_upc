#include "cw_int.h"

/* C = A*B. A is CSR m-by-k, B and C are dense row-major with width n.
 * Products are low-32. Accumulation saturates to int32.
 */
void SpMM(int32_t m, int32_t n, const int32_t *rowptr, const int32_t *colind,
          const int32_t *vals, const int32_t *B, int32_t *C)
{
    int32_t i, j, p;
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++)
            C[i * n + j] = 0;
        for (p = rowptr[i]; p < rowptr[i + 1]; p++) {
            int32_t col = colind[p];
            int32_t a = vals[p];
            for (j = 0; j < n; j++) {
                int32_t prod = cw_mullo(a, B[col * n + j]);
                C[i * n + j] = cw_sat32((int64_t)C[i * n + j] + prod);
            }
        }
    }
}
