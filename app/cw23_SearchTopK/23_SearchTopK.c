#include "cw_int.h"

/* Per-row top-k by repeated scan (the original method-0 call).
 * Ties keep the smaller index. k is clamped to cols.
 */
void SearchTopK(const int32_t *scores, int32_t rows, int32_t cols, int32_t k,
                int32_t *idx_out, int32_t *val_out)
{
    int32_t r, t, i;
    if (k > cols) k = cols;
    if (k <= 0 || rows <= 0 || cols <= 0) return;
    for (r = 0; r < rows; r++) {
        const int32_t *row = scores + r * cols;
        uint8_t *used = (uint8_t *)calloc((size_t)cols, 1);
        for (t = 0; t < k; t++) {
            int32_t best = -1;
            int32_t best_v = 0;
            int32_t have = 0;
            for (i = 0; i < cols; i++) {
                if (!used[i] && (!have || row[i] > best_v)) {
                    best_v = row[i];
                    best = i;
                    have = 1;
                }
            }
            if (best < 0) break;
            used[best] = 1;
            idx_out[r * k + t] = best;
            val_out[r * k + t] = best_v;
        }
        free(used);
    }
}
