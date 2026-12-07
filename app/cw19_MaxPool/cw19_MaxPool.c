#include "cw_int.h"

void MaxPool(const int32_t *x, int32_t n, int32_t ksize, int32_t stride,
             int32_t *y, int32_t *out_n)
{
    int32_t i, j, m = 0;
    if (ksize <= 0 || stride <= 0) {
        *out_n = 0;
        return;
    }
    for (i = 0; i + ksize <= n; i += stride) {
        int32_t mx = x[i];
        for (j = 1; j < ksize; j++)
            if (x[i + j] > mx) mx = x[i + j];
        y[m++] = mx;
    }
    *out_n = m;
}
