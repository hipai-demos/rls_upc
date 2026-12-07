#include "cw_int.h"

/* L2 distance. Return floor(sqrt(sum of squares)). Sum is 32-bit wrap. */
int32_t L2Distance(const int32_t *a, const int32_t *b, int32_t n)
{
    int32_t i;
    uint32_t s = 0;
    for (i = 0; i < n; i++) {
        int32_t d = cw_add32(a[i], (int32_t)(0u - (uint32_t)b[i]));
        s += (uint32_t)cw_mullo(d, d);
    }
    return cw_isqrt_u32(s);
}
