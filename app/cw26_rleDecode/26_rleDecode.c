#include "cw_int.h"

/* Run-length decode. in is [value, count, ...]. Stops at out_cap. */
int32_t rleDecode(const int32_t *in, int32_t pairs, int32_t *out, int32_t out_cap)
{
    int32_t p, o = 0, i;
    for (p = 0; p < pairs; p++) {
        int32_t v = in[2 * p];
        int32_t c = in[2 * p + 1];
        for (i = 0; i < c && o < out_cap; i++)
            out[o++] = v;
    }
    return o;
}
