#include "cw_int.h"

/* Per-row RLE. Layout per row: [npairs, v0, c0, ...].
 * Returns bytes written, or -1 if out_cap is too small.
 * Row width must be <= 32, matching N_RLE in the original.
 */
int32_t rle2DEncode(const int32_t *in, int32_t h, int32_t w, int32_t *out, int32_t out_cap)
{
    int32_t r, pos = 0;
    for (r = 0; r < h; r++) {
        int32_t tmp[64];
        int32_t pairs;
        int32_t need;
        int32_t i = 0, p = 0;
        while (i < w) {
            int32_t v = in[r * w + i];
            int32_t c = 1;
            while (i + c < w && in[r * w + i + c] == v && c < 255) c++;
            if (p + 2 > 64) return -1;
            tmp[p++] = v;
            tmp[p++] = c;
            i += c;
        }
        pairs = p / 2;
        need = 1 + pairs * 2;
        if (pos + need > out_cap) return -1;
        out[pos++] = pairs;
        for (i = 0; i < pairs * 2; i++)
            out[pos++] = tmp[i];
    }
    return pos;
}
