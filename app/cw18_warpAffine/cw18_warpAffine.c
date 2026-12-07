#include "cw_int.h"

/* Affine map xs = M0*x + M1*y + M2, ys = M3*x + M4*y + M5.
 * Bilinear weights need a fractional pixel. Integer form is nearest-neighbor:
 * sample (xs, ys) when it lies inside the source, otherwise write 0.
 * Products saturate to int32 before the sample.
 */
void warpAffine(const int32_t *src, int32_t src_h, int32_t src_w,
                int32_t *dst, int32_t dst_h, int32_t dst_w, const int32_t M[6])
{
    int32_t y, x;
    for (y = 0; y < dst_h; y++) {
        for (x = 0; x < dst_w; x++) {
            int32_t xs = cw_sat32((int64_t)M[0] * x + (int64_t)M[1] * y + M[2]);
            int32_t ys = cw_sat32((int64_t)M[3] * x + (int64_t)M[4] * y + M[5]);
            int32_t v = 0;
            if (xs >= 0 && ys >= 0 && xs < src_w && ys < src_h)
                v = src[ys * src_w + xs];
            dst[y * dst_w + x] = v;
        }
    }
}
