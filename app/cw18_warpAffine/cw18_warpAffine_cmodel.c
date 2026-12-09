#include <stdint.h>
#include <string.h>

/* Independent scalar model of the UPU's FP32 rounding points. */
static uint32_t word(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static int coordinate_floor(float x, float *fraction)
{
    const float bias = 8388608.0f;
    const uint32_t bits = word(x);
    if (!(bits < word(bias) || (bits << 1) == 0)) {
        *fraction = 0.0f;
        return 8388608;
    }
    const float rounded_code = x + bias;
    const float rounded = rounded_code - bias;
    int index = (int)(word(rounded_code) - word(bias));
    index -= word(x) < word(rounded);
    *fraction = x - (float)index;
    return index;
}

void cw18_warpAffine_model(const float *src, int sh, int sw,
                           float *dst, int dh, int dw, const float matrix[6])
{
    if (sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0) {
        return;
    }
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            float dx, dy;
            const float sx = matrix[0] * (float)x + matrix[1] * (float)y + matrix[2];
            const float sy = matrix[3] * (float)x + matrix[4] * (float)y + matrix[5];
            const int ix = coordinate_floor(sx, &dx);
            const int iy = coordinate_floor(sy, &dy);
            float value = 0.0f;
            if (ix + 1 < sw && iy + 1 < sh) {
                const int base = iy * sw + ix;
                const float wx = 1.0f - dx;
                const float wy = 1.0f - dy;
                const float p00 = (wx * wy) * src[base];
                const float p01 = (dx * wy) * src[base + 1];
                const float p10 = (wx * dy) * src[base + sw];
                const float p11 = (dx * dy) * src[base + sw + 1];
                value = ((p00 + p01) + p10) + p11;
            }
            dst[y * dw + x] = value;
        }
    }
}
