/* FP32 device-order numerical reference. Six optional trace words per sample:
 * x*x, x*y, sx, sy, sxx, sxy. Each primitive rounds independently.
 * r0p0: ordered four-sum regression oracle. Codex, 2026/11/26
 */
static float add32(float a, float b) { volatile float r = a + b; return r; }
static float sub32(float a, float b) { volatile float r = a - b; return r; }
static float mul32(float a, float b) { volatile float r = a * b; return r; }
static float div32(float a, float b) { volatile float r = a / b; return r; }

void cw16_least_square_linear_cmodel(const float *x, const float *y, int n,
                                     float *a, float *b, float *steps)
{
    float sx = 0.0f, sy = 0.0f, sxx = 0.0f, sxy = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float xx = mul32(x[i], x[i]);
        const float xy = mul32(x[i], y[i]);
        sx = add32(sx, x[i]);
        sy = add32(sy, y[i]);
        sxx = add32(sxx, xx);
        sxy = add32(sxy, xy);
        if (steps) {
            float *p = steps + 6*i;
            p[0] = xx; p[1] = xy; p[2] = sx;
            p[3] = sy; p[4] = sxx; p[5] = sxy;
        }
    }
    const float count = (float)n;
    const float den = sub32(mul32(count, sxx), mul32(sx, sx));
    if (n <= 0 || den == 0.0f) {
        *a = *b = 0.0f;
        return;
    }
    const float num = sub32(mul32(count, sxy), mul32(sx, sy));
    *a = div32(num, den);
    *b = div32(sub32(sy, mul32(*a, sx)), count);
}
