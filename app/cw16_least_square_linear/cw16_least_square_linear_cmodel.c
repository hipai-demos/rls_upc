/* FP32 numerical reference with ordered or even/odd accumulation.
 * Six optional trace words per sample: x*x, x*y and the active four sums.
 * Every operation rounds independently.
 */
static float add32(float a, float b) { volatile float r = a + b; return r; }
static float sub32(float a, float b) { volatile float r = a - b; return r; }
static float mul32(float a, float b) { volatile float r = a * b; return r; }
static float div32(float a, float b) { volatile float r = a / b; return r; }

int cw16_least_square_linear_model(const float *x, const float *y, int n,
                                  float *a, float *b, float *steps, int split)
{
    float sx[2] = {0.0f}, sy[2] = {0.0f}, sxx[2] = {0.0f}, sxy[2] = {0.0f};
    for (int i = 0; i < n; ++i) {
        const int lane = split ? (i & 1) : 0;
        const float xx = mul32(x[i], x[i]);
        const float xy = mul32(x[i], y[i]);
        sx[lane] = add32(sx[lane], x[i]);
        sy[lane] = add32(sy[lane], y[i]);
        sxx[lane] = add32(sxx[lane], xx);
        sxy[lane] = add32(sxy[lane], xy);
        if (steps) {
            float *p = steps + 6 * i;
            p[0] = xx; p[1] = xy; p[2] = sx[lane];
            p[3] = sy[lane]; p[4] = sxx[lane]; p[5] = sxy[lane];
        }
    }
    if (split) {
        sx[0] = add32(sx[0], sx[1]);
        sy[0] = add32(sy[0], sy[1]);
        sxx[0] = add32(sxx[0], sxx[1]);
        sxy[0] = add32(sxy[0], sxy[1]);
    }
    const float count = (float)n;
    const float den = sub32(mul32(count, sxx[0]), mul32(sx[0], sx[0]));
    if (n <= 0 || den == 0.0f) {
        *a = *b = 0.0f;
        return 1;
    }
    const float num = sub32(mul32(count, sxy[0]), mul32(sx[0], sy[0]));
    *a = div32(num, den);
    *b = div32(sub32(sy[0], mul32(*a, sx[0])), count);
    return 0;
}

void cw16_least_square_linear_cmodel(const float *x, const float *y, int n,
                                     float *a, float *b, float *steps)
{
    cw16_least_square_linear_model(x, y, n, a, b, steps, 0);
}
