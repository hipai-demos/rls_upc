
/* Explicit rounding checkpoints for cw15_lagrange_interpolation.
 * r0p0: preserve divisor, product and accumulation order. Codex, 2026/11/26
 * r1p0: form separate ordered products, then perform one FP32 division per term. Codex, 2026/12/10
 */
float lagrange_interpolation_model(const float *xp, const float *yp, int n, float x)
{
    float sum = 0.0f;

    if (n <= 0) return sum;
    for (int i = 0; i < n; ++i) {
        float num = yp[i];
        float den = 1.0f;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const float dx = x - xp[j];
            const float dxi = xp[i] - xp[j];
            if (dxi == 0.0f) return 0.0f;
            num = num * dx;
            den = den * dxi;
        }
        const float term = num / den;
        sum = sum + term;
    }
    return sum;
}
