
/* Explicit rounding checkpoints for cw15_lagrange_interpolation.
 * r0p0: preserve divisor, product and accumulation order. Codex, 2026/11/26
 */
float lagrange_interpolation_model(const float *xp, const float *yp, int n, float x)
{
    float sum = 0.0f;

    if (n <= 0) return sum;
    for (int i=0; i<n; ++i) {
        float basis = 1.0f;
        for (int j=0; j<n; ++j) {
            if (i == j) continue;
            const float den = xp[i]-xp[j];
            if (den == 0.0f) return 0.0f;
            const float num = x-xp[j];
            const float factor = num/den;
            basis = basis*factor;
        }
        const float term = yp[i]*basis;
        sum = sum+term;
    }
    return sum;
}
