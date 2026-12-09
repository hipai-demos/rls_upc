
/* Ordered binary32 model for cw14_linear_interpolation.
 * r0p0: separate interval selection, divide and weighted sum rounding. Codex, 2026/11/26
 */
float linear_interpolation_model(const float *xp, const float *yp, int n, float x)
{
    if (n <= 0) return 0.0f;
    if (x <= xp[0]) return yp[0];
    if (x >= xp[n-1]) return yp[n-1];

    for (int i=0; i<n-1; ++i) {
        if (!(x >= xp[i] && x <= xp[i+1])) continue;
        const float den = xp[i+1]-xp[i];
        if (den == 0.0f) return yp[i];
        const float num = x-xp[i];
        const float t = num/den;
        const float complement = 1.0f-t;
        const float low = yp[i]*complement;
        const float high = yp[i+1]*t;
        return low+high;
    }
    return yp[n-1];
}
