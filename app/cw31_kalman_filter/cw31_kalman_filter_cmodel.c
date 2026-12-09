#include <stdint.h>
#include <string.h>

/* Report gain and guard decisions for the independent device schedule check. */
void cw31_kalman_filter_model(const float *z, int n, float q, float r,
                              float *x_est, float *p_est, float *gain, uint32_t *guard)
{
    if (n <= 0) {
        return;
    }
    float x = z[0];
    float p = 1.0f;
    for (int i = 0; i < n; ++i) {
        const float predicted_p = p + q;
        const float denominator = predicted_p + r;
        uint32_t den_bits;
        memcpy(&den_bits, &denominator, sizeof(den_bits));
        const uint32_t zero = (den_bits << 1) == 0;
        const float k = zero ? 1.0f : predicted_p / denominator;
        const float innovation = z[i] - x;
        const float correction = k * innovation;
        const float complement = 1.0f - k;
        x = x + correction;
        p = complement * predicted_p;
        x_est[i] = x;
        p_est[i] = p;
        gain[i] = k;
        guard[i] = zero;
    }
}
