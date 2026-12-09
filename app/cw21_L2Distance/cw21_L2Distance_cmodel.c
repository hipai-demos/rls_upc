/* Ordered binary32 reduction and Newton correction for cw21_L2Distance.
 * r0p0: expose each rounded stage and the seed boundary of the approximate SFU. Codex, 2026/11/26
 */
#include <math.h>

static float sub32(float a, float b) { volatile float r = a - b; return r; }
static float mul32(float a, float b) { volatile float r = a * b; return r; }
static float add32(float a, float b) { volatile float r = a + b; return r; }
static float div32(float a, float b) { volatile float r = a / b; return r; }

float cw21_L2Distance_cmodel(const float *a, const float *b, int n,
                             float *steps, float *sum_out)
{
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = sub32(a[i], b[i]);
        const float square = mul32(d, d);
        sum = add32(sum, square);
        if (steps) {
            steps[3*i] = d;
            steps[3*i+1] = square;
            steps[3*i+2] = sum;
        }
    }
    *sum_out = sum;
    return sqrtf(sum);
}

/* seed is the separately observed SFU result. The sum comes from the
 * independent ordered reduction above. stages contains den, ratio, add, result.
 */
void cw21_L2Distance_refine(float sum, float seed, float stages[4])
{
    stages[0] = sum == 0.0f ? 1.0f : seed;
    stages[1] = div32(sum, stages[0]);
    stages[2] = add32(seed, stages[1]);
    stages[3] = mul32(stages[2], 0.5f);
}
