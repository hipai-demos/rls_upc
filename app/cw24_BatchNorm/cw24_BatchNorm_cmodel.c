
/* Explicit ordered binary32 model for cw24_BatchNorm.
 * r0p0: expose scalar and vector rounding boundaries. Codex, 2026/11/26
 * Compile with -ffp-contract=off -fno-fast-math.
 */
#include <math.h>

void BatchNormParameters(float var, float eps, float stage[3])
{
    stage[0] = var + eps;
    stage[1] = sqrtf(stage[0]);
    stage[2] = 1.0f / stage[1];
}

void BatchNormVectorStages(float x, float mean, float gamma, float inv, float beta,
                           float stage[4])
{
    stage[0] = x - mean;
    stage[1] = gamma * stage[0];
    stage[2] = stage[1] * inv;
    stage[3] = stage[2] + beta;
}

void BatchNormModel(const float *x, float *y, int n,
                    float mean, float var, float gamma, float beta, float eps)
{
    if (n <= 0) return;

    float scalar_stage[3];
    BatchNormParameters(var, eps, scalar_stage);
    for (int i = 0; i < n; ++i) {
        float stage[4];
        BatchNormVectorStages(x[i], mean, gamma, scalar_stage[2], beta, stage);
        y[i] = stage[3];
    }
}
