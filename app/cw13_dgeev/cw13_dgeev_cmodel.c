/*
 * FP32 bit model for the scaled half-angle Jacobi rotation on UPU.
 * Compile with -ffp-contract=off -fno-fast-math and round to nearest, ties to even.
 * The independent standard reference remains cw13_dgeev.c.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

enum { DGEV_MAX_N = 22, DGEV_MAX_ROUNDS = 50 };

enum dgeev_write_phase {
    COPY_A, INIT_V, COLUMN_TEMP, COLUMN_BACK, ROW_TEMP, ROW_BACK,
    PIVOT_ZERO, VECTOR_TEMP, VECTOR_BACK, EIGENVALUES
};
typedef void dgeev_write(void *context, int phase, int iter, int bank,
                         int offset, uint32_t word);

static void report(dgeev_write *write, void *context, int phase, int iter,
                   int bank, int offset, float value)
{
    if (write) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof bits);
        write(context, phase, iter, bank, offset, bits);
    }
}

/* Both half-angle radicands are normal and in [0.5, 2] for finite x and y. */
static float binary_sqrt(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    unsigned exponent = bits >> 23;
    if (exponent >= 255) {
        return value;
    }

    int power = (int)exponent - 127;
    unsigned odd_power = (unsigned)power & 1u;
    uint32_t mantissa = (bits & 0x007fffffu) | 0x00800000u;
    /* Stream the leading digits of mantissa << (23 + odd_power), then zeros. */
    uint32_t digits = mantissa << (7 + odd_power);
    uint32_t root = 0;
    uint32_t remainder = 0;
    for (int i = 0; i < 24; ++i) {
        remainder = (remainder << 2) | (digits >> 30);
        digits <<= 2;
        uint32_t trial = (root << 2) | 1u;
        root <<= 1;
        if (remainder >= trial) {
            remainder -= trial;
            root |= 1u;
        }
    }
    /* The midpoint square contains a quarter, so the integer radicand cannot tie. */
    root += remainder > root;
    unsigned root_exponent = (unsigned)((power - (int)odd_power) / 2 + 127);
    bits = (root_exponent << 23) + (root - 0x00800000u);
    memcpy(&value, &bits, sizeof value);
    return value;
}

static void rotation_coefficients(float app, float aqq, float apq, float *c, float *s)
{
    float x = app - aqq;
    float y = 2.0f * apq;
    if (isinf(x) || isinf(y)) {
        /* Rounded binary32 sin/cos of the standard C half-angles 0, pi/8,
           pi/4, 3*pi/8, pi/2. Keep the sign of y, including a signed zero. */
        float sine_magnitude;
        if (!isinf(y)) {
            *c = x < 0.0f ? -0x1.777a5cp-25f : 1.0f;
            sine_magnitude = x < 0.0f ? 1.0f : 0.0f;
        } else if (!isinf(x)) {
            *c = 0x1.6a09e6p-1f;
            sine_magnitude = *c;
        } else if (x < 0.0f) {
            *c = 0x1.87de2ap-2f;
            sine_magnitude = 0x1.d906bcp-1f;
        } else {
            *c = 0x1.d906bcp-1f;
            sine_magnitude = 0x1.87de2cp-2f;
        }
        *s = copysignf(sine_magnitude, y);
        return;
    }
    float ax = fabsf(x);
    float ay = fabsf(y);
    float scale = ax > ay ? ax : ay;
    float u = ax / scale;
    float v = ay / scale;
    float uu = u * u;
    float vv = v * v;
    float radius = binary_sqrt(uu + vv);
    float ratio = u / radius;
    float sum = 1.0f + ratio;
    float major = binary_sqrt(0.5f * sum);
    float twice_radius = 2.0f * radius;
    float denominator = twice_radius * major;
    float minor = v / denominator;

    /* Select the atan2 principal quadrant and avoid subtracting nearly equal FP32 values. */
    *c = x < 0.0f ? minor : major;
    *s = copysignf(x < 0.0f ? major : minor, y);
}

static void rotate_pair(float c, float s, float vip, float viq, float *p, float *q)
{
    float cp = c * vip;
    float sq = s * viq;
    float sp = -s * vip;
    float cq = c * viq;
    *p = cp + sq;
    *q = sp + cq;
}

/* Optional observer describes the bank writes of the staged device program. */
int dgeev_cmodel_traced(int n, const float *A, float *eigval, float *V,
                       int (*pivots)[2], dgeev_write *write, void *context)
{
    float B[DGEV_MAX_N * DGEV_MAX_N];
    float Bp[DGEV_MAX_N];
    float Bq[DGEV_MAX_N];

    if (n <= 0) {
        return 0;
    }
    if (n > DGEV_MAX_N) {
        return -1;
    }

    const int span = n * n;
    const int v_base = 1 + span;
    const int p_base = 1 + 2 * span;
    const int q_base = p_base + n;
    memcpy(B, A, (size_t)span * sizeof *B);
    for (int i = 0; write && i < span; ++i) {
        report(write, context, COPY_A, -1, 4, 1 + i, B[i]);
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            V[i * n + j] = i == j ? 1.0f : 0.0f;
            report(write, context, INIT_V, -1, 4, v_base + i * n + j, V[i * n + j]);
        }
    }

    int iter;
    for (iter = 0; iter < DGEV_MAX_ROUNDS; ++iter) {
        float max_off = 0.0f;
        int p = 0;
        int q = n > 1 ? 1 : 0;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                float candidate = fabsf(B[i * n + j]);
                if (candidate > max_off) {
                    max_off = candidate;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-6f || p == q) {
            break;
        }
        if (pivots) {
            pivots[iter][0] = p;
            pivots[iter][1] = q;
        }

        float c, s;
        rotation_coefficients(B[p * n + p], B[q * n + q], B[p * n + q], &c, &s);
        for (int i = 0; i < n; ++i) {
            rotate_pair(c, s, B[i * n + p], B[i * n + q], &Bp[i], &Bq[i]);
            report(write, context, COLUMN_TEMP, iter, 4, p_base + i, Bp[i]);
            report(write, context, COLUMN_TEMP, iter, 4, q_base + i, Bq[i]);
        }
        for (int i = 0; i < n; ++i) {
            B[i * n + p] = Bp[i];
            B[i * n + q] = Bq[i];
            report(write, context, COLUMN_BACK, iter, 4, 1 + i * n + p, Bp[i]);
            report(write, context, COLUMN_BACK, iter, 4, 1 + i * n + q, Bq[i]);
        }
        for (int j = 0; j < n; ++j) {
            rotate_pair(c, s, B[p * n + j], B[q * n + j], &Bp[j], &Bq[j]);
            report(write, context, ROW_TEMP, iter, 4, p_base + j, Bp[j]);
            report(write, context, ROW_TEMP, iter, 4, q_base + j, Bq[j]);
        }
        for (int j = 0; j < n; ++j) {
            B[p * n + j] = Bp[j];
            B[q * n + j] = Bq[j];
            report(write, context, ROW_BACK, iter, 4, 1 + p * n + j, Bp[j]);
            report(write, context, ROW_BACK, iter, 4, 1 + q * n + j, Bq[j]);
        }
        B[p * n + q] = 0.0f;
        B[q * n + p] = 0.0f;
        report(write, context, PIVOT_ZERO, iter, 4, 1 + p * n + q, 0.0f);
        report(write, context, PIVOT_ZERO, iter, 4, 1 + q * n + p, 0.0f);

        for (int i = 0; i < n; ++i) {
            rotate_pair(c, s, V[i * n + p], V[i * n + q], &V[i * n + p], &V[i * n + q]);
            report(write, context, VECTOR_TEMP, iter, 4, p_base + i, V[i * n + p]);
            report(write, context, VECTOR_TEMP, iter, 4, q_base + i, V[i * n + q]);
        }
        for (int i = 0; write && i < n; ++i) {
            report(write, context, VECTOR_BACK, iter, 4, v_base + i * n + p, V[i * n + p]);
            report(write, context, VECTOR_BACK, iter, 4, v_base + i * n + q, V[i * n + q]);
        }
    }
    for (int i = 0; i < n; ++i) {
        eigval[i] = B[i * n + i];
        report(write, context, EIGENVALUES, -1, 3, 1 + i, eigval[i]);
    }
    return iter;
}

/* Returns the number of rotations, or -1 if n exceeds the UPU workspace. */
int dgeev_cmodel(int n, const float *A, float *eigval, float *V, int (*pivots)[2])
{
    return dgeev_cmodel_traced(n, A, eigval, V, pivots, NULL, NULL);
}
