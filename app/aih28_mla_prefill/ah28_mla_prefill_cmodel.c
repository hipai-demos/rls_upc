/* AH28 MLA Prefill cmodel：TPU 混合精度（FP32<->INT32 量化/还原）+ alu_model.h 数值模型。
 * 输入与输出均为 binary32 位型（uint32_t）；与 AH28 v2 4-UPT 部署路径逐位一致。
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "alu_model.h"

enum
{
    AH28_MAX_GROUPS = 4,
    AH28_MAX_S = 16,
    AH28_D = 64,
    AH28_DCQ = 24,
    AH28_DCKV = 16,
    AH28_H = 4,
    AH28_DH = 16,
    AH28_DR = 8,
    AH28_DV = 12,
    AH28_FW = 14
};

typedef struct
{
    const uint32_t *X;        /* [S, 64] */
    const uint32_t *Wdkv;     /* [64, 16] */
    const uint32_t *Wuk;      /* [16, 64] */
    const uint32_t *Wuv;      /* [16, 48] */
    const uint32_t *Wdq;      /* [64, 24] */
    const uint32_t *Wuq;      /* [24, 64] */
    const uint32_t *Wqr;      /* [24, 32] */
    const uint32_t *Wkr;      /* [64, 8] */
    const uint32_t *Wo;       /* [48, 64] */
    const uint32_t *q_gamma;  /* [24] */
    const uint32_t *kv_gamma; /* [16] */
    const uint32_t *cosv;     /* [S, 4] */
    const uint32_t *sinv;     /* [S, 4] */
} ah28_cmodel_inputs;

static float cm_bits_to_f32(uint32_t w)
{
    float v;
    memcpy(&v, &w, sizeof(v));
    return v;
}

static uint32_t cm_f32_to_bits(float v)
{
    uint32_t w;
    memcpy(&w, &v, sizeof(w));
    return w;
}

static inline uint32_t cm_add(uint32_t a, uint32_t b) { return alu_fadd(a, b, ALU_RM_RNE).y; }
static inline uint32_t cm_sub(uint32_t a, uint32_t b) { return alu_fsub(a, b, ALU_RM_RNE).y; }
static inline uint32_t cm_mul(uint32_t a, uint32_t b) { return alu_fmul(a, b, ALU_RM_RNE).y; }
static inline uint32_t cm_fma(uint32_t a, uint32_t b, uint32_t c) { return alu_ffma(a, b, c, ALU_RM_RNE).y; }
static inline uint32_t cm_rcp(uint32_t x) { return alu_sfu_alg(ALU_SFU_RCP, x, ALU_RM_RNE).y; }
static inline uint32_t cm_rsqrt(uint32_t x) { return alu_sfu_alg(ALU_SFU_RSQRT, x, ALU_RM_RNE).y; }
static inline uint32_t cm_exp(uint32_t x) { return alu_sfu_alg(ALU_SFU_EXP, x, ALU_RM_RNE).y; }

static int cm_quantize(const uint32_t *in, size_t count, int fraction, float limit, int32_t *out)
{
    if (fraction < 0 || fraction > 20)
        return -1;
    const uint32_t exp_limit = (uint32_t)(149 - fraction) << 23;
    for (size_t i = 0; i < count; ++i)
    {
        const uint32_t w = in[i];
        const float fv = cm_bits_to_f32(w);
        if (!isfinite(fv) || fabsf(fv) > limit || (w & UINT32_C(0x7fffffff)) > exp_limit)
            return -1;
        const double scaled = ldexp((double)fv, fraction);
        const double mag = fabs(scaled);
        double integer = floor(mag);
        const double rest = mag - integer;
        if (rest > 0.5 || (rest == 0.5 && (((uint64_t)integer) & 1u) != 0))
            integer += 1.0;
        const int64_t signed_val = scaled < 0.0 ? -(int64_t)integer : (int64_t)integer;
        out[i] = (int32_t)signed_val;
    }
    return 0;
}

static int cm_project_matrix(int rows, int K, int N, const int32_t *A, const int32_t *B,
                             int act_fraction, uint32_t *C)
{
    int64_t a_max = 0, b_max = 0;
    for (int i = 0; i < rows * K; ++i)
    {
        const int64_t v = A[i] < 0 ? -(int64_t)A[i] : (int64_t)A[i];
        if (v > a_max)
            a_max = v;
    }
    for (int i = 0; i < K * N; ++i)
    {
        const int64_t v = B[i] < 0 ? -(int64_t)B[i] : (int64_t)B[i];
        if (v > b_max)
            b_max = v;
    }
    if ((int64_t)K * a_max * b_max > INT32_MAX)
        return -1;

    const int shift = act_fraction + AH28_FW;
    for (int r = 0; r < rows; ++r)
    {
        for (int n = 0; n < N; ++n)
        {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k)
                acc = (int32_t)((uint32_t)acc + (uint32_t)(A[r * K + k] * B[k * N + n]));
            C[r * N + n] = cm_f32_to_bits((float)ldexp((double)acc, -shift));
        }
    }
    return 0;
}

static uint32_t cm_dot(const uint32_t *a, const uint32_t *b, int n)
{
    uint32_t acc = 0;
    for (int i = 0; i < n; ++i)
        acc = cm_fma(a[i], b[i], acc);
    return acc;
}

static void cm_norm_row(const uint32_t *in, const uint32_t *gamma, int cols,
                        uint32_t eps, uint32_t *out)
{
    const uint32_t total = cm_dot(in, in, cols);
    const uint32_t mean = cm_mul(total, cm_f32_to_bits(1.0f / (float)cols));
    const uint32_t inv = cm_rsqrt(cm_add(mean, eps));
    for (int c = 0; c < cols; ++c)
        out[c] = cm_mul(cm_mul(in[c], inv), gamma[c]);
}

static void cm_rotate_row(const uint32_t *in, const uint32_t *cosv, const uint32_t *sinv,
                          uint32_t *out)
{
    for (int p = 0; p < AH28_DR / 2; ++p)
    {
        const uint32_t a = in[2 * p], b = in[2 * p + 1];
        const uint32_t c = cosv[p], s = sinv[p];
        out[2 * p] = cm_sub(cm_mul(a, c), cm_mul(b, s));
        out[2 * p + 1] = cm_add(cm_mul(b, c), cm_mul(a, s));
    }
}

static void cm_softmax(const uint32_t *scores, int n, uint32_t *probs)
{
    uint32_t largest = scores[0];
    for (int i = 1; i < n; ++i)
    {
        if (cm_bits_to_f32(scores[i]) > cm_bits_to_f32(largest))
            largest = scores[i];
    }
    uint32_t total = 0;
    uint32_t exps[AH28_MAX_S];
    for (int i = 0; i < n; ++i)
    {
        exps[i] = cm_exp(cm_sub(scores[i], largest));
        total = cm_add(total, exps[i]);
    }
    const uint32_t inv = cm_rcp(total);
    for (int i = 0; i < n; ++i)
        probs[i] = cm_mul(exps[i], inv);
}

/* groups 取 1..4，对应 S = groups * 4 个 token。成功返回 0，非法输入或溢出返回 -1。 */
int ah28_mla_prefill_cmodel(int groups, const ah28_cmodel_inputs *in, uint32_t *y_out)
{
    if (groups < 1 || groups > AH28_MAX_GROUPS || !in || !y_out ||
        !in->X || !in->Wdkv || !in->Wuk || !in->Wuv || !in->Wdq || !in->Wuq ||
        !in->Wqr || !in->Wkr || !in->Wo || !in->q_gamma || !in->kv_gamma ||
        !in->cosv || !in->sinv)
        return -1;

    const int S = groups * 4;
    const float w_lim = 0.4f;
    const uint32_t eps = UINT32_C(0x358637bd);   /* 1e-6f */
    const uint32_t scale = UINT32_C(0x3e5105eb); /* 1 / sqrt(24) */

    int32_t wdkv_q[AH28_D * AH28_DCKV], wdq_q[AH28_D * AH28_DCQ], wkr_q[AH28_D * AH28_DR];
    int32_t wuk_q[AH28_DCKV * AH28_H * AH28_DH], wuv_q[AH28_DCKV * AH28_H * AH28_DV];
    int32_t wuq_q[AH28_DCQ * AH28_H * AH28_DH], wqr_q[AH28_DCQ * AH28_H * AH28_DR];
    int32_t wo_q[AH28_H * AH28_DV * AH28_D];
    int32_t x_q[AH28_MAX_S * AH28_D];

    if (cm_quantize(in->Wdkv, AH28_D * AH28_DCKV, AH28_FW, w_lim, wdkv_q) ||
        cm_quantize(in->Wdq, AH28_D * AH28_DCQ, AH28_FW, w_lim, wdq_q) ||
        cm_quantize(in->Wkr, AH28_D * AH28_DR, AH28_FW, w_lim, wkr_q) ||
        cm_quantize(in->Wuk, AH28_DCKV * AH28_H * AH28_DH, AH28_FW, w_lim, wuk_q) ||
        cm_quantize(in->Wuv, AH28_DCKV * AH28_H * AH28_DV, AH28_FW, w_lim, wuv_q) ||
        cm_quantize(in->Wuq, AH28_DCQ * AH28_H * AH28_DH, AH28_FW, w_lim, wuq_q) ||
        cm_quantize(in->Wqr, AH28_DCQ * AH28_H * AH28_DR, AH28_FW, w_lim, wqr_q) ||
        cm_quantize(in->Wo, AH28_H * AH28_DV * AH28_D, AH28_FW, w_lim, wo_q) ||
        cm_quantize(in->X, (size_t)S * AH28_D, 13, 0.5f, x_q))
        return -1;

    uint32_t ckv_raw[AH28_MAX_S * AH28_DCKV], cq_raw[AH28_MAX_S * AH28_DCQ];
    uint32_t kr_raw[AH28_MAX_S * AH28_DR];
    if (cm_project_matrix(S, AH28_D, AH28_DCKV, x_q, wdkv_q, 13, ckv_raw) ||
        cm_project_matrix(S, AH28_D, AH28_DCQ, x_q, wdq_q, 13, cq_raw) ||
        cm_project_matrix(S, AH28_D, AH28_DR, x_q, wkr_q, 13, kr_raw))
        return -1;

    uint32_t ckv[AH28_MAX_S * AH28_DCKV], cq[AH28_MAX_S * AH28_DCQ];
    uint32_t positions[AH28_MAX_S * AH28_DR];
    for (int t = 0; t < S; ++t)
    {
        cm_norm_row(ckv_raw + t * AH28_DCKV, in->kv_gamma, AH28_DCKV, eps, ckv + t * AH28_DCKV);
        cm_norm_row(cq_raw + t * AH28_DCQ, in->q_gamma, AH28_DCQ, eps, cq + t * AH28_DCQ);
        cm_rotate_row(kr_raw + t * AH28_DR, in->cosv + t * 4, in->sinv + t * 4,
                      positions + t * AH28_DR);
    }

    int32_t ckv_q[AH28_MAX_S * AH28_DCKV], cq_q[AH28_MAX_S * AH28_DCQ];
    if (cm_quantize(ckv, (size_t)S * AH28_DCKV, 11, 8.0f, ckv_q) ||
        cm_quantize(cq, (size_t)S * AH28_DCQ, 10, 8.0f, cq_q))
        return -1;

    uint32_t keys[AH28_MAX_S * AH28_H * AH28_DH];
    uint32_t values[AH28_MAX_S * AH28_H * AH28_DV];
    uint32_t query[AH28_MAX_S * AH28_H * AH28_DH];
    uint32_t qr_raw[AH28_MAX_S * AH28_H * AH28_DR];
    uint32_t qr[AH28_MAX_S * AH28_H * AH28_DR];

    if (cm_project_matrix(S, AH28_DCKV, AH28_H * AH28_DH, ckv_q, wuk_q, 11, keys) ||
        cm_project_matrix(S, AH28_DCKV, AH28_H * AH28_DV, ckv_q, wuv_q, 11, values) ||
        cm_project_matrix(S, AH28_DCQ, AH28_H * AH28_DH, cq_q, wuq_q, 10, query) ||
        cm_project_matrix(S, AH28_DCQ, AH28_H * AH28_DR, cq_q, wqr_q, 10, qr_raw))
        return -1;

    for (int t = 0; t < S; ++t)
    {
        for (int h = 0; h < AH28_H; ++h)
        {
            const int off = (t * AH28_H + h) * AH28_DR;
            cm_rotate_row(qr_raw + off, in->cosv + t * 4, in->sinv + t * 4, qr + off);
        }
    }

    uint32_t heads[AH28_MAX_S * AH28_H * AH28_DV];
    for (int t = 0; t < S; ++t)
    {
        for (int h = 0; h < AH28_H; ++h)
        {
            uint32_t scores[AH28_MAX_S], probs[AH28_MAX_S];
            const uint32_t *qt = query + (t * AH28_H + h) * AH28_DH;
            const uint32_t *qrt = qr + (t * AH28_H + h) * AH28_DR;
            for (int j = 0; j <= t; ++j)
            {
                const uint32_t content = cm_dot(qt, keys + (j * AH28_H + h) * AH28_DH, AH28_DH);
                const uint32_t position = cm_dot(qrt, positions + j * AH28_DR, AH28_DR);
                scores[j] = cm_mul(cm_add(content, position), scale);
            }
            cm_softmax(scores, t + 1, probs);
            for (int d = 0; d < AH28_DV; ++d)
            {
                uint32_t col[AH28_MAX_S];
                for (int j = 0; j <= t; ++j)
                    col[j] = values[(j * AH28_H + h) * AH28_DV + d];
                heads[(t * AH28_H + h) * AH28_DV + d] = cm_dot(probs, col, t + 1);
            }
        }
    }

    int32_t heads_q[AH28_MAX_S * AH28_H * AH28_DV];
    if (cm_quantize(heads, (size_t)S * AH28_H * AH28_DV, 9, 12.0f, heads_q) ||
        cm_project_matrix(S, AH28_H * AH28_DV, AH28_D, heads_q, wo_q, 9, y_out))
        return -1;
    return 0;
}
