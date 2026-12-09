/* AH34 MLA Batch Decode cmodel：TPU 混合精度（FP32<->INT32 量化/还原）+ alu_model.h 数值模型。
 * 输入与输出均为 binary32 位型（uint32_t）；与 AH34 4-UPT 部署路径逐位一致。
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "alu_model.h"

enum
{
    AH34_B = 4,
    AH34_CAPACITY = 32,
    AH34_HISTORY = 31,
    AH34_VALID_KV = 32,
    AH34_D = 64,
    AH34_DCQ = 24,
    AH34_DCKV = 16,
    AH34_H = 4,
    AH34_DH = 16,
    AH34_DR = 8,
    AH34_DV = 12,
    AH34_FW = 14
};

typedef struct
{
    const uint32_t *X;        /* [4, 64] */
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
    const uint32_t *cosv;     /* [4, 4] */
    const uint32_t *sinv;     /* [4, 4] */
    const uint32_t *ckv;      /* [4, 32, 16] */
    const uint32_t *kr;       /* [4, 32, 8] */
    uint32_t eps;
    uint32_t scale;
} ah34_cmodel_inputs;

typedef struct
{
    uint32_t *y;   /* [4, 64] */
    uint32_t *ckv; /* [4, 16]，可为 NULL */
    uint32_t *kr;  /* [4, 8]，可为 NULL */
    uint32_t *qa;  /* [4, 4, 16]，可为 NULL */
    uint32_t *qr;  /* [4, 4, 8]，可为 NULL */
    uint32_t *p;   /* [4, 4, 32]，可为 NULL */
    uint32_t *lat; /* [4, 4, 16]，可为 NULL */
} ah34_cmodel_outputs;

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

static int cm_fixed_one(uint32_t word, int fraction, int32_t *out)
{
    const float fv = cm_bits_to_f32(word);
    if (!isfinite(fv))
        return -1;
    const double scaled = ldexp((double)fv, fraction);
    const double mag = fabs(scaled);
    double integer = floor(mag);
    const double rest = mag - integer;
    if (rest > 0.5 || (rest == 0.5 && (((uint64_t)integer) & 1u) != 0))
        integer += 1.0;
    const int64_t signed_val = scaled < 0.0 ? -(int64_t)integer : (int64_t)integer;
    if (signed_val > (1LL << 22) || signed_val < -(1LL << 22))
        return -1;
    *out = (int32_t)signed_val;
    return 0;
}

static int cm_quantize_vec(const uint32_t *in, int n, int fraction, int32_t *out)
{
    for (int i = 0; i < n; ++i)
    {
        if (cm_fixed_one(in[i], fraction, &out[i]) != 0)
            return -1;
    }
    return 0;
}

/* 标量行向量乘行主序权重片 W[K, N]（步长 ldw），检查每步前缀和在有符号 INT32 范围内。 */
static int cm_project_vec(const uint32_t *x_fp, int K, const int32_t *W, int ldw, int N,
                          int act_fraction, uint32_t *y_fp)
{
    int32_t x_q[AH34_D];
    if (cm_quantize_vec(x_fp, K, act_fraction, x_q) != 0)
        return -1;
    const int shift = act_fraction + AH34_FW;
    for (int j = 0; j < N; ++j)
    {
        int64_t total = 0;
        for (int k = 0; k < K; ++k)
        {
            total += (int64_t)x_q[k] * (int64_t)W[k * ldw + j];
            if (total < -(1LL << 31) || total >= (1LL << 31))
                return -1;
        }
        y_fp[j] = cm_f32_to_bits((float)ldexp((double)(int32_t)total, -shift));
    }
    return 0;
}

/* 吸收投影：qc[h, d] * Wuk[c, h*16 + d]，归约轴 d=0..15，输出 c=0..15。 */
static int cm_project_absorb(const uint32_t *qc_h, const int32_t *wuk_q, int h,
                             int act_fraction, uint32_t *qa_h)
{
    int32_t q_q[AH34_DH];
    if (cm_quantize_vec(qc_h, AH34_DH, act_fraction, q_q) != 0)
        return -1;
    const int shift = act_fraction + AH34_FW;
    for (int c = 0; c < AH34_DCKV; ++c)
    {
        int64_t total = 0;
        const int32_t *wrow = wuk_q + c * (AH34_H * AH34_DH) + h * AH34_DH;
        for (int d = 0; d < AH34_DH; ++d)
        {
            total += (int64_t)q_q[d] * (int64_t)wrow[d];
            if (total < -(1LL << 31) || total >= (1LL << 31))
                return -1;
        }
        qa_h[c] = cm_f32_to_bits((float)ldexp((double)(int32_t)total, -shift));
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

static void cm_norm(const uint32_t *in, const uint32_t *gamma, int cols,
                    uint32_t eps, uint32_t *out)
{
    const uint32_t total = cm_dot(in, in, cols);
    const uint32_t mean = cm_mul(total, cm_f32_to_bits(1.0f / (float)cols));
    const uint32_t inv = cm_rsqrt(cm_add(mean, eps));
    for (int c = 0; c < cols; ++c)
        out[c] = cm_mul(cm_mul(in[c], inv), gamma[c]);
}

static void cm_rotate(const uint32_t *in, const uint32_t *cosv, const uint32_t *sinv,
                      uint32_t *out)
{
    for (int p = 0; p < AH34_DR / 2; ++p)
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
    uint32_t exps[AH34_VALID_KV];
    for (int i = 0; i < n; ++i)
    {
        exps[i] = cm_exp(cm_sub(scores[i], largest));
        total = cm_add(total, exps[i]);
    }
    const uint32_t inv = cm_rcp(total);
    for (int i = 0; i < n; ++i)
        probs[i] = cm_mul(exps[i], inv);
}

int ah34_mla_decode_cmodel(const ah34_cmodel_inputs *in, ah34_cmodel_outputs *out)
{
    if (!in || !out || !out->y ||
        !in->X || !in->Wdkv || !in->Wuk || !in->Wuv || !in->Wdq || !in->Wuq ||
        !in->Wqr || !in->Wkr || !in->Wo || !in->q_gamma || !in->kv_gamma ||
        !in->cosv || !in->sinv || !in->ckv || !in->kr)
        return -1;

    int32_t wdkv_q[AH34_D * AH34_DCKV], wdq_q[AH34_D * AH34_DCQ], wkr_q[AH34_D * AH34_DR];
    int32_t wuk_q[AH34_DCKV * AH34_H * AH34_DH], wuv_q[AH34_DCKV * AH34_H * AH34_DV];
    int32_t wuq_q[AH34_DCQ * AH34_H * AH34_DH], wqr_q[AH34_DCQ * AH34_H * AH34_DR];
    int32_t wo_q[AH34_H * AH34_DV * AH34_D];

    if (cm_quantize_vec(in->Wdkv, AH34_D * AH34_DCKV, AH34_FW, wdkv_q) ||
        cm_quantize_vec(in->Wdq, AH34_D * AH34_DCQ, AH34_FW, wdq_q) ||
        cm_quantize_vec(in->Wkr, AH34_D * AH34_DR, AH34_FW, wkr_q) ||
        cm_quantize_vec(in->Wuk, AH34_DCKV * AH34_H * AH34_DH, AH34_FW, wuk_q) ||
        cm_quantize_vec(in->Wuv, AH34_DCKV * AH34_H * AH34_DV, AH34_FW, wuv_q) ||
        cm_quantize_vec(in->Wuq, AH34_DCQ * AH34_H * AH34_DH, AH34_FW, wuq_q) ||
        cm_quantize_vec(in->Wqr, AH34_DCQ * AH34_H * AH34_DR, AH34_FW, wqr_q) ||
        cm_quantize_vec(in->Wo, AH34_H * AH34_DV * AH34_D, AH34_FW, wo_q))
        return -1;

    for (int b = 0; b < AH34_B; ++b)
    {
        const uint32_t *xs = in->X + b * AH34_D;
        const uint32_t *cs = in->cosv + b * (AH34_DR / 2);
        const uint32_t *sn = in->sinv + b * (AH34_DR / 2);

        uint32_t ckv_raw[AH34_DCKV], cq_raw[AH34_DCQ], kr_raw[AH34_DR];
        uint32_t ckv_new[AH34_DCKV], cq[AH34_DCQ], kr_new[AH34_DR];
        if (cm_project_vec(xs, AH34_D, wdkv_q, AH34_DCKV, AH34_DCKV, 13, ckv_raw) ||
            cm_project_vec(xs, AH34_D, wdq_q, AH34_DCQ, AH34_DCQ, 13, cq_raw) ||
            cm_project_vec(xs, AH34_D, wkr_q, AH34_DR, AH34_DR, 13, kr_raw))
            return -1;

        cm_norm(ckv_raw, in->kv_gamma, AH34_DCKV, in->eps, ckv_new);
        cm_norm(cq_raw, in->q_gamma, AH34_DCQ, in->eps, cq);
        cm_rotate(kr_raw, cs, sn, kr_new);
        if (out->ckv)
            memcpy(out->ckv + b * AH34_DCKV, ckv_new, sizeof(ckv_new));
        if (out->kr)
            memcpy(out->kr + b * AH34_DR, kr_new, sizeof(kr_new));

        uint32_t ckvs[AH34_VALID_KV][AH34_DCKV];
        uint32_t krs[AH34_VALID_KV][AH34_DR];
        for (int n = 0; n < AH34_HISTORY; ++n)
        {
            memcpy(ckvs[n], in->ckv + (b * AH34_CAPACITY + n) * AH34_DCKV, sizeof(ckvs[n]));
            memcpy(krs[n], in->kr + (b * AH34_CAPACITY + n) * AH34_DR, sizeof(krs[n]));
        }
        memcpy(ckvs[AH34_HISTORY], ckv_new, sizeof(ckv_new));
        memcpy(krs[AH34_HISTORY], kr_new, sizeof(kr_new));

        uint32_t heads[AH34_H * AH34_DV];
        for (int h = 0; h < AH34_H; ++h)
        {
            uint32_t qc_h[AH34_DH], qr_raw_h[AH34_DR], qa_h[AH34_DCKV], qr_h[AH34_DR];
            if (cm_project_vec(cq, AH34_DCQ, wuq_q + h * AH34_DH, AH34_H * AH34_DH, AH34_DH, 10, qc_h) ||
                cm_project_vec(cq, AH34_DCQ, wqr_q + h * AH34_DR, AH34_H * AH34_DR, AH34_DR, 10, qr_raw_h) ||
                cm_project_absorb(qc_h, wuk_q, h, 7, qa_h))
                return -1;
            cm_rotate(qr_raw_h, cs, sn, qr_h);

            uint32_t scores[AH34_VALID_KV], probs[AH34_VALID_KV], lat[AH34_DCKV];
            for (int n = 0; n < AH34_VALID_KV; ++n)
            {
                const uint32_t cdot = cm_dot(qa_h, ckvs[n], AH34_DCKV);
                const uint32_t rdot = cm_dot(qr_h, krs[n], AH34_DR);
                scores[n] = cm_mul(cm_add(cdot, rdot), in->scale);
            }
            cm_softmax(scores, AH34_VALID_KV, probs);
            for (int c = 0; c < AH34_DCKV; ++c)
            {
                uint32_t col[AH34_VALID_KV];
                for (int n = 0; n < AH34_VALID_KV; ++n)
                    col[n] = ckvs[n][c];
                lat[c] = cm_dot(probs, col, AH34_VALID_KV);
            }
            if (cm_project_vec(lat, AH34_DCKV, wuv_q + h * AH34_DV, AH34_H * AH34_DV, AH34_DV, 10,
                               heads + h * AH34_DV))
                return -1;

            if (out->qa)
                memcpy(out->qa + (b * AH34_H + h) * AH34_DCKV, qa_h, sizeof(qa_h));
            if (out->qr)
                memcpy(out->qr + (b * AH34_H + h) * AH34_DR, qr_h, sizeof(qr_h));
            if (out->p)
                memcpy(out->p + (b * AH34_H + h) * AH34_VALID_KV, probs, sizeof(probs));
            if (out->lat)
                memcpy(out->lat + (b * AH34_H + h) * AH34_DCKV, lat, sizeof(lat));
        }

        if (cm_project_vec(heads, AH34_H * AH34_DV, wo_q, AH34_D, AH34_D, 6, out->y + b * AH34_D))
            return -1;
    }
    return 0;
}
