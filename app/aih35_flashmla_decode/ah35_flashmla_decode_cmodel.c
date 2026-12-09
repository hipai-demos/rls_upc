/* AH35 FlashMLA Decode v2 cmodel：TPU 混合精度（FP32<->INT32 量化/高16+低16还原）
 * + Paged KV / Split-KV / 两级有序 online softmax + alu_model.h 数值模型。
 * 输入与输出均为 binary32 位型（uint32_t）；与 AH35 v2 4-UPT 部署路径逐位一致。
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "alu_model.h"

enum
{
    AH35_D = 64,
    AH35_DCQ = 24,
    AH35_DCKV = 16,
    AH35_H = 4,
    AH35_DH = 16,
    AH35_DR = 8,
    AH35_DV = 12,
    AH35_UPTS = 4,
    AH35_MAX_BATCH = 4,
    AH35_PAGE_SLOTS = 8,
    AH35_LOCAL_PAGES = 6,
    AH35_LOGICAL_PAGES = 17,
    AH35_PAGE_WORDS = 192, /* 8*16 ckv + 8*8 kr */
    AH35_FW = 14
};

typedef struct
{
    unsigned upt, first_page, end_page;
} ah35_cm_split;

typedef struct
{
    unsigned history, split_count;
    ah35_cm_split splits[AH35_UPTS];
} ah35_cm_request;

typedef struct
{
    unsigned batch;
    ah35_cm_request requests[AH35_MAX_BATCH];
} ah35_cm_profile;

static const ah35_cm_profile ah35_cm_profiles[] = {
    {4, {{31, 1, {{0, 0, 4}}}, {31, 1, {{1, 0, 4}}},
         {31, 1, {{2, 0, 4}}}, {31, 1, {{3, 0, 4}}}}},
    {1, {{128, 4, {{0, 0, 4}, {1, 4, 8}, {2, 8, 12}, {3, 12, 17}}}}},
    {4, {{96, 4, {{1, 0, 3}, {2, 3, 6}, {3, 6, 8}, {0, 8, 13}}},
         {10, 1, {{1, 0, 2}}}, {10, 1, {{2, 0, 2}}}, {10, 1, {{3, 0, 2}}}}}
};

typedef struct
{
    const uint32_t *X;        /* [B, 64] */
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
    const uint32_t *cosv;     /* [B, 4] */
    const uint32_t *sinv;     /* [B, 4] */
    const uint32_t *table;    /* [B, 17] */
} ah35_cmodel_inputs;

typedef struct
{
    int has_value;
    uint32_t m, l;
    uint32_t o[AH35_DCKV];
} ah35_cm_state;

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

static int cm_quantize_one(uint32_t word, int fraction, int32_t *out)
{
    const double scaled = ldexp((double)cm_bits_to_f32(word), fraction);
    if (!isfinite(scaled) || fabs(scaled) > (double)(1 << 22))
        return -1;
    const double mag = fabs(scaled);
    double integer = floor(mag);
    const double rest = mag - integer;
    if (rest > 0.5 || (rest == 0.5 && (((uint64_t)integer) & 1u) != 0))
        integer += 1.0;
    const int64_t signed_val = scaled < 0.0 ? -(int64_t)integer : (int64_t)integer;
    *out = (int32_t)signed_val;
    return 0;
}

static int cm_quantize_vec(const uint32_t *in, int n, int fraction, int32_t *out)
{
    for (int i = 0; i < n; ++i)
    {
        if (cm_quantize_one(in[i], fraction, &out[i]) != 0)
            return -1;
    }
    return 0;
}

/* 高 16 位按有符号、低 16 位按无符号分别精确缩放后做一次 alu_fadd。 */
static uint32_t cm_restore(int32_t total, int fraction)
{
    const uint32_t lo = (uint32_t)total & UINT32_C(0xFFFF);
    const int32_t hi = (total - (int32_t)lo) / 65536;
    const uint32_t high_bits = cm_f32_to_bits((float)ldexp((double)hi, 16 - fraction));
    const uint32_t low_bits = cm_f32_to_bits((float)ldexp((double)lo, -fraction));
    return cm_add(high_bits, low_bits);
}

static int cm_project_vec(const uint32_t *x_fp, int K, const int32_t *W, int ldw, int N,
                          int act_fraction, uint32_t *y_fp, uint64_t *bound_out)
{
    int32_t x_q[AH35_D];
    if (cm_quantize_vec(x_fp, K, act_fraction, x_q) != 0)
        return -1;
    const int shift = act_fraction + AH35_FW;
    for (int j = 0; j < N; ++j)
    {
        int64_t total = 0;
        uint64_t abs_sum = 0;
        for (int k = 0; k < K; ++k)
        {
            const int64_t prod = (int64_t)x_q[k] * (int64_t)W[k * ldw + j];
            total += prod;
            abs_sum += (uint64_t)(prod < 0 ? -prod : prod);
        }
        if (abs_sum > (uint64_t)INT32_MAX)
            return -1;
        if (bound_out && abs_sum > *bound_out)
            *bound_out = abs_sum;
        y_fp[j] = cm_restore((int32_t)total, shift);
    }
    return 0;
}

static int cm_project_absorb(const uint32_t *qc_h, const int32_t *wuk_q, int h,
                             int act_fraction, uint32_t *qa_h, uint64_t *bound_out)
{
    int32_t q_q[AH35_DH];
    if (cm_quantize_vec(qc_h, AH35_DH, act_fraction, q_q) != 0)
        return -1;
    const int shift = act_fraction + AH35_FW;
    for (int c = 0; c < AH35_DCKV; ++c)
    {
        int64_t total = 0;
        uint64_t abs_sum = 0;
        const int32_t *wrow = wuk_q + c * (AH35_H * AH35_DH) + h * AH35_DH;
        for (int d = 0; d < AH35_DH; ++d)
        {
            const int64_t prod = (int64_t)q_q[d] * (int64_t)wrow[d];
            total += prod;
            abs_sum += (uint64_t)(prod < 0 ? -prod : prod);
        }
        if (abs_sum > (uint64_t)INT32_MAX)
            return -1;
        if (bound_out && abs_sum > *bound_out)
            *bound_out = abs_sum;
        qa_h[c] = cm_restore((int32_t)total, shift);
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
    for (int p = 0; p < AH35_DR / 2; ++p)
    {
        const uint32_t a = in[2 * p], b = in[2 * p + 1];
        const uint32_t c = cosv[p], s = sinv[p];
        out[2 * p] = cm_sub(cm_mul(a, c), cm_mul(b, s));
        out[2 * p + 1] = cm_add(cm_mul(b, c), cm_mul(a, s));
    }
}

static ah35_cm_state cm_attention_page(const uint32_t *content, const uint32_t *position,
                                       const uint32_t *page, unsigned slots)
{
    const uint32_t scale = UINT32_C(0x3E5105EB);
    const uint32_t sign = UINT32_C(0x80000000);
    uint32_t scores[AH35_PAGE_SLOTS] = {0}, exps[AH35_PAGE_SLOTS] = {0};
    for (unsigned j = 0; j < slots; ++j)
    {
        const uint32_t cdot = cm_dot(content, page + j * AH35_DCKV, AH35_DCKV);
        const uint32_t rdot = cm_dot(position, page + 128 + j * AH35_DR, AH35_DR);
        scores[j] = cm_mul(cm_add(cdot, rdot), scale);
    }

    uint32_t m = scores[0];
    for (unsigned j = 1; j < slots; ++j)
    {
        if (cm_bits_to_f32(scores[j]) > cm_bits_to_f32(m))
            m = scores[j];
    }

    uint32_t l = 0;
    for (unsigned j = 0; j < slots; ++j)
    {
        exps[j] = cm_exp(cm_add(scores[j], m ^ sign));
        l = cm_add(l, exps[j]);
    }

    ah35_cm_state state;
    state.has_value = 1;
    state.m = m;
    state.l = l;
    for (int c = 0; c < AH35_DCKV; ++c)
    {
        uint32_t col[AH35_PAGE_SLOTS];
        for (unsigned j = 0; j < slots; ++j)
            col[j] = page[j * AH35_DCKV + c];
        state.o[c] = cm_dot(exps, col, (int)slots);
    }
    return state;
}

static void cm_merge(ah35_cm_state *left, const ah35_cm_state *right)
{
    if (!left->has_value)
    {
        *left = *right;
        return;
    }
    const uint32_t one = UINT32_C(0x3F800000);
    uint32_t m, a, b;
    if (cm_bits_to_f32(right->m) > cm_bits_to_f32(left->m))
    {
        m = right->m;
        a = cm_exp(cm_sub(left->m, right->m));
        b = one;
    }
    else
    {
        m = left->m;
        a = one;
        b = cm_exp(cm_sub(right->m, left->m));
    }
    left->m = m;
    left->l = cm_fma(right->l, b, cm_mul(left->l, a));
    for (int c = 0; c < AH35_DCKV; ++c)
        left->o[c] = cm_fma(right->o[c], b, cm_mul(left->o[c], a));
}

/* profile_id 取 1..3。cache 为 [4][6][192] binary32 位型（原地追加新槽）。
 * y_out 为 [B][64]；int32_bounds（可为 NULL）按 Wdkv,Wuk,Wuv,Wdq,Wuq,Wqr,Wkr,Wo 顺序返回上界。
 */
int ah35_flashmla_decode_cmodel(unsigned profile_id, const ah35_cmodel_inputs *in,
                                uint32_t *cache, uint32_t *y_out, uint64_t *int32_bounds)
{
    if (profile_id < 1 || profile_id > 3 || !in || !cache || !y_out ||
        !in->X || !in->Wdkv || !in->Wuk || !in->Wuv || !in->Wdq || !in->Wuq ||
        !in->Wqr || !in->Wkr || !in->Wo || !in->q_gamma || !in->kv_gamma ||
        !in->cosv || !in->sinv || !in->table)
        return -1;

    const ah35_cm_profile *profile = &ah35_cm_profiles[profile_id - 1];
    unsigned used[AH35_UPTS] = {0};
    for (unsigned b = 0; b < profile->batch; ++b)
    {
        const ah35_cm_request *req = &profile->requests[b];
        for (unsigned s = 0; s < req->split_count; ++s)
        {
            const ah35_cm_split *sp = &req->splits[s];
            for (unsigned p = sp->first_page; p < sp->end_page; ++p)
            {
                const uint32_t entry = in->table[b * AH35_LOGICAL_PAGES + p];
                const unsigned upt = entry >> 3;
                const unsigned slot = entry & 7u;
                if (upt != sp->upt || slot >= AH35_LOCAL_PAGES || (used[upt] & (1u << slot)))
                    return -1;
                used[upt] |= 1u << slot;
            }
        }
    }

    int32_t wdkv_q[AH35_D * AH35_DCKV], wuk_q[AH35_DCKV * AH35_H * AH35_DH];
    int32_t wuv_q[AH35_DCKV * AH35_H * AH35_DV], wdq_q[AH35_D * AH35_DCQ];
    int32_t wuq_q[AH35_DCQ * AH35_H * AH35_DH], wqr_q[AH35_DCQ * AH35_H * AH35_DR];
    int32_t wkr_q[AH35_D * AH35_DR], wo_q[AH35_H * AH35_DV * AH35_D];

    if (cm_quantize_vec(in->Wdkv, AH35_D * AH35_DCKV, AH35_FW, wdkv_q) ||
        cm_quantize_vec(in->Wuk, AH35_DCKV * AH35_H * AH35_DH, AH35_FW, wuk_q) ||
        cm_quantize_vec(in->Wuv, AH35_DCKV * AH35_H * AH35_DV, AH35_FW, wuv_q) ||
        cm_quantize_vec(in->Wdq, AH35_D * AH35_DCQ, AH35_FW, wdq_q) ||
        cm_quantize_vec(in->Wuq, AH35_DCQ * AH35_H * AH35_DH, AH35_FW, wuq_q) ||
        cm_quantize_vec(in->Wqr, AH35_DCQ * AH35_H * AH35_DR, AH35_FW, wqr_q) ||
        cm_quantize_vec(in->Wkr, AH35_D * AH35_DR, AH35_FW, wkr_q) ||
        cm_quantize_vec(in->Wo, AH35_H * AH35_DV * AH35_D, AH35_FW, wo_q))
        return -1;

    uint64_t bounds[8] = {0};
    const uint32_t eps = UINT32_C(0x358637BD);

    for (unsigned b = 0; b < profile->batch; ++b)
    {
        const ah35_cm_request *req = &profile->requests[b];
        const uint32_t *x = in->X + b * AH35_D;
        const uint32_t *cs = in->cosv + b * (AH35_DR / 2);
        const uint32_t *sn = in->sinv + b * (AH35_DR / 2);

        uint32_t ckv_raw[AH35_DCKV], cq_raw[AH35_DCQ], kr_raw[AH35_DR];
        uint32_t ckv[AH35_DCKV], cq[AH35_DCQ], kr[AH35_DR];
        uint32_t qc[AH35_H * AH35_DH], qr_raw[AH35_H * AH35_DR];
        if (cm_project_vec(x, AH35_D, wdkv_q, AH35_DCKV, AH35_DCKV, 13, ckv_raw, &bounds[0]) ||
            cm_project_vec(x, AH35_D, wdq_q, AH35_DCQ, AH35_DCQ, 13, cq_raw, &bounds[3]) ||
            cm_project_vec(x, AH35_D, wkr_q, AH35_DR, AH35_DR, 13, kr_raw, &bounds[6]))
            return -1;

        cm_norm(ckv_raw, in->kv_gamma, AH35_DCKV, eps, ckv);
        cm_norm(cq_raw, in->q_gamma, AH35_DCQ, eps, cq);
        cm_rotate(kr_raw, cs, sn, kr);

        if (cm_project_vec(cq, AH35_DCQ, wuq_q, AH35_H * AH35_DH, AH35_H * AH35_DH, 10, qc, &bounds[4]) ||
            cm_project_vec(cq, AH35_DCQ, wqr_q, AH35_H * AH35_DR, AH35_H * AH35_DR, 10, qr_raw, &bounds[5]))
            return -1;

        uint32_t q_content[AH35_H][AH35_DCKV];
        uint32_t q_position[AH35_H][AH35_DR];
        for (int h = 0; h < AH35_H; ++h)
        {
            if (cm_project_absorb(qc + h * AH35_DH, wuk_q, h, 7, q_content[h], &bounds[1]) != 0)
                return -1;
            cm_rotate(qr_raw + h * AH35_DR, cs, sn, q_position[h]);
        }

        const unsigned app_page = req->history / AH35_PAGE_SLOTS;
        const unsigned app_off = req->history % AH35_PAGE_SLOTS;
        const uint32_t app_entry = in->table[b * AH35_LOGICAL_PAGES + app_page];
        uint32_t *dst_page = cache + ((app_entry >> 3) * AH35_LOCAL_PAGES + (app_entry & 7u)) * AH35_PAGE_WORDS;
        memcpy(dst_page + app_off * AH35_DCKV, ckv, sizeof(ckv));
        memcpy(dst_page + 128 + app_off * AH35_DR, kr, sizeof(kr));

        uint32_t heads[AH35_H * AH35_DV];
        for (int h = 0; h < AH35_H; ++h)
        {
            ah35_cm_state total = {0};
            for (unsigned s = 0; s < req->split_count; ++s)
            {
                const ah35_cm_split *sp = &req->splits[s];
                ah35_cm_state partial = {0};
                for (unsigned p = sp->first_page; p < sp->end_page; ++p)
                {
                    const unsigned slot = in->table[b * AH35_LOGICAL_PAGES + p] & 7u;
                    const uint32_t *page = cache + (sp->upt * AH35_LOCAL_PAGES + slot) * AH35_PAGE_WORDS;
                    const unsigned rem = req->history + 1u - p * AH35_PAGE_SLOTS;
                    const unsigned slots = rem < AH35_PAGE_SLOTS ? rem : AH35_PAGE_SLOTS;
                    const ah35_cm_state local = cm_attention_page(q_content[h], q_position[h], page, slots);
                    cm_merge(&partial, &local);
                }
                cm_merge(&total, &partial);
            }
            uint32_t o_lat[AH35_DCKV];
            const uint32_t inv = cm_rcp(total.l);
            for (int c = 0; c < AH35_DCKV; ++c)
                o_lat[c] = cm_mul(total.o[c], inv);
            if (cm_project_vec(o_lat, AH35_DCKV, wuv_q + h * AH35_DV, AH35_H * AH35_DV, AH35_DV,
                               10, heads + h * AH35_DV, &bounds[2]) != 0)
                return -1;
        }
        if (cm_project_vec(heads, AH35_H * AH35_DV, wo_q, AH35_D, AH35_D, 6,
                           y_out + b * AH35_D, &bounds[7]) != 0)
            return -1;
    }

    if (int32_bounds)
        memcpy(int32_bounds, bounds, sizeof(bounds));
    return 0;
}
