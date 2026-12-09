/* AH35 FlashMLA Decode：标准 FP32 算法参考（Paged KV、Split-KV 与两级 online softmax）。
 * 确定性位级数值模型与详细自测见同目录 ah35_flashmla_decode_cmodel.c。
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum
{
    AH35_D = 64, AH35_DCQ = 24, AH35_DCKV = 16,
    AH35_HEADS = 4, AH35_DH = 16, AH35_DR = 8, AH35_DV = 12,
    AH35_UPTS = 4, AH35_MAX_BATCH = 4, AH35_PAGE_SIZE = 8,
    AH35_LOCAL_PAGES = 6, AH35_MAX_SLOTS = 129,
    AH35_LOGICAL_PAGES = (AH35_MAX_SLOTS + AH35_PAGE_SIZE - 1) / AH35_PAGE_SIZE
};

static const float ah35_norm_eps = 1e-6f;

typedef struct
{
    unsigned upt, first_page, end_page; /* 页区间左闭右开，数组次序即归约次序。 */
} flashmla_split;

typedef struct
{
    unsigned kv_len, split_count;
    flashmla_split splits[AH35_UPTS];
} flashmla_request;

typedef struct
{
    unsigned batch, kv_capacity; /* 对照用逻辑容量，物理页只承载有效前缀。 */
    flashmla_request requests[AH35_MAX_BATCH];
} flashmla_profile;

static const flashmla_profile ah35_profiles[] = {
    {4, 32, {{31, 1, {{0, 0, 4}}}, {31, 1, {{1, 0, 4}}},
             {31, 1, {{2, 0, 4}}}, {31, 1, {{3, 0, 4}}}}},
    {1, 129, {{128, 4, {{0, 0, 4}, {1, 4, 8}, {2, 8, 12}, {3, 12, 17}}}}},
    {4, 128, {{96, 4, {{1, 0, 3}, {2, 3, 6}, {3, 6, 8}, {0, 8, 13}}},
              {10, 1, {{1, 0, 2}}}, {10, 1, {{2, 0, 2}}}, {10, 1, {{3, 0, 2}}}}}
};

typedef struct
{
    const float *Wdkv;     /* [D,Dckv] */
    const float *Wuk;      /* [Dckv,H*Dh] */
    const float *Wuv;      /* [Dckv,H*Dv] */
    const float *Wdq;      /* [D,Dcq] */
    const float *Wuq;      /* [Dcq,H*Dh] */
    const float *Wqr;      /* [Dcq,H*Dr] */
    const float *Wkr;      /* [D,Dr] */
    const float *Wo;       /* [H*Dv,D] */
    const float *q_gamma;  /* [Dcq] */
    const float *kv_gamma; /* [Dckv] */
} flashmla_weights;

typedef struct
{
    float ckv[AH35_PAGE_SIZE][AH35_DCKV];
    float kr[AH35_PAGE_SIZE][AH35_DR];
} flashmla_page;

typedef struct
{
    flashmla_page page[AH35_UPTS][AH35_LOCAL_PAGES];
} flashmla_cache;

typedef struct
{
    /* entry[b][p] = (UPT << 3) | local_page。六个本地页槽可任意排列。 */
    uint32_t entry[AH35_MAX_BATCH][AH35_LOGICAL_PAGES];
} flashmla_page_table;

typedef struct
{
    float content[AH35_HEADS][AH35_DCKV];
    float position[AH35_HEADS][AH35_DR];
} flashmla_query;

typedef struct
{
    float m, l, o[AH35_DCKV];
} flashmla_state;

static void ah35_gemv(unsigned K, unsigned N, const float *x, const float *weights, float *y)
{
    for (unsigned n = 0; n < N; ++n)
    {
        float sum = 0.0f;
        for (unsigned k = 0; k < K; ++k)
            sum += x[k] * weights[k * N + n];
        y[n] = sum;
    }
}

static void ah35_rmsnorm(float *x, const float *gamma, unsigned count)
{
    float sum = 0.0f;
    for (unsigned c = 0; c < count; ++c)
        sum += x[c] * x[c];
    const float inv = 1.0f / sqrtf(sum / (float)count + ah35_norm_eps);
    for (unsigned c = 0; c < count; ++c)
        x[c] = (x[c] * inv) * gamma[c];
}

static void ah35_rope(float *x, const float *cosv, const float *sinv)
{
    for (unsigned p = 0; p < AH35_DR / 2; ++p)
    {
        const float a = x[2 * p];
        const float b = x[2 * p + 1];
        x[2 * p] = a * cosv[p] - b * sinv[p];
        x[2 * p + 1] = b * cosv[p] + a * sinv[p];
    }
}

static void ah35_prepare(const float *x, const flashmla_weights *w, const float *cosv,
                         const float *sinv, float *ckv_new, float *kr_new, flashmla_query *q)
{
    float cq[AH35_DCQ], qc[AH35_HEADS * AH35_DH], qr[AH35_HEADS * AH35_DR];
    ah35_gemv(AH35_D, AH35_DCKV, x, w->Wdkv, ckv_new);
    ah35_rmsnorm(ckv_new, w->kv_gamma, AH35_DCKV);
    ah35_gemv(AH35_D, AH35_DR, x, w->Wkr, kr_new);
    ah35_rope(kr_new, cosv, sinv);
    ah35_gemv(AH35_D, AH35_DCQ, x, w->Wdq, cq);
    ah35_rmsnorm(cq, w->q_gamma, AH35_DCQ);
    ah35_gemv(AH35_DCQ, AH35_HEADS * AH35_DH, cq, w->Wuq, qc);
    ah35_gemv(AH35_DCQ, AH35_HEADS * AH35_DR, cq, w->Wqr, qr);

    for (unsigned h = 0; h < AH35_HEADS; ++h)
    {
        memcpy(q->position[h], qr + h * AH35_DR, sizeof(q->position[h]));
        ah35_rope(q->position[h], cosv, sinv);
        for (unsigned c = 0; c < AH35_DCKV; ++c)
        {
            float sum = 0.0f;
            for (unsigned d = 0; d < AH35_DH; ++d)
                sum += qc[h * AH35_DH + d] * w->Wuk[c * AH35_HEADS * AH35_DH + h * AH35_DH + d];
            q->content[h][c] = sum;
        }
    }
}

static float ah35_score(const flashmla_query *q, unsigned h, const float *ckv,
                        const float *kr, float scale)
{
    float content = 0.0f, position = 0.0f;
    for (unsigned c = 0; c < AH35_DCKV; ++c)
        content += q->content[h][c] * ckv[c];
    for (unsigned d = 0; d < AH35_DR; ++d)
        position += q->position[h][d] * kr[d];
    return (content + position) * scale;
}

static flashmla_state ah35_attention_page(const flashmla_query *q, unsigned h,
                                          const flashmla_page *page, unsigned slots, float scale)
{
    float scores[AH35_PAGE_SIZE];
    flashmla_state state = {0};
    for (unsigned j = 0; j < slots; ++j)
    {
        scores[j] = ah35_score(q, h, page->ckv[j], page->kr[j], scale);
        if (j == 0 || scores[j] > state.m)
            state.m = scores[j];
    }
    for (unsigned j = 0; j < slots; ++j)
    {
        const float e = expf(scores[j] - state.m);
        state.l += e;
        for (unsigned c = 0; c < AH35_DCKV; ++c)
            state.o[c] += e * page->ckv[j][c];
    }
    return state;
}

/* 用在页->分片和分片->请求两个层级。零 l 只表示尚未取得第一项。 */
static void ah35_merge(flashmla_state *left, const flashmla_state *right)
{
    if (left->l == 0.0f)
    {
        *left = *right;
        return;
    }

    float a = 1.0f, b = 1.0f;
    if (right->m > left->m)
    {
        a = expf(left->m - right->m);
        left->m = right->m;
    }
    else
    {
        b = expf(right->m - left->m);
    }

    left->l = (a * left->l) + (b * right->l);
    for (unsigned c = 0; c < AH35_DCKV; ++c)
        left->o[c] = (a * left->o[c]) + (b * right->o[c]);
}

static void ah35_project_output(const flashmla_weights *w, const float *o_lat, float *y)
{
    float heads[AH35_HEADS * AH35_DV];
    for (unsigned h = 0; h < AH35_HEADS; ++h)
    {
        for (unsigned v = 0; v < AH35_DV; ++v)
        {
            float sum = 0.0f;
            for (unsigned c = 0; c < AH35_DCKV; ++c)
                sum += o_lat[h * AH35_DCKV + c] * w->Wuv[c * AH35_HEADS * AH35_DV + h * AH35_DV + v];
            heads[h * AH35_DV + v] = sum;
        }
    }
    ah35_gemv(AH35_HEADS * AH35_DV, AH35_D, heads, w->Wo, y);
}

static int ah35_page_table_valid(const flashmla_profile *profile, const flashmla_page_table *table)
{
    unsigned used[AH35_UPTS] = {0};
    for (unsigned b = 0; b < profile->batch; ++b)
    {
        const flashmla_request *request = &profile->requests[b];
        for (unsigned s = 0; s < request->split_count; ++s)
        {
            const flashmla_split *split = &request->splits[s];
            for (unsigned p = split->first_page; p < split->end_page; ++p)
            {
                const uint32_t entry = table->entry[b][p];
                const unsigned slot = entry & 7;
                if ((entry >> 3) != split->upt || slot >= AH35_LOCAL_PAGES ||
                    (used[split->upt] & (1U << slot)))
                    return 0;
                used[split->upt] |= 1U << slot;
            }
        }
    }
    return 1;
}

/* profile_id 取 1..3。X/Y 为 [B,D]，cosv/sinv 为 [B,Dr/2]。
 * 缓冲区由调用方提供且互不重叠。参数、空指针或页表项非法时返回 -1，保持 KV 与 Y。
 */
int flashmla_decode_fp32(unsigned profile_id, const float *X, const flashmla_weights *w,
                         const float *cosv, const float *sinv, const flashmla_page_table *table,
                         flashmla_cache *cache, float *Y)
{
    if (profile_id == 0 || profile_id > sizeof(ah35_profiles) / sizeof(ah35_profiles[0]) ||
        !X || !w || !cosv || !sinv || !table || !cache || !Y ||
        !w->Wdkv || !w->Wuk || !w->Wuv || !w->Wdq || !w->Wuq || !w->Wqr ||
        !w->Wkr || !w->Wo || !w->q_gamma || !w->kv_gamma)
        return -1;

    const flashmla_profile *profile = &ah35_profiles[profile_id - 1];
    if (!ah35_page_table_valid(profile, table))
        return -1;

    const float scale = 1.0f / sqrtf((float)(AH35_DH + AH35_DR));
    for (unsigned b = 0; b < profile->batch; ++b)
    {
        const flashmla_request *request = &profile->requests[b];
        const unsigned last = request->kv_len;
        const uint32_t entry = table->entry[b][last / AH35_PAGE_SIZE];
        const unsigned offset = last % AH35_PAGE_SIZE;
        flashmla_page *append_page = &cache->page[entry >> 3][entry & 7];
        flashmla_query q;
        ah35_prepare(X + b * AH35_D, w, cosv + b * (AH35_DR / 2), sinv + b * (AH35_DR / 2),
                     append_page->ckv[offset], append_page->kr[offset], &q);

        flashmla_state partials[AH35_UPTS][AH35_HEADS] = {0};
        for (unsigned s = 0; s < request->split_count; ++s)
        {
            const flashmla_split *split = &request->splits[s];
            for (unsigned p = split->first_page; p < split->end_page; ++p)
            {
                const flashmla_page *page = &cache->page[split->upt][table->entry[b][p] & 7];
                const unsigned slots = p == last / AH35_PAGE_SIZE ? offset + 1 : AH35_PAGE_SIZE;
                for (unsigned h = 0; h < AH35_HEADS; ++h)
                {
                    const flashmla_state local = ah35_attention_page(&q, h, page, slots, scale);
                    ah35_merge(&partials[s][h], &local);
                }
            }
        }

        float o_lat[AH35_HEADS * AH35_DCKV];
        for (unsigned h = 0; h < AH35_HEADS; ++h)
        {
            flashmla_state total = {0};
            for (unsigned s = 0; s < request->split_count; ++s)
                ah35_merge(&total, &partials[s][h]);
            for (unsigned c = 0; c < AH35_DCKV; ++c)
                o_lat[h * AH35_DCKV + c] = total.o[c] / total.l;
        }
        ah35_project_output(w, o_lat, Y + b * AH35_D);
    }
    return 0;
}

#if !defined(AIHOT_NO_MAIN) && !defined(CASE_NO_MAIN) && !defined(L1_REFERENCE_ONLY)

typedef struct
{
    float x[AH35_MAX_BATCH * AH35_D];
    float cosv[AH35_MAX_BATCH * AH35_DR / 2], sinv[AH35_MAX_BATCH * AH35_DR / 2];
    float wdkv[AH35_D * AH35_DCKV], wuk[AH35_DCKV * AH35_HEADS * AH35_DH];
    float wuv[AH35_DCKV * AH35_HEADS * AH35_DV], wdq[AH35_D * AH35_DCQ];
    float wuq[AH35_DCQ * AH35_HEADS * AH35_DH], wqr[AH35_DCQ * AH35_HEADS * AH35_DR];
    float wkr[AH35_D * AH35_DR], wo[AH35_HEADS * AH35_DV * AH35_D];
    float q_gamma[AH35_DCQ], kv_gamma[AH35_DCKV];
    float ckv[AH35_MAX_BATCH][AH35_MAX_SLOTS][AH35_DCKV];
    float kr[AH35_MAX_BATCH][AH35_MAX_SLOTS][AH35_DR];
    flashmla_weights weights;
    flashmla_page_table table;
    flashmla_cache cache;
} flashmla_fixture;

static uint32_t ah35_random(uint32_t *seed)
{
    uint32_t word = *seed;
    word ^= word << 13;
    word ^= word >> 17;
    word ^= word << 5;
    *seed = word;
    return word;
}

static void ah35_fill(float *out, size_t count, unsigned period, float scale, uint32_t *seed)
{
    for (size_t i = 0; i < count; ++i)
    {
        if (seed)
            out[i] = ((int)(ah35_random(seed) & 1023) - 512) * (scale / 64.0f);
        else
            out[i] = ((int)(i % period) - (int)(period / 2)) * scale;
    }
}

static void ah35_make_fixture(flashmla_fixture *f, unsigned profile_id, unsigned random_input)
{
    const flashmla_profile *profile = &ah35_profiles[profile_id - 1];
    const unsigned stride = profile->kv_capacity;
    uint32_t seed = UINT32_C(0x45b98f7d) ^ profile_id;
    uint32_t *rng = random_input ? &seed : NULL;
    ah35_fill(f->x, sizeof(f->x) / sizeof(f->x[0]), 17, 0.0625f, rng);
    ah35_fill(f->wdkv, sizeof(f->wdkv) / sizeof(f->wdkv[0]), 7, 0.03125f, rng);
    ah35_fill(f->wdq, sizeof(f->wdq) / sizeof(f->wdq[0]), 11, 0.03125f, rng);
    ah35_fill(f->wuk, sizeof(f->wuk) / sizeof(f->wuk[0]), 5, 0.03125f, rng);
    ah35_fill(f->wuv, sizeof(f->wuv) / sizeof(f->wuv[0]), 7, 0.03125f, rng);
    ah35_fill(f->wuq, sizeof(f->wuq) / sizeof(f->wuq[0]), 11, 0.03125f, rng);
    ah35_fill(f->wqr, sizeof(f->wqr) / sizeof(f->wqr[0]), 13, 0.03125f, rng);
    ah35_fill(f->wkr, sizeof(f->wkr) / sizeof(f->wkr[0]), 9, 0.03125f, rng);
    ah35_fill(f->wo, sizeof(f->wo) / sizeof(f->wo[0]), 7, 0.03125f, rng);
    for (unsigned i = 0; i < AH35_DCQ; ++i)
        f->q_gamma[i] = 1.0f + (i % 3) * 0.125f;
    for (unsigned i = 0; i < AH35_DCKV; ++i)
        f->kv_gamma[i] = 1.0f + (i % 5) * 0.0625f;
    f->weights = (flashmla_weights){f->wdkv, f->wuk, f->wuv, f->wdq, f->wuq, f->wqr,
                                    f->wkr, f->wo, f->q_gamma, f->kv_gamma};

    memset(&f->table, 0xff, sizeof(f->table));
    for (unsigned u = 0; u < AH35_UPTS; ++u)
    {
        for (unsigned slot = 0; slot < AH35_LOCAL_PAGES; ++slot)
        {
            flashmla_page *page = &f->cache.page[u][slot];
            for (unsigned j = 0; j < AH35_PAGE_SIZE; ++j)
            {
                const float tag = -16.0f - (float)(u * AH35_LOCAL_PAGES + slot) - j * 0.0625f;
                for (unsigned c = 0; c < AH35_DCKV; ++c)
                    page->ckv[j][c] = tag;
                for (unsigned d = 0; d < AH35_DR; ++d)
                    page->kr[j][d] = tag - 0.03125f;
            }
        }
    }

    const unsigned perm[AH35_LOCAL_PAGES] = {5, 2, 4, 0, 3, 1};
    unsigned next[AH35_UPTS] = {0};
    for (unsigned b = 0; b < profile->batch; ++b)
    {
        const flashmla_request *request = &profile->requests[b];
        for (unsigned p = 0; p < AH35_DR / 2; ++p)
        {
            const float angle = (float)(request->kv_len + b) * powf(10000.0f, -(float)(2 * p) / AH35_DR);
            f->cosv[b * (AH35_DR / 2) + p] = cosf(angle);
            f->sinv[b * (AH35_DR / 2) + p] = sinf(angle);
        }
        for (unsigned s = 0; s < request->split_count; ++s)
        {
            const flashmla_split *split = &request->splits[s];
            for (unsigned p = split->first_page; p < split->end_page; ++p)
                f->table.entry[b][p] = (split->upt << 3) | perm[next[split->upt]++];
        }
        for (unsigned n = 0; n <= request->kv_len; ++n)
        {
            for (unsigned c = 0; c < AH35_DCKV; ++c)
            {
                const unsigned i = (b * stride + n) * AH35_DCKV + c;
                f->ckv[b][n][c] = rng ? ((int)(ah35_random(rng) & 1023) - 512) / 512.0f
                                      : ((int)((i * 3 + 1) % 13) - 6) * 0.0625f;
            }
            for (unsigned d = 0; d < AH35_DR; ++d)
            {
                const unsigned i = (b * stride + n) * AH35_DR + d;
                f->kr[b][n][d] = rng ? ((int)(ah35_random(rng) & 1023) - 512) / 512.0f
                                     : ((int)((i * 5 + 2) % 11) - 5) * 0.0625f;
            }
            const uint32_t entry = f->table.entry[b][n / AH35_PAGE_SIZE];
            flashmla_page *page = &f->cache.page[entry >> 3][entry & 7];
            memcpy(page->ckv[n % AH35_PAGE_SIZE], f->ckv[b][n], sizeof(page->ckv[0]));
            memcpy(page->kr[n % AH35_PAGE_SIZE], f->kr[b][n], sizeof(page->kr[0]));
        }
    }
}

int main(int argc, char **argv)
{
    unsigned profile_id = 1;
    if (argc != 1)
    {
        if (argc != 3 || strcmp(argv[1], "--profile") != 0 ||
            argv[2][0] < '1' || argv[2][0] > '3' || argv[2][1] != '\0')
        {
            fprintf(stderr, "Usage: %s [--profile {1|2|3}] (default: 1)\n", argv[0]);
            return 2;
        }
        profile_id = (unsigned)(argv[2][0] - '0');
    }

    flashmla_fixture f;
    ah35_make_fixture(&f, profile_id, 0);
    float y[AH35_MAX_BATCH * AH35_D] = {0};
    if (flashmla_decode_fp32(profile_id, f.x, &f.weights, f.cosv, f.sinv, &f.table, &f.cache, y) != 0)
        return 1;
    printf("flashmla_decode_fp32: profile=%u B=%u D=%u H=%u y[0]=%.9g\n",
           profile_id, ah35_profiles[profile_id - 1].batch, AH35_D, AH35_HEADS, y[0]);
    return 0;
}

#endif
