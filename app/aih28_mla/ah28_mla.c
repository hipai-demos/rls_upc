#include <stdint.h>
#include <stdio.h>

/* 整数 MLA，不是 float 低秩注意力。
 * 五次投影都是 uint32 乘加的低 32 位。
 * QK 再逻辑右移 scale_shift，不是 1/sqrt(Dh)。ALU_FRSQRS / ALU_FDIVS 齐了再改回。
 * softmax 与 ah18 相同：gap 移位权重，再按 sum 的高位右移。ALU_FEXPS / ALU_DIV 齐了再改回。
 * 自测：B=1,S=2,D=4,Dc=2,H=1,scale_shift=1。输出前两维与 ah25 的 O 相同，后两维是 0。
 */
static int32_t w_shift(int32_t gap)
{
    if (gap <= 0)
        return (int32_t)(1u << 16);
    if (gap >= 16)
        return 0;
    return (int32_t)((1u << 16) >> gap);
}

static int norm_shift(int32_t sum)
{
    uint32_t v;
    int s;

    if (sum <= 1)
        return 0;
    v = (uint32_t)sum;
    s = 0;
    while (v > 1) {
        v >>= 1;
        s++;
    }
    if (s <= 16)
        return 0;
    return s - 16;
}

static void gemm_i(int m, int n, int k, const int32_t *a, int lda, const int32_t *b, int ldb,
                   int32_t *c, int ldc)
{
    int i, j, t;
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            uint32_t acc = 0;
            for (t = 0; t < k; t++)
                acc += (uint32_t)a[i * lda + t] * (uint32_t)b[t * ldb + j];
            c[i * ldc + j] = (int32_t)acc;
        }
    }
}

static int32_t qkv_at(const int32_t *m, int d, int hi, int dh, int tok, int di)
{
    return m[tok * d + hi * dh + di];
}

static void attn_head(const int32_t *q, const int32_t *k, const int32_t *v, int32_t *o,
                      int s, int dh, int d, int hi, int scale_shift)
{
    int i, j, di, sh;
    int32_t scores[8];
    int32_t prob[8];
    int32_t mx, sum, acc;
    uint32_t dot;

    for (i = 0; i < s; i++) {
        mx = 0;
        for (j = 0; j < s; j++) {
            dot = 0;
            for (di = 0; di < dh; di++)
                dot += (uint32_t)qkv_at(q, d, hi, dh, i, di) * (uint32_t)qkv_at(k, d, hi, dh, j, di);
            scores[j] = (int32_t)(dot >> scale_shift);
            if (j == 0 || scores[j] > mx)
                mx = scores[j];
        }
        sum = 0;
        for (j = 0; j < s; j++) {
            prob[j] = w_shift(mx - scores[j]);
            sum += prob[j];
        }
        sh = norm_shift(sum);
        for (j = 0; j < s; j++)
            prob[j] = prob[j] >> sh;
        for (di = 0; di < dh; di++) {
            acc = 0;
            for (j = 0; j < s; j++)
                acc += prob[j] * qkv_at(v, d, hi, dh, j, di);
            o[i * d + hi * dh + di] = acc;
        }
    }
}

int mla_i32(const int32_t *x, const int32_t *wdkv, const int32_t *wuk, const int32_t *wuv,
            const int32_t *wdq, const int32_t *wuq, int32_t *o, int s, int d, int dc, int h,
            int scale_shift)
{
    int32_t ckv[32];
    int32_t cq[32];
    int32_t kk[64];
    int32_t vv[64];
    int32_t qq[64];
    int hi, dh;

    if (s > 8 || d > 8 || dc > 8 || h < 1 || (d % h) != 0)
        return 2;
    if (s * dc > 32 || s * d > 64)
        return 2;
    dh = d / h;
    gemm_i(s, dc, d, x, d, wdkv, dc, ckv, dc);
    gemm_i(s, d, dc, ckv, dc, wuk, d, kk, d);
    gemm_i(s, d, dc, ckv, dc, wuv, d, vv, d);
    gemm_i(s, dc, d, x, d, wdq, dc, cq, dc);
    gemm_i(s, d, dc, cq, dc, wuq, d, qq, d);
    for (hi = 0; hi < h; hi++)
        attn_head(qq, kk, vv, o, s, dh, d, hi, scale_shift);
    return 0;
}

int main(void)
{
    int32_t x[8] = {1, 0, 0, 0, 0, 1, 0, 0};
    int32_t wdkv[8] = {1, 0, 0, 1, 0, 0, 0, 0};
    int32_t wuk[8] = {4, 0, 0, 0, 0, 2, 0, 0};
    int32_t wuv[8] = {1, 2, 0, 0, 3, 4, 0, 0};
    int32_t wdq[8] = {1, 0, 0, 1, 0, 0, 0, 0};
    int32_t wuq[8] = {4, 0, 0, 0, 0, 4, 0, 0};
    int32_t expect[8] = {66304, 132096, 0, 0, 200704, 270336, 0, 0};
    int32_t o[8];
    int i;
    int rc = mla_i32(x, wdkv, wuk, wuv, wdq, wuq, o, 2, 4, 2, 1, 1);

    if (rc != 0) {
        printf("FAIL ah28_mla rc %d\n", rc);
        return 1;
    }
    for (i = 0; i < 8; i++) {
        if (o[i] != expect[i]) {
            printf("FAIL ah28_mla %d %d\n", i, o[i]);
            return 1;
        }
    }
    printf("PASS ah28_mla\n");
    return 0;
}
