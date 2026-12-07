#include <stdint.h>
#include <stdio.h>

/* 一块整数注意力。exp 和除法用与 ah18 相同的移位，硬件指令齐了再改回。
 * QK：uint32 乘加的低 32 位，再逻辑右移 scale_shift。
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

int flatten_attn_i32(const int32_t *Q, const int32_t *K, const int32_t *V,
                     int32_t *O, int n, int d, int scale_shift)
{
    int i, j, k, sh;
    int32_t S[8];
    int32_t P[8];
    int32_t mx, sum, acc;
    uint32_t dot;

    if (n > 8 || d > 8)
        return 2;
    for (i = 0; i < n; i++) {
        mx = 0;
        for (j = 0; j < n; j++) {
            dot = 0;
            for (k = 0; k < d; k++)
                dot += (uint32_t)Q[i * d + k] * (uint32_t)K[j * d + k];
            S[j] = (int32_t)(dot >> scale_shift);
            if (j == 0 || S[j] > mx)
                mx = S[j];
        }
        sum = 0;
        for (j = 0; j < n; j++) {
            P[j] = w_shift(mx - S[j]);
            sum += P[j];
        }
        sh = norm_shift(sum);
        for (j = 0; j < n; j++)
            P[j] = P[j] >> sh;
        for (k = 0; k < d; k++) {
            acc = 0;
            for (j = 0; j < n; j++)
                acc += P[j] * V[j * d + k];
            O[i * d + k] = acc;
        }
    }
    return 0;
}

int main(void)
{
    int32_t Q[4] = {4, 0, 0, 4};
    int32_t K[4] = {4, 0, 0, 2};
    int32_t V[4] = {1, 2, 3, 4};
    int32_t O[4];
    int rc = flatten_attn_i32(Q, K, V, O, 2, 2, 1);
    if (rc != 0 || O[0] != 66304 || O[1] != 132096 || O[2] != 200704 || O[3] != 270336) {
        printf("FAIL ah25 %d [%d %d %d %d]\n", rc, O[0], O[1], O[2], O[3]);
        return 1;
    }
    printf("PASS ah25_flatten_attn\n");
    return 0;
}
