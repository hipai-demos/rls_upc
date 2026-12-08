#include <stdint.h>
#include <stdio.h>

/* Integer multipass top-k. Contract == _gen_topk.py / ah20 on-chip.
 * x={1,5,3,4,2}, k=2 -> flat TX idx,val,idx,val = 1,5,3,4.
 * Tie keeps earlier index. Pass2 sentinel best_v=0 (all x[i]>0).
 */

static void topk_multipass(const int32_t *x, int n, int k, int32_t *out_idx, int32_t *out_val)
{
    int used[16];
    int p, i;
    for (i = 0; i < n; i++)
        used[i] = 0;

    /* pass 0: seed (0, x[0]), scan rest */
    {
        int32_t best_v = x[0];
        int best_i = 0;
        for (i = 1; i < n; i++) {
            if (x[i] > best_v) {
                best_v = x[i];
                best_i = i;
            }
        }
        out_idx[0] = best_i;
        out_val[0] = best_v;
        used[best_i] = 1;
    }

    /* remaining passes: seed best_v=0, skip used indices */
    for (p = 1; p < k; p++) {
        int32_t best_v = 0;
        int best_i = -1;
        for (i = 0; i < n; i++) {
            if (used[i])
                continue;
            if (x[i] > best_v) {
                best_v = x[i];
                best_i = i;
            }
        }
        out_idx[p] = best_i;
        out_val[p] = best_v;
        if (best_i >= 0)
            used[best_i] = 1;
    }
}

int main(void)
{
    int32_t x[5] = {1, 5, 3, 4, 2};
    int32_t idx[2], val[2];
    int32_t expect_flat[4] = {1, 5, 3, 4};
    int32_t got_flat[4];
    int i;

    topk_multipass(x, 5, 2, idx, val);
    got_flat[0] = idx[0];
    got_flat[1] = val[0];
    got_flat[2] = idx[1];
    got_flat[3] = val[1];

    for (i = 0; i < 4; i++) {
        if (got_flat[i] != expect_flat[i]) {
            printf("FAIL ah20_topk got=%d,%d,%d,%d expect=1,5,3,4\n",
                   got_flat[0], got_flat[1], got_flat[2], got_flat[3]);
            return 1;
        }
    }
    printf("PASS ah20_topk\n");
    return 0;
}
