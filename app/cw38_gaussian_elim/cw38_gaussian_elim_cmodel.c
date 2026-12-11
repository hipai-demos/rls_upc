/* FP32 reference for the fixed 4x4 Gauss-Jordan solver.
 * r0p0: Preserve the clean C pivot rule and expose committed stage snapshots. Codex, 2026/11/27.
 * r1p0: One FP32 reciprocal per pivot row and fused trailing updates. Codex, 2026/12/10.
 * Build with -ffp-contract=off -fno-fast-math and round to nearest, ties to even.
 */
#include <math.h>
#include <string.h>

/* stages[0..*completed) contain the entire logical augmented matrix after each
 * successful step. pivots also records the candidate in a failing step. The
 * caller's x is written only once all four steps succeed.
 */
int gaussian_elim4_model(const float A[4][4], const float b[4], float x[4],
                         float stages[4][4][5], int pivots[4], int *completed)
{
    float state[4][5];
    *completed = 0;
    for (int row = 0; row < 4; ++row) {
        memcpy(state[row], A[row], sizeof A[row]);
        state[row][4] = b[row];
        pivots[row] = -1;
    }

    for (int k = 0; k < 4; ++k) {
        int pivot = k;
        float magnitude = fabsf(state[k][k]);
        for (int row = k + 1; row < 4; ++row) {
            const float candidate = fabsf(state[row][k]);
            if (candidate > magnitude) {
                magnitude = candidate;
                pivot = row;
            }
        }
        pivots[k] = pivot;
        if (magnitude < 1e-8f) {
            return -1;
        }

        /* Read the swapped suffix by remapping source rows. The prefix remains
         * at its original logical row, as in clean C's j=k..4 swap.
         */
        int source_row[4] = {0, 1, 2, 3};
        source_row[k] = pivot;
        source_row[pivot] = k;
        float factor[4];
        for (int row = 0; row < 4; ++row) {
            factor[row] = state[source_row[row]][k];
        }

        float next[4][5];
        memcpy(next, state, sizeof next);
        for (int row = 0; row < 4; ++row) {
            next[row][k] = factor[row];
        }
        const float reciprocal = 1.0f / factor[k];
        for (int col = k + 1; col < 5; ++col) {
            const float normalized = state[pivot][col] * reciprocal;
            next[k][col] = normalized;
            for (int row = 0; row < 4; ++row) {
                if (row == k) {
                    continue;
                }
                next[row][col] = fmaf(-factor[row], normalized, state[source_row[row]][col]);
            }
        }
        memcpy(stages[k], next, sizeof next);
        memcpy(state, next, sizeof state);
        ++*completed;
    }

    for (int row = 0; row < 4; ++row) {
        x[row] = state[row][4];
    }
    return 0;
}
