/* ts109_s341 硬件位精确数值模型（调用 app/c_model cbb_alul_ops_r0p4 原语）。 */
#include "alu_model.h"

int ts109_s341_fp32_cmodel(uint32_t *a, const uint32_t *b, int n) {
    int j = -1;
    for (int i = 0; i < n; ++i) {
        if (alu_slt_s(0u, b[i]).y != 0u) {
            j++;
            a[j] = b[i];
        }
    }
    return j + 1;
}
