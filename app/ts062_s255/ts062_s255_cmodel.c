/* ts062_s255 硬件位精确数值模型（调用 app/c_model cbb_alul_ops_r0p4 原语）。 */
#include "alu_model.h"

void ts062_s255_fp32_cmodel(uint32_t *a, const uint32_t *b, int n) {
    const uint32_t fp_c = 0x3eaa7efau; /* (float)0.333 */
    uint32_t x = b[n - 1];
    uint32_t y = b[n - 2];
    for (int i = 0; i < n; ++i) {
        uint32_t s1 = alu_fadd(b[i], x, ALU_RM_RNE).y;
        uint32_t s2 = alu_fadd(s1, y, ALU_RM_RNE).y;
        a[i] = alu_fmul(s2, fp_c, ALU_RM_RNE).y;
        y = x;
        x = b[i];
    }
}
