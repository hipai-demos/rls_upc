/* ts001_s000 硬件位精确数值模型（调用 app/c_model cbb_alul_ops_r0p4 原语）。 */
#include "alu_model.h"

void ts001_s000_fp32_cmodel(uint32_t *a, const uint32_t *b, int n) {
    const uint32_t fp_one = 0x3f800000u;
    for (int i = 0; i < n; ++i) {
        a[i] = alu_fadd(b[i], fp_one, ALU_RM_RNE).y;
    }
}
