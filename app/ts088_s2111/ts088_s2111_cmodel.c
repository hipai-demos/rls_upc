/* ts088_s2111 硬件位精确数值模型（调用 app/c_model cbb_alul_ops_r0p4 原语，FP32 除数 1.9f = 0x3ff33333）。 */
#include "alu_model.h"

void ts088_s2111_fp32_cmodel(uint32_t *aa, int m) {
    const uint32_t fp_1p9 = 0x3ff33333u; /* (float)1.9f */
    for (int j = 1; j < m; ++j) {
        for (int i = 1; i < m; ++i) {
            uint32_t sum = alu_fadd(aa[j * m + (i - 1)], aa[(j - 1) * m + i], ALU_RM_RNE).y;
            aa[j * m + i] = alu_fdiv(sum, fp_1p9, ALU_RM_RNE).y;
        }
    }
}
