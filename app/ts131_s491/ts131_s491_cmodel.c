/* ts131_s491 硬件位精确数值模型（调用 app/c_model cbb_alul_ops_r0p4 原语）。 */
#include "alu_model.h"

void ts131_s491_fp32_cmodel(uint32_t *a, const uint32_t *b,
                            const uint32_t *c, const uint32_t *d,
                            const int *ip, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t cd = alu_fmul(c[i], d[i], ALU_RM_RNE).y;
        a[ip[i]] = alu_fadd(b[i], cd, ALU_RM_RNE).y;
    }
}
