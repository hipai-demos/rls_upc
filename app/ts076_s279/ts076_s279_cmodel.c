/* ts076_s279 硬件位精确数值模型（调用 app/c_model cbb_alul_ops_r0p4 原语）。 */
#include "alu_model.h"

void ts076_s279_fp32_cmodel(uint32_t *a, uint32_t *b, uint32_t *c,
                            const uint32_t *d, const uint32_t *e, int n) {
    for (int i = 0; i < n; ++i) {
        if (alu_slt_s(0u, a[i]).y != 0u) {
            uint32_t ee = alu_fmul(e[i], e[i], ALU_RM_RNE).y;
            c[i] = alu_fsub(ee, c[i], ALU_RM_RNE).y;
        } else {
            uint32_t dd = alu_fmul(d[i], d[i], ALU_RM_RNE).y;
            b[i] = alu_fsub(dd, b[i], ALU_RM_RNE).y;
            uint32_t diff = alu_fsub(b[i], a[i], ALU_RM_RNE).y;
            if (alu_slt_s(0u, diff).y != 0u) {
                uint32_t de = alu_fmul(d[i], e[i], ALU_RM_RNE).y;
                c[i] = alu_fadd(c[i], de, ALU_RM_RNE).y;
            }
        }
        uint32_t cd = alu_fmul(c[i], d[i], ALU_RM_RNE).y;
        a[i] = alu_fadd(b[i], cd, ALU_RM_RNE).y;
    }
}
