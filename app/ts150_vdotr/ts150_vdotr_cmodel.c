/* ts150_vdotr 硬件位精确数值模型（调用 app/c_model cbb_alul_ops_r0p4 原语，匹配 8 路交错 + 8->4->2->1 树形归约）。 */
#include "alu_model.h"

uint32_t ts150_vdotr_fp32_cmodel(const uint32_t *a, const uint32_t *b, int n) {
    uint32_t lanes[8];
    for (int k = 0; k < 8; ++k) {
        uint32_t p = alu_fmul(a[k], b[k], ALU_RM_RNE).y;
        lanes[k] = alu_fadd(p, 0x00000000u, ALU_RM_RNE).y;
    }
    for (int i = 8; i < n; ++i) {
        uint32_t p = alu_fmul(a[i], b[i], ALU_RM_RNE).y;
        lanes[i % 8] = alu_fadd(p, lanes[i % 8], ALU_RM_RNE).y;
    }
    uint32_t t0 = alu_fadd(lanes[0], lanes[1], ALU_RM_RNE).y;
    uint32_t t1 = alu_fadd(lanes[2], lanes[3], ALU_RM_RNE).y;
    uint32_t t2 = alu_fadd(lanes[4], lanes[5], ALU_RM_RNE).y;
    uint32_t t3 = alu_fadd(lanes[6], lanes[7], ALU_RM_RNE).y;
    uint32_t u0 = alu_fadd(t0, t1, ALU_RM_RNE).y;
    uint32_t u1 = alu_fadd(t2, t3, ALU_RM_RNE).y;
    return alu_fadd(u0, u1, ALU_RM_RNE).y;
}
