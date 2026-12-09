/* ah01 算子数值模型。只调用可配置 c_model 的 FP32 原语。 */
#include "alu_model.h"

void ew_add_fp32_cmodel(const uint32_t *a, const uint32_t *b,
                       uint32_t *y, int n) {
  for (int i = 0; i < n; ++i)
    y[i] = alu_fadd(a[i], b[i], ALU_RM_RNE).y;
}
