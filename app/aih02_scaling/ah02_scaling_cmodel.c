/* ah02 FP32 缩放；模型根目录由构建参数提供。 */
#include "alu_model.h"

void scaling_fp32_cmodel(const uint32_t *x, uint32_t *y, int n, uint32_t scale) {
  for (int i = 0; i < n; ++i)
    y[i] = alu_fmul(x[i], scale, ALU_RM_RNE).y;
}
