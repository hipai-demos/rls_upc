/* ah03_ew_silu：FP32原语数值模型，输入输出字为binary32位型。
 * 原语库位置由构建参数提供；本文件自含所需位型辅助。
 */
#include <stdint.h>
#include "alu_model.h"

typedef uint32_t cm_f32;
/* 软件组合错误状态；不表示硬件FPU粘滞标志。 */
static _Thread_local uint32_t cm_error;
enum { CM_OK=0, CM_CONVERSION_INVALID=1, CM_ARGUMENT_DOMAIN=2 };
#define CM_ZERO UINT32_C(0)
#define CM_ONE UINT32_C(0x3f800000)
#ifdef AIHOT_CMODEL_FMA
#define CM_BASE_PROFILE "fp32-rne/scalar-ffma/native-sfu"
#else
#define CM_BASE_PROFILE "fp32-rne/scalar-fmul-fadd/native-sfu"
#endif
#define CM_PROFILE CM_BASE_PROFILE

static inline cm_f32 cm_add(cm_f32 a, cm_f32 b) { return alu_fadd(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_mul(cm_f32 a, cm_f32 b) { return alu_fmul(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_div(cm_f32 a, cm_f32 b) { return alu_fdiv(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_neg(cm_f32 a) { return a ^ UINT32_C(0x80000000); }
static inline cm_f32 cm_abs(cm_f32 a) { return a & UINT32_C(0x7fffffff); }
static inline int cm_nan(cm_f32 a) { return cm_abs(a) > UINT32_C(0x7f800000); }
static inline int cm_lt(cm_f32 a, cm_f32 b) {
    if (cm_nan(a) || cm_nan(b) || ((cm_abs(a) | cm_abs(b)) == 0)) return 0;
    if ((a ^ b) >> 31) return (int)(a >> 31);
    return (a >> 31) ? a > b : a < b;
}
static inline cm_f32 cm_exp(cm_f32 a) { return alu_sfu_alg(ALU_SFU_EXP, a, ALU_RM_RNE).y; }

void ew_silu_fp32_cmodel(const cm_f32 *x,cm_f32 *y,int n) {
    cm_error=0;
    for(int i=0;i<n;++i){
        cm_f32 e=cm_exp(cm_neg(cm_abs(x[i]))),den=cm_add(CM_ONE,e);
        y[i]=cm_lt(x[i],CM_ZERO)?cm_div(cm_mul(x[i],e),den):cm_div(x[i],den);
    }
}

uint32_t ah03_ew_silu_cmodel_status(void) { return cm_error; }
const char *ah03_ew_silu_cmodel_profile(void) { return CM_PROFILE; }

/* UPU 原生 SFU 部署：与标准 C 分开比较数值误差，保留上面的稳定表达式模型。 */
void ew_silu_fp32_cmodel_sigmoid(const uint32_t *x, uint32_t *y, int n) {
    cm_error=0;
    for (int i=0; i<n; ++i) {
        uint32_t sigmoid=alu_sfu_alg(ALU_SFU_SIGMOID,x[i],ALU_RM_RNE).y;
        y[i]=alu_fmul(x[i],sigmoid,ALU_RM_RNE).y;
    }
}
