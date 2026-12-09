/* ah18_safety_softmax：FP32原语数值模型，输入输出字为binary32位型。
 * 原语库位置由构建参数提供；本文件自含所需位型辅助。
 * 修订 2026-12-03，Codex：每行一次 RNE 求逆，按原列序累加，并提供行峰值与分母。
 */
#include <stddef.h>
#include <stdint.h>
#include "alu_model.h"

typedef uint32_t cm_f32;
/* 软件组合错误状态；不表示硬件FPU粘滞标志。 */
static _Thread_local uint32_t cm_error;
enum { CM_OK=0, CM_CONVERSION_INVALID=1, CM_ARGUMENT_DOMAIN=2 };
#define CM_NEG_INF UINT32_C(0xff800000)
#ifdef AIHOT_CMODEL_FMA
#define CM_BASE_PROFILE "fp32-rne/scalar-ffma/native-sfu"
#else
#define CM_BASE_PROFILE "fp32-rne/scalar-fmul-fadd/native-sfu"
#endif
#define CM_PROFILE CM_BASE_PROFILE

static inline cm_f32 cm_add(cm_f32 a, cm_f32 b) { return alu_fadd(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_sub(cm_f32 a, cm_f32 b) { return alu_fsub(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_mul(cm_f32 a, cm_f32 b) { return alu_fmul(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_div(cm_f32 a, cm_f32 b) { return alu_fdiv(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_abs(cm_f32 a) { return a & UINT32_C(0x7fffffff); }
static inline int cm_nan(cm_f32 a) { return cm_abs(a) > UINT32_C(0x7f800000); }
static inline int cm_lt(cm_f32 a, cm_f32 b) {
    if (cm_nan(a) || cm_nan(b) || ((cm_abs(a) | cm_abs(b)) == 0)) return 0;
    if ((a ^ b) >> 31) return (int)(a >> 31);
    return (a >> 31) ? a > b : a < b;
}
static inline cm_f32 cm_max(cm_f32 a, cm_f32 b) {
    if (cm_nan(a)) return cm_nan(b) ? UINT32_C(0x7fc00000) : b;
    if (cm_nan(b)) return a;
    if ((cm_abs(a) | cm_abs(b)) == 0) return a & b;
    return cm_lt(a, b) ? b : a;
}
static inline cm_f32 cm_exp(cm_f32 a) { return alu_sfu_alg(ALU_SFU_EXP, a, ALU_RM_RNE).y; }
#undef CM_PROFILE
#define CM_PROFILE CM_BASE_PROFILE "/max-init=-inf/norm=fdiv-one-fmul"

void safety_softmax_fp32_cmodel_trace(const cm_f32 *in, cm_f32 *out, int rows, int cols,
                                      cm_f32 *maxima, cm_f32 *denominators) {
    cm_error = CM_OK;
    for (int r = 0; r < rows; ++r) {
        const cm_f32 *x = in + r * cols;
        cm_f32 *y = out + r * cols;
        cm_f32 maximum = CM_NEG_INF;
        cm_f32 sum = 0;
        for (int c = 0; c < cols; ++c)
            maximum = cm_max(maximum, x[c]);
        for (int c = 0; c < cols; ++c) {
            y[c] = cm_exp(cm_sub(x[c], maximum));
            sum = cm_add(sum, y[c]);
        }
        if (maxima) maxima[r] = maximum;
        if (denominators) denominators[r] = sum;
        if (cols > 0) {
            cm_f32 inverse = cm_div(UINT32_C(0x3f800000), sum);
            for (int c = 0; c < cols; ++c)
                y[c] = cm_mul(y[c], inverse);
        }
    }
}

void safety_softmax_fp32_cmodel(const cm_f32 *in, cm_f32 *out, int rows, int cols) {
    safety_softmax_fp32_cmodel_trace(in, out, rows, cols, NULL, NULL);
}

uint32_t ah18_safety_softmax_cmodel_status(void) { return cm_error; }
const char *ah18_safety_softmax_cmodel_profile(void) { return CM_PROFILE; }
