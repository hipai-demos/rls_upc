/* ah06_argmax：FP32原语数值模型，输入输出字为binary32位型。
 * 原语库位置由构建参数提供；本文件自含所需位型辅助。
 */
#include <stdint.h>
#include "alu_model.h"

typedef uint32_t cm_f32;
/* 软件组合错误状态；不表示硬件FPU粘滞标志。 */
static _Thread_local uint32_t cm_error;
enum { CM_OK=0, CM_CONVERSION_INVALID=1, CM_ARGUMENT_DOMAIN=2 };
#ifdef AIHOT_CMODEL_FMA
#define CM_BASE_PROFILE "fp32-rne/scalar-ffma/native-sfu"
#else
#define CM_BASE_PROFILE "fp32-rne/scalar-fmul-fadd/native-sfu"
#endif
#define CM_PROFILE CM_BASE_PROFILE

static inline cm_f32 cm_abs(cm_f32 a) { return a & UINT32_C(0x7fffffff); }
static inline int cm_nan(cm_f32 a) { return cm_abs(a) > UINT32_C(0x7f800000); }
static inline int cm_lt(cm_f32 a, cm_f32 b) {
    if (cm_nan(a) || cm_nan(b) || ((cm_abs(a) | cm_abs(b)) == 0)) return 0;
    if ((a ^ b) >> 31) return (int)(a >> 31);
    return (a >> 31) ? a > b : a < b;
}
static inline int cm_gt(cm_f32 a, cm_f32 b) { return cm_lt(b, a); }

void argmax_fp32_cmodel(const cm_f32 *in,int *idx,int rows,int cols) {
    cm_error=0;
    for(int r=0;r<rows;++r){
        int best=0;cm_f32 mv=in[r*cols];
        for(int c=1;c<cols;++c)if(cm_gt(in[r*cols+c],mv)){mv=in[r*cols+c];best=c;}
        idx[r]=best;
    }
}

uint32_t ah06_argmax_cmodel_status(void) { return cm_error; }
const char *ah06_argmax_cmodel_profile(void) { return CM_PROFILE; }
