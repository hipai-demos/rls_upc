/* ah11_rope：FP32原语数值模型，输入输出字为binary32位型。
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

static inline cm_f32 cm_add(cm_f32 a, cm_f32 b) { return alu_fadd(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_sub(cm_f32 a, cm_f32 b) { return alu_fsub(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_mul(cm_f32 a, cm_f32 b) { return alu_fmul(a, b, ALU_RM_RNE).y; }

void rope_fp32_cmodel(const cm_f32 *x,const cm_f32 *cosv,const cm_f32 *sinv,cm_f32 *y,int n,int d) {
    cm_error=0;int pairs=d/2;
    for(int t=0;t<n;++t)for(int p=0;p<pairs;++p){
        int i=t*d+2*p,j=t*pairs+p;
        y[i]=cm_sub(cm_mul(x[i],cosv[j]),cm_mul(x[i+1],sinv[j]));
        y[i+1]=cm_add(cm_mul(x[i],sinv[j]),cm_mul(x[i+1],cosv[j]));
    }
}

uint32_t ah11_rope_cmodel_status(void) { return cm_error; }
const char *ah11_rope_cmodel_profile(void) { return CM_PROFILE; }
