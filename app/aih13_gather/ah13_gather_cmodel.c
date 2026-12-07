/* ah13_gather：FP32原语数值模型，输入输出字为binary32位型。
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



void gather_fp32_cmodel(const cm_f32 *table,const int *idx,cm_f32 *out,int n,int d) {
    cm_error=0;
    for(int i=0;i<n;++i)for(int j=0;j<d;++j)out[i*d+j]=table[idx[i]*d+j];
}

uint32_t ah13_gather_cmodel_status(void) { return cm_error; }
const char *ah13_gather_cmodel_profile(void) { return CM_PROFILE; }
