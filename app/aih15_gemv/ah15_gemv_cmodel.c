/* ah15_gemv：FP32原语数值模型，输入输出字为binary32位型。
 * 原语库位置由构建参数提供；本文件自含所需位型辅助。
 */
#include <stdint.h>
#include "alu_model.h"

typedef uint32_t cm_f32;
/* 软件组合错误状态；不表示硬件FPU粘滞标志。 */
static _Thread_local uint32_t cm_error;
enum { CM_OK=0, CM_CONVERSION_INVALID=1, CM_ARGUMENT_DOMAIN=2 };
/* 2026-12-10: 每行仍按列顺序累加，设备使用单次舍入的 FFMA。 */

void gemv_fp32_cmodel(const cm_f32 *A,const cm_f32 *x,cm_f32 *y,int m,int k) {
    cm_error=0;
    for(int i=0;i<m;++i){
        cm_f32 sum=0;
        for(int j=0;j<k;++j)sum=alu_ffma(A[i*k+j],x[j],sum,ALU_RM_RNE).y;
        y[i]=sum;
    }
}

uint32_t ah15_gemv_cmodel_status(void) { return cm_error; }
const char *ah15_gemv_cmodel_profile(void) { return "fp32-rne/scalar-ffma/native-sfu"; }
