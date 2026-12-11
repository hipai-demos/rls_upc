/* ah07_cumsum：FP32原语数值模型，输入输出字为binary32位型。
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

void cumsum_fp32_cmodel(const cm_f32 *x,cm_f32 *y,int n) {
    cm_error=0;cm_f32 acc=0;
    for(int i=0;i<n;++i){acc=cm_add(acc,x[i]);y[i]=acc;}
}

/* 2026-12-10: MB2 以“块内列优先”存放局部前缀。块末输出同时作为下一块偏移。 */
void cumsum_fp32_cmodel_chunked(const cm_f32 *x, cm_f32 *y, cm_f32 *local, int n) {
    cm_error = CM_OK;
    int length = n >= 16 ? n / 8 : 0;
    cm_f32 offset = 0;

    if (length > 0) {
        for (int block = 0; block < 8; ++block) {
            int base = block * length;
            cm_f32 sum = 0;
            for (int j = 0; j < length; ++j) {
                sum = cm_add(x[base + j], sum);
                local[j * 8 + block] = sum;
                y[base + j] = cm_add(sum, offset);
            }
            offset = y[base + length - 1];
        }
    }
    for (int i = 8 * length; i < n; ++i) {
        offset = cm_add(x[i], offset);
        y[i] = offset;
    }
}

uint32_t ah07_cumsum_cmodel_status(void) { return cm_error; }
const char *ah07_cumsum_cmodel_profile(void) { return CM_PROFILE; }
