/* ah20_topk：FP32原语数值模型，输入输出字为binary32位型。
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

void topk_fp32_cmodel(const cm_f32 *in,cm_f32 *out_val,int *out_idx,int rows,int cols,int k) {
    cm_error=0;
    for(int r=0;r<rows;++r){
        cm_f32 values[k];int ids[k];
        for(int i=0;i<k;++i){values[i]=0;ids[i]=-1;}
        for(int j=0;j<cols;++j){
            cm_f32 v=in[r*cols+j];
            if(ids[k-1]>=0&&!cm_gt(v,values[k-1]))continue;
            int p=k-1;
            while(p>0&&(ids[p-1]<0||cm_gt(v,values[p-1]))){values[p]=values[p-1];ids[p]=ids[p-1];--p;}
            values[p]=v;ids[p]=j;
        }
        for(int i=0;i<k;++i){out_val[r*k+i]=values[i];out_idx[r*k+i]=ids[i];}
    }
}

uint32_t ah20_topk_cmodel_status(void) { return cm_error; }
const char *ah20_topk_cmodel_profile(void) { return CM_PROFILE; }
