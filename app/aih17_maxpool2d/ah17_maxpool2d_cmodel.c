/* ah17_maxpool2d：FP32原语数值模型，输入输出字为binary32位型。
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

void maxpool2d_fp32_cmodel(const cm_f32 *in,cm_f32 *out,int n,int c,int h,int w,int kh,int kw,int sh,int sw) {
    cm_error=0;int H=(h-kh)/sh+1,W=(w-kw)/sw+1;
    for(int ni=0;ni<n;++ni)for(int ci=0;ci<c;++ci)for(int oh=0;oh<H;++oh)for(int ow=0;ow<W;++ow){
        cm_f32 mv=in[((ni*c+ci)*h+oh*sh)*w+ow*sw];
        for(int i=0;i<kh;++i)for(int j=0;j<kw;++j){
            cm_f32 value=in[((ni*c+ci)*h+oh*sh+i)*w+ow*sw+j];
            if(cm_gt(value,mv))mv=value;
        }
        out[((ni*c+ci)*H+oh)*W+ow]=mv;
    }
}

uint32_t ah17_maxpool2d_cmodel_status(void) { return cm_error; }
const char *ah17_maxpool2d_cmodel_profile(void) { return CM_PROFILE; }
