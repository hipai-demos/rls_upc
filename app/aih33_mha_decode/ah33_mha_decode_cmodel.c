/* ah33_mha_decode：FP32原语数值模型；字存放binary32位型。
 * 矩阵与归约使用标量顺序MAC；默认乘加分开舍入，不代表TPU内部路径。
 */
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
static inline cm_f32 cm_mac(cm_f32 a, cm_f32 b, cm_f32 acc) {
#ifdef AIHOT_CMODEL_FMA
    return alu_ffma(a, b, acc, ALU_RM_RNE).y;
#else
    return cm_add(acc, cm_mul(a, b));
#endif
}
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

void mha_decode_fp32_cmodel(const cm_f32 *x,const cm_f32 *wq,const cm_f32 *wk,const cm_f32 *wv,const cm_f32 *wo,cm_f32 *k_cache,cm_f32 *v_cache,cm_f32 *y,int d_model,int num_heads,int kv_max,int kv_len,cm_f32 score_scale){
    cm_error=0;int hd=d_model/num_heads,total=kv_len+1;cm_f32 q[d_model],attn[d_model],s[total];
    for(int j=0;j<d_model;++j){
        cm_f32 aq=0,ak=0,av=0;
        for(int i=0;i<d_model;++i){aq=cm_mac(x[i],wq[i*d_model+j],aq);ak=cm_mac(x[i],wk[i*d_model+j],ak);av=cm_mac(x[i],wv[i*d_model+j],av);}
        int ci=((j/hd)*kv_max+kv_len)*hd+j%hd;q[j]=aq;k_cache[ci]=ak;v_cache[ci]=av;
    }
    for(int h=0;h<num_heads;++h){
        cm_f32 mx=CM_NEG_INF,sum=0;
        for(int n=0;n<total;++n){cm_f32 dot=0;for(int d=0;d<hd;++d)dot=cm_mac(q[h*hd+d],k_cache[(h*kv_max+n)*hd+d],dot);s[n]=cm_mul(dot,score_scale);mx=cm_max(mx,s[n]);}
        for(int n=0;n<total;++n){s[n]=cm_exp(cm_sub(s[n],mx));sum=cm_add(sum,s[n]);}
        for(int n=0;n<total;++n)s[n]=cm_div(s[n],sum);
        for(int d=0;d<hd;++d){cm_f32 acc=0;for(int n=0;n<total;++n)acc=cm_mac(s[n],v_cache[(h*kv_max+n)*hd+d],acc);attn[h*hd+d]=acc;}
    }
    for(int j=0;j<d_model;++j){cm_f32 acc=0;for(int i=0;i<d_model;++i)acc=cm_mac(attn[i],wo[i*d_model+j],acc);y[j]=acc;}
}

uint32_t ah33_mha_decode_cmodel_status(void) { return cm_error; }
const char *ah33_mha_decode_cmodel_profile(void) { return CM_PROFILE; }
