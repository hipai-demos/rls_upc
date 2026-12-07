/* ah16_gemm：FP32原语数值模型，输入输出字为binary32位型。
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
static inline cm_f32 cm_mul(cm_f32 a, cm_f32 b) { return alu_fmul(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_mac(cm_f32 a, cm_f32 b, cm_f32 acc) {
#ifdef AIHOT_CMODEL_FMA
    return alu_ffma(a, b, acc, ALU_RM_RNE).y;
#else
    return cm_add(acc, cm_mul(a, b));
#endif
}

void gemm_fp32_cmodel(int M,int N,int K,const cm_f32 *A,const cm_f32 *B,cm_f32 *C) {
    cm_error=0;
    for(int i=0;i<M;++i)for(int j=0;j<N;++j){
        cm_f32 sum=0;
        for(int k=0;k<K;++k)sum=cm_mac(A[i*K+k],B[k*N+j],sum);
        C[i*N+j]=sum;
    }
}

uint32_t ah16_gemm_cmodel_status(void) { return cm_error; }
const char *ah16_gemm_cmodel_profile(void) { return CM_PROFILE; }
