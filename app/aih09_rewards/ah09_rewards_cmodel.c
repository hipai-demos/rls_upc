/* ah09_rewards：FP32原语数值模型，输入输出字为binary32位型。
 * 原语库位置由构建参数提供；本文件自含所需位型辅助。
 */
#include <stdint.h>
#include "alu_model.h"

typedef uint32_t cm_f32;
/* 软件组合错误状态；不表示硬件FPU粘滞标志。 */
static _Thread_local uint32_t cm_error;
enum { CM_OK=0, CM_CONVERSION_INVALID=1, CM_ARGUMENT_DOMAIN=2 };
#define CM_ONE UINT32_C(0x3f800000)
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
static inline cm_f32 cm_sqrt(cm_f32 a) { return alu_sfu_alg(ALU_SFU_SQRT, a, ALU_RM_RNE).y; }
static inline cm_f32 cm_from_u32(uint32_t n) {
    if (!n) return 0;
    uint32_t e = alu_flo(n).y, sig;
    if (e <= 23) sig = alu_shl(n, 23 - e).y;
    else {
        uint32_t shift = e - 23;
        sig = alu_shr_u(n, shift).y;
        uint32_t lost = n & ((UINT32_C(1) << shift) - 1);
        uint32_t half = UINT32_C(1) << (shift - 1);
        if (lost > half || (lost == half && (sig & 1))) ++sig;
        if (sig == UINT32_C(0x1000000)) { sig >>= 1; ++e; }
    }
    return ((e + 127) << 23) | (sig & UINT32_C(0x7fffff));
}
static inline cm_f32 cm_from_i32(int32_t n) {
    uint32_t u = (uint32_t)n, sign = u & UINT32_C(0x80000000);
    return sign | cm_from_u32(sign ? UINT32_C(0) - u : u);
}

void rewards_fp32_cmodel(const cm_f32 *scores,cm_f32 *rewards,int g,cm_f32 eps) {
    cm_error=0;cm_f32 mean=0,var=0,count=cm_from_i32(g);
    for(int i=0;i<g;++i)mean=cm_add(mean,scores[i]);
    mean=cm_div(mean,count);
    for(int i=0;i<g;++i){cm_f32 d=cm_sub(scores[i],mean);var=cm_mac(d,d,var);}
    cm_f32 inv=cm_div(CM_ONE,cm_sqrt(cm_add(cm_div(var,count),eps)));
    for(int i=0;i<g;++i)rewards[i]=cm_mul(cm_sub(scores[i],mean),inv);
}

uint32_t ah09_rewards_cmodel_status(void) { return cm_error; }
const char *ah09_rewards_cmodel_profile(void) { return CM_PROFILE; }

/* 本轮UPU后端：64项、独立FMUL/FADD，原生RSQRT；原sqrt/div模型保留。 */
void rewards_fp32_cmodel_rsqrt(const cm_f32 *scores,cm_f32 *rewards,int g,cm_f32 eps) {
    cm_error=0;
    if(g!=64){cm_error=CM_ARGUMENT_DOMAIN;return;}
    cm_f32 mean=0,var=0;
    for(int i=0;i<g;++i)mean=cm_add(mean,scores[i]);
    mean=cm_mul(mean,UINT32_C(0x3c800000));
    for(int i=0;i<g;++i){cm_f32 d=cm_sub(scores[i],mean);var=cm_add(var,cm_mul(d,d));}
    cm_f32 ve=cm_add(cm_mul(var,UINT32_C(0x3c800000)),eps);
    cm_f32 inv=alu_sfu_alg(ALU_SFU_RSQRT,ve,ALU_RM_RNE).y;
    for(int i=0;i<g;++i)rewards[i]=cm_mul(cm_sub(scores[i],mean),inv);
}

/* 2026-12-10: UPT0 的滚动反馈为七拍。最后七项按槽 1..6、0 退休。 */
static cm_f32 combine_partials(const cm_f32 sum[7]) {
    cm_f32 first = cm_add(cm_add(sum[1], sum[2]), cm_add(sum[3], sum[4]));
    cm_f32 second = cm_add(cm_add(sum[5], sum[6]), sum[0]);
    return cm_add(first, second);
}

void rewards_fp32_cmodel_parallel(const cm_f32 *scores, cm_f32 *rewards, int g, cm_f32 eps) {
    cm_error = CM_OK;
    if (g != 64) {
        cm_error = CM_ARGUMENT_DOMAIN;
        return;
    }

    const cm_f32 inv_count = UINT32_C(0x3c800000);
    cm_f32 sum[7] = {0};
    cm_f32 squares[7] = {0};
    for (int i = 0; i < g; ++i)
        sum[i % 7] = cm_add(sum[i % 7], scores[i]);
    cm_f32 mean = cm_mul(combine_partials(sum), inv_count);
    for (int i = 0; i < g; ++i) {
        cm_f32 d = cm_sub(scores[i], mean);
        squares[i % 7] = alu_ffma(d, d, squares[i % 7], ALU_RM_RNE).y;
    }
    cm_f32 variance_eps = cm_add(cm_mul(combine_partials(squares), inv_count), eps);
    cm_f32 inv = alu_sfu_alg(ALU_SFU_RSQRT, variance_eps, ALU_RM_RNE).y;
    for (int i = 0; i < g; ++i)
        rewards[i] = cm_mul(cm_sub(scores[i], mean), inv);
}
