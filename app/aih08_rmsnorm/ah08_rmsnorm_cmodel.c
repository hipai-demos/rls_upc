/* ah08_rmsnorm：FP32原语数值模型，输入输出字为binary32位型。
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

void rmsnorm_fp32_cmodel(const cm_f32 *x,const cm_f32 *gamma,cm_f32 *y,int rows,int cols,cm_f32 eps) {
    cm_error=0;
    for(int r=0;r<rows;++r){
        cm_f32 ms=0;
        for(int c=0;c<cols;++c)ms=cm_mac(x[r*cols+c],x[r*cols+c],ms);
        ms=cm_div(ms,cm_from_i32(cols));
        cm_f32 inv=cm_div(CM_ONE,cm_sqrt(cm_add(ms,eps)));
        for(int c=0;c<cols;++c)y[r*cols+c]=cm_mul(cm_mul(x[r*cols+c],inv),gamma[c]);
    }
}

uint32_t ah08_rmsnorm_cmodel_status(void) { return cm_error; }
const char *ah08_rmsnorm_cmodel_profile(void) { return CM_PROFILE; }

/* 本轮UPU数值路径：独立平方/加法，原生RSQRT；原sqrt/div模型保留。
 * 修订 2026-11-05：支持当前16列及历史32列，均以精确二进制倒数乘行和。
 */
void rmsnorm_fp32_cmodel_rsqrt(const cm_f32 *x,const cm_f32 *gamma,cm_f32 *y,
                             int rows,int cols,cm_f32 eps) {
    cm_error=0;
    if(cols!=16 && cols!=32){cm_error=CM_ARGUMENT_DOMAIN;return;}
    for(int r=0;r<rows;++r){
        cm_f32 sum=0;
        for(int c=0;c<cols;++c)sum=cm_add(sum,cm_mul(x[r*cols+c],x[r*cols+c]));
        cm_f32 ms=cm_mul(sum,cols==16 ? UINT32_C(0x3d800000) : UINT32_C(0x3d000000));
        cm_f32 inv=alu_sfu_alg(ALU_SFU_RSQRT,cm_add(ms,eps),ALU_RM_RNE).y;
        for(int c=0;c<cols;++c)y[r*cols+c]=cm_mul(cm_mul(x[r*cols+c],inv),gamma[c]);
    }
}

/* 2026-12-10: 行间交错只改变调度，同行仍从 +0 按列顺序执行 FFMA。 */
void rmsnorm_fp32_cmodel_interleaved(const cm_f32 *x, const cm_f32 *gamma, cm_f32 *y,
                                    int rows, int cols, cm_f32 eps) {
    cm_error = CM_OK;
    if (cols != 16) {
        cm_error = CM_ARGUMENT_DOMAIN;
        return;
    }
    for (int r = 0; r < rows; ++r) {
        int first = r * cols;
        cm_f32 sum = 0;
        for (int c = 0; c < cols; ++c) {
            cm_f32 value = x[first + c];
            sum = alu_ffma(value, value, sum, ALU_RM_RNE).y;
        }
        cm_f32 ms_eps = alu_ffma(sum, UINT32_C(0x3d800000), eps, ALU_RM_RNE).y;
        cm_f32 inv = alu_sfu_alg(ALU_SFU_RSQRT, ms_eps, ALU_RM_RNE).y;
        for (int c = 0; c < cols; ++c)
            y[first + c] = cm_mul(cm_mul(x[first + c], inv), gamma[c]);
    }
}
