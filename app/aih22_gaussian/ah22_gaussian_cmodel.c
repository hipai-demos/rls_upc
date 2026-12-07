/* ah22_gaussian：FP32原语数值模型；字存放binary32位型。
 * Gaussian余弦采用明确的CORDIC Q1.15转换路径；默认MAC分开舍入。
 * 修订 2026-11-12：路线B直接以第二次LCG的 s2<<8 作为硬件CORDIC相位。
 */
#include <stdint.h>
#include <string.h>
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

static inline cm_f32 cm_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline cm_f32 cm_sub(cm_f32 a, cm_f32 b) { return alu_fsub(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_mul(cm_f32 a, cm_f32 b) { return alu_fmul(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_div(cm_f32 a, cm_f32 b) { return alu_fdiv(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_neg(cm_f32 a) { return a ^ UINT32_C(0x80000000); }
static inline cm_f32 cm_abs(cm_f32 a) { return a & UINT32_C(0x7fffffff); }
static inline int cm_nan(cm_f32 a) { return cm_abs(a) > UINT32_C(0x7f800000); }
static inline int cm_lt(cm_f32 a, cm_f32 b) {
    if (cm_nan(a) || cm_nan(b) || ((cm_abs(a) | cm_abs(b)) == 0)) return 0;
    if ((a ^ b) >> 31) return (int)(a >> 31);
    return (a >> 31) ? a > b : a < b;
}
static inline int cm_gt(cm_f32 a, cm_f32 b) { return cm_lt(b, a); }
static inline cm_f32 cm_max(cm_f32 a, cm_f32 b) {
    if (cm_nan(a)) return cm_nan(b) ? UINT32_C(0x7fc00000) : b;
    if (cm_nan(b)) return a;
    if ((cm_abs(a) | cm_abs(b)) == 0) return a & b;
    return cm_lt(a, b) ? b : a;
}
static inline cm_f32 cm_log(cm_f32 a) { return alu_sfu_alg(ALU_SFU_LOG, a, ALU_RM_RNE).y; }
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
#undef CM_PROFILE
#define CM_PROFILE CM_BASE_PROFILE "/cos=cordic-q15/direct-lcg-phase-v1"

/* 路线B：32位相位字 -> 原生CORDIC Q1.15 -> FP32。
 * 设备调用已有CORDIC指令；这里调用其独立数值模型，不是UPU软件迭代。
 * 保留整数转换再乘2^-15的参考形式，独立于设备的偏置FSUB转换。
 */
static cm_f32 cos_cordic_q15_phase(uint32_t phase) {
    uint32_t low = alu_cordic_alg(phase).y & UINT32_C(0xffff);
    int32_t cosine = (int32_t)((low & UINT32_C(0x8000)) ? low | UINT32_C(0xffff0000) : low);
    return cm_mul(cm_from_i32(cosine), UINT32_C(0x38000000));
}

static uint32_t lcg(uint32_t *s){*s=*s*1664525u+1013904223u;return *s;}
static cm_f32 uniform01(uint32_t *s){return cm_div(cm_from_u32(lcg(s)&0xffffffu),cm_bits(16777216.f));}
void gaussian_fp32_cmodel(cm_f32 *out,int n,uint32_t seed,cm_f32 min_uniform){
    cm_error=0;
    for(int i=0;i<n;++i){
        uint32_t st=seed+(uint32_t)i*747796405u+2891336453u;
        cm_f32 u1=cm_max(uniform01(&st),min_uniform);
        uint32_t phase=lcg(&st)<<8;
        cm_f32 radius=cm_sqrt(cm_mul(cm_bits(-2.f),cm_log(u1)));
        out[i]=cm_mul(radius,cos_cordic_q15_phase(phase));
    }
}

uint32_t ah22_gaussian_cmodel_status(void) { return cm_error; }
const char *ah22_gaussian_cmodel_profile(void) { return CM_PROFILE; }
