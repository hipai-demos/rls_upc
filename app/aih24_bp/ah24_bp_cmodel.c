/* ah24_bp：FP32原语数值模型；字存放binary32位型。
 * 原bp_fp32_cmodel矩阵与归约使用标量顺序MAC，默认乘加分开舍入。
 * bp_quantized_cmodel另建量化整数TPU数值合同；本文件均不模拟硬件时序。
 */
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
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

static inline cm_f32 cm_add(cm_f32 a, cm_f32 b) { return alu_fadd(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_mul(cm_f32 a, cm_f32 b) { return alu_fmul(a, b, ALU_RM_RNE).y; }
static inline cm_f32 cm_mac(cm_f32 a, cm_f32 b, cm_f32 acc) {
#ifdef AIHOT_CMODEL_FMA
    return alu_ffma(a, b, acc, ALU_RM_RNE).y;
#else
    return cm_add(acc, cm_mul(a, b));
#endif
}

void bp_fp32_cmodel(const cm_f32 *X,const cm_f32 *W,const cm_f32 *dY,cm_f32 *dX,cm_f32 *dW,int M,int K,int N){
    cm_error=0;
    for(int i=0;i<M;++i)for(int k=0;k<K;++k){cm_f32 sum=0;for(int j=0;j<N;++j)sum=cm_mac(dY[i*N+j],W[k*N+j],sum);dX[i*K+k]=sum;}
    for(int k=0;k<K;++k)for(int j=0;j<N;++j){cm_f32 sum=0;for(int i=0;i<M;++i)sum=cm_mac(X[i*K+k],dY[i*N+j],sum);dW[k*N+j]=sum;}
}

uint32_t ah24_bp_cmodel_status(void) { return cm_error; }
const char *ah24_bp_cmodel_profile(void) { return CM_PROFILE; }

/* 修订 2026-11-12，Codex：新增参数化软件定浮点/整数TPU数值入口。
 * 原bp_fp32_cmodel保持顺序FP32语义；以下入口不含瓦片、转置副本和设备调度。
 * 返回0成功，-1参数/转换越界，-2保守累加界超过INT32_MAX。
 */
static int32_t bp_signed(uint32_t word) {
    int32_t value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

int ah24_quantize(const uint32_t *in, uint32_t *out, int count, int fraction) {
    if (!in || !out || count < 0 || fraction < 0 || fraction > 20) return -1;
    const uint32_t limit = (uint32_t)(149 - fraction) << 23;
    const uint32_t bias = UINT32_C(0x4b400000);
    for (int i = 0; i < count; ++i) {
        if ((in[i] & UINT32_C(0x7fffffff)) > limit) return -1;
        uint32_t scaled = alu_iadd_u(in[i], (uint32_t)fraction << 23).y;
        out[i] = alu_isub_u(alu_fadd(scaled, bias, ALU_RM_RNE).y, bias).y;
    }
    return 0;
}

int ah24_restore(const uint32_t *in, uint32_t *out, int count, int fraction) {
    if (!in || !out || count < 0 || fraction < 0 || fraction > 40) return -1;
    const uint32_t low_bias = (uint32_t)(150 - fraction) << 23;
    const uint32_t high_bias = ((uint32_t)(166 - fraction) << 23) + UINT32_C(0x8000);
    for (int i = 0; i < count; ++i) {
        uint32_t lo = alu_fsub(alu_iadd_u(low_bias, alu_and(in[i], UINT32_C(0xffff)).y).y,
                              low_bias, ALU_RM_RNE).y;
        uint32_t hi = alu_fsub(alu_iadd_u(high_bias, alu_shr_s(in[i], 16).y).y,
                              high_bias, ALU_RM_RNE).y;
        out[i] = alu_fadd(hi, lo, ALU_RM_RNE).y;
    }
    return 0;
}

static int64_t bp_max_abs(const uint32_t *a, int count) {
    int64_t maximum = 0;
    for (int i = 0; i < count; ++i) {
        int64_t value = bp_signed(a[i]);
        if (value < 0) value = -value;
        if (value > maximum) maximum = value;
    }
    return maximum;
}

int bp_quantized_cmodel(const uint32_t *X, const uint32_t *W, const uint32_t *dY,
                       uint32_t *dX, uint32_t *dW, uint32_t *iX, uint32_t *iW,
                       int M, int K, int N, int fx, int fw, int fdy) {
    if (!X || !W || !dY || !dX || !dW || !iX || !iW || M <= 0 || K <= 0 || N <= 0)
        return -1;
    int64_t nx = (int64_t)M * K, nw = (int64_t)K * N, ny = (int64_t)M * N;
    if (nx > INT_MAX || nw > INT_MAX || ny > INT_MAX) return -1;
    uint32_t *qx = malloc((size_t)nx * sizeof(*qx));
    uint32_t *qw = malloc((size_t)nw * sizeof(*qw));
    uint32_t *qy = malloc((size_t)ny * sizeof(*qy));
    int status = -1;
    if (!qx || !qw || !qy) goto done;
    if (ah24_quantize(X, qx, (int)nx, fx) || ah24_quantize(W, qw, (int)nw, fw) ||
        ah24_quantize(dY, qy, (int)ny, fdy)) goto done;
    int64_t ax = bp_max_abs(qx, (int)nx), aw = bp_max_abs(qw, (int)nw);
    int64_t ay = bp_max_abs(qy, (int)ny);
    if ((aw && ay && N > INT32_MAX / (aw * ay)) ||
        (ax && ay && M > INT32_MAX / (ax * ay))) { status = -2; goto done; }
    for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) {
        int64_t sum = 0;
        for (int j = 0; j < N; ++j)
            sum += (int64_t)bp_signed(qy[i*N+j]) * bp_signed(qw[k*N+j]);
        iX[i*K+k] = (uint32_t)sum;
    }
    for (int k = 0; k < K; ++k) for (int j = 0; j < N; ++j) {
        int64_t sum = 0;
        for (int i = 0; i < M; ++i)
            sum += (int64_t)bp_signed(qx[i*K+k]) * bp_signed(qy[i*N+j]);
        iW[k*N+j] = (uint32_t)sum;
    }
    status = ah24_restore(iX, dX, (int)nx, fdy + fw);
    if (!status) status = ah24_restore(iW, dW, (int)nw, fx + fdy);
done:
    free(qx); free(qw); free(qy);
    return status;
}
