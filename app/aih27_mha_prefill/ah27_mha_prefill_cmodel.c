/* ah27_mha_prefill：标量FP32与量化TPU/FP32混合数值模型；浮点字为binary32位型。
 * 原标量入口的矩阵与归约使用顺序MAC；新增混合入口的整数投影合同见下文。
 */
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "alu_model.h"

typedef uint32_t cm_f32;
/* 软件组合错误状态；不表示硬件FPU粘滞标志。 */
static _Thread_local uint32_t cm_error;
enum { CM_OK=0, CM_CONVERSION_INVALID=1, CM_ARGUMENT_DOMAIN=2,
       CM_INTEGER_OVERFLOW=4, CM_ALLOCATION_FAILED=8, CM_NONFINITE=16 };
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

void mha_prefill_fp32_cmodel(const cm_f32 *x,const cm_f32 *wq,const cm_f32 *wk,const cm_f32 *wv,const cm_f32 *wo,cm_f32 *k_cache,cm_f32 *v_cache,cm_f32 *y,int seq_len,int d_model,int num_heads,int kv_max,cm_f32 score_scale){
    cm_error=0;int hd=d_model/num_heads;cm_f32 q[seq_len*d_model],attn[seq_len*d_model],s[seq_len];
    for(int m=0;m<seq_len;++m)for(int j=0;j<d_model;++j){
        cm_f32 aq=0,ak=0,av=0;
        for(int i=0;i<d_model;++i){aq=cm_mac(x[m*d_model+i],wq[i*d_model+j],aq);ak=cm_mac(x[m*d_model+i],wk[i*d_model+j],ak);av=cm_mac(x[m*d_model+i],wv[i*d_model+j],av);}
        int ci=((j/hd)*kv_max+m)*hd+j%hd;q[m*d_model+j]=aq;k_cache[ci]=ak;v_cache[ci]=av;
    }
    for(int m=0;m<seq_len;++m)for(int h=0;h<num_heads;++h){
        cm_f32 mx=CM_NEG_INF,sum=0;
        for(int n=0;n<=m;++n){cm_f32 dot=0;for(int d=0;d<hd;++d)dot=cm_mac(q[m*d_model+h*hd+d],k_cache[(h*kv_max+n)*hd+d],dot);s[n]=cm_mul(dot,score_scale);mx=cm_max(mx,s[n]);}
        for(int n=0;n<=m;++n){s[n]=cm_exp(cm_sub(s[n],mx));sum=cm_add(sum,s[n]);}
        for(int n=0;n<=m;++n)s[n]=cm_div(s[n],sum);
        for(int d=0;d<hd;++d){cm_f32 acc=0;for(int n=0;n<=m;++n)acc=cm_mac(s[n],v_cache[(h*kv_max+n)*hd+d],acc);attn[m*d_model+h*hd+d]=acc;}
    }
    for(int m=0;m<seq_len;++m)for(int j=0;j<d_model;++j){cm_f32 acc=0;for(int i=0;i<d_model;++i)acc=cm_mac(attn[m*d_model+i],wo[i*d_model+j],acc);y[m*d_model+j]=acc;}
}

uint32_t ah27_mha_prefill_cmodel_status(void) { return cm_error; }
const char *ah27_mha_prefill_cmodel_profile(void) { return CM_PROFILE; }

/* 修订 2026-11-12：新增量化TPU投影+保序FP32 Attention模型。
 * 原标量模型及其可选FMA语义保留；混合模型始终分离FMUL/FADD。
 * 逻辑行主序，不读取设备布局、调度、日志或主机预计算中间量。
 * 非零返回表示本次输出无效；调用者不得继续设备运行或比较部分输出。
 */
static int32_t hybrid_signed(uint32_t word) {
    int32_t value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

int ah27_f32_to_fixed_model(const cm_f32 *in, uint32_t *out, int n, int fraction) {
    if (!in || !out || n < 0 || fraction < 0 || fraction > 20)
        return CM_ARGUMENT_DOMAIN;
    const uint32_t limit = (uint32_t)(149 - fraction) << 23;
    for (int i = 0; i < n; ++i)
        if (cm_abs(in[i]) > limit) return CM_CONVERSION_INVALID;
    for (int i = 0; i < n; ++i) {
        uint32_t scaled = alu_iadd_u(in[i], (uint32_t)fraction << 23).y;
        out[i] = alu_isub_u(cm_add(scaled, UINT32_C(0x4b400000)), UINT32_C(0x4b400000)).y;
    }
    return CM_OK;
}

int ah27_fixed_to_f32_model(const uint32_t *in, cm_f32 *out, int n, int fraction) {
    if (!in || !out || n < 0 || fraction < 0 || fraction > 40)
        return CM_ARGUMENT_DOMAIN;
    uint32_t hi_bias = ((uint32_t)(166 - fraction) << 23) + UINT32_C(0x8000);
    uint32_t lo_bias = (uint32_t)(150 - fraction) << 23;
    for (int i = 0; i < n; ++i) {
        uint32_t hi = alu_iadd_u(hi_bias, alu_shr_s(in[i], 16).y).y;
        uint32_t lo = alu_iadd_u(lo_bias, alu_and(in[i], UINT32_C(0xffff)).y).y;
        out[i] = cm_add(cm_sub(hi, hi_bias), cm_sub(lo, lo_bias));
    }
    return CM_OK;
}

static int hybrid_project(const uint32_t *qa, const cm_f32 *w, uint32_t *qw,
                          cm_f32 *out, int s, int d, int fa, int fw) {
    int status = ah27_f32_to_fixed_model(w, qw, d * d, fw);
    if (status) return status;
    int64_t max_a = 0, max_b = 0;
    for (int i = 0; i < s * d; ++i) {
        int64_t a = hybrid_signed(qa[i]);
        if (a < 0) a = -a;
        if (a > max_a) max_a = a;
    }
    for (int i = 0; i < d * d; ++i) {
        int64_t b = hybrid_signed(qw[i]);
        if (b < 0) b = -b;
        if (b > max_b) max_b = b;
    }
    /* 每个乘积及任意前缀均安全；不能用最终和未溢出来替代此条件。 */
    if (max_a && max_b && d > INT32_MAX / (max_a * max_b))
        return CM_INTEGER_OVERFLOW;
    for (int m = 0; m < s; ++m) for (int j = 0; j < d; ++j) {
        int64_t sum = 0;
        for (int i = 0; i < d; ++i)
            sum += (int64_t)hybrid_signed(qa[m*d+i]) * hybrid_signed(qw[i*d+j]);
        uint32_t word = (uint32_t)sum;
        ah27_fixed_to_f32_model(&word, &out[m*d+j], 1, fa + fw);
    }
    return CM_OK;
}

static int hybrid_finite(cm_f32 word) {
    return cm_abs(word) < UINT32_C(0x7f800000);
}

int mha_prefill_hybrid_cmodel(const cm_f32 *x, const cm_f32 *wq, const cm_f32 *wk,
    const cm_f32 *wv, const cm_f32 *wo, cm_f32 *k_cache, cm_f32 *v_cache, cm_f32 *y,
    int seq_len, int d_model, int num_heads, int kv_max, cm_f32 score_scale,
    int fx, int fwqkv, int fa, int fwo) {
    cm_error = CM_OK;
    if (!x || !wq || !wk || !wv || !wo || !k_cache || !v_cache || !y ||
        seq_len < 4 || seq_len > 1024 || seq_len % 4 || d_model < 16 ||
        d_model > 1024 || d_model % 16 || (num_heads != 2 && num_heads != 4) ||
        d_model % num_heads || kv_max < seq_len || kv_max > 1024 ||
        !hybrid_finite(score_scale) || !score_scale || score_scale >> 31 ||
        fx < 0 || fx > 20 || fwqkv < 0 || fwqkv > 20 ||
        fa < 0 || fa > 20 || fwo < 0 || fwo > 20) {
        cm_error = CM_ARGUMENT_DOMAIN;
        return (int)cm_error;
    }
    const int s = seq_len, d = d_model, hd = d / num_heads;
    if (hd < 8 || hd % 4 || s*d > 1024 || d*hd > 1024 || kv_max*hd > 1024 ||
        64 + s*hd + s > 1024) {
        cm_error = CM_ARGUMENT_DOMAIN;
        return (int)cm_error;
    }
    uint32_t *qa = malloc((size_t)s*d * sizeof(*qa));
    uint32_t *qw = malloc((size_t)d*d * sizeof(*qw));
    cm_f32 *q = malloc((size_t)s*d * sizeof(*q));
    cm_f32 *temp = malloc((size_t)s*d * sizeof(*temp));
    cm_f32 *attn = malloc((size_t)s*d * sizeof(*attn));
    cm_f32 *score = malloc((size_t)s * sizeof(*score));
    if (!qa || !qw || !q || !temp || !attn || !score) {
        cm_error = CM_ALLOCATION_FAILED;
        goto finish;
    }
    cm_error = ah27_f32_to_fixed_model(x, qa, s*d, fx);
    if (cm_error) goto finish;
    cm_error = hybrid_project(qa, wq, qw, q, s, d, fx, fwqkv);
    if (cm_error) goto finish;
    const cm_f32 *weights[2] = {wk, wv};
    cm_f32 *caches[2] = {k_cache, v_cache};
    for (int kind = 0; kind < 2; ++kind) {
        cm_error = hybrid_project(qa, weights[kind], qw, temp, s, d, fx, fwqkv);
        if (cm_error) goto finish;
        for (int m = 0; m < s; ++m) for (int j = 0; j < d; ++j)
            caches[kind][((j/hd)*kv_max+m)*hd+j%hd] = temp[m*d+j];
    }
    for (int m = 0; m < s; ++m) for (int h = 0; h < num_heads; ++h) {
        cm_f32 mx = CM_NEG_INF, z = 0;
        for (int n = 0; n <= m; ++n) {
            cm_f32 dot = 0;
            for (int j = 0; j < hd; ++j)
                dot = cm_add(dot, cm_mul(q[m*d+h*hd+j], k_cache[(h*kv_max+n)*hd+j]));
            score[n] = cm_mul(dot, score_scale);
            if (!hybrid_finite(score[n])) { cm_error = CM_NONFINITE; goto finish; }
            mx = cm_max(mx, score[n]);
        }
        for (int n = 0; n <= m; ++n) {
            score[n] = cm_exp(cm_sub(score[n], mx));
            z = cm_add(z, score[n]);
        }
        if (!hybrid_finite(z) || !cm_abs(z)) { cm_error = CM_NONFINITE; goto finish; }
        for (int n = 0; n <= m; ++n) score[n] = cm_div(score[n], z);
        for (int j = 0; j < hd; ++j) {
            cm_f32 acc = 0;
            for (int n = 0; n <= m; ++n)
                acc = cm_add(acc, cm_mul(score[n], v_cache[(h*kv_max+n)*hd+j]));
            if (!hybrid_finite(acc)) { cm_error = CM_NONFINITE; goto finish; }
            attn[m*d+h*hd+j] = acc;
        }
    }
    cm_error = ah27_f32_to_fixed_model(attn, qa, s*d, fa);
    if (!cm_error) cm_error = hybrid_project(qa, wo, qw, y, s, d, fa, fwo);
finish:
    free(qa); free(qw); free(q); free(temp); free(attn); free(score);
    return (int)cm_error;
}

const char *ah27_mha_prefill_hybrid_profile(void) {
    return "fp32-input/rne-fixed-tpu/ordered-fmul-fadd/native-exp-div/fp32-output";
}
