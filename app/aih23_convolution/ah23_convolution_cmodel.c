/* ah23_convolution：FP32原语数值模型；字存放binary32位型。
 * 矩阵与归约使用标量顺序MAC；默认乘加分开舍入，不代表TPU内部路径。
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

static void gemm(int m,int n,int k,const cm_f32 *a,const cm_f32 *b,cm_f32 *y){
    for(int i=0;i<m;++i)for(int j=0;j<n;++j){cm_f32 sum=0;for(int p=0;p<k;++p)sum=cm_mac(a[i*k+p],b[p*n+j],sum);y[i*n+j]=sum;}
}
void convolution_fp32_cmodel(const cm_f32 *in,const cm_f32 *weight,cm_f32 *out,cm_f32 *col,int n,int c,int h,int w,int oc,int kh,int kw){
    cm_error=0;int oh=h-kh+1,ow=w-kw+1,k=c*kh*kw;
    for(int bi=0;bi<n;++bi){
        for(int ci=0;ci<c;++ci)for(int u=0;u<kh;++u)for(int v=0;v<kw;++v)
            for(int i=0;i<oh;++i)for(int j=0;j<ow;++j)
                col[((ci*kh+u)*kw+v)*oh*ow+i*ow+j]=in[((bi*c+ci)*h+i+u)*w+j+v];
        gemm(oc,oh*ow,k,weight,col,out+bi*oc*oh*ow);
    }
}

uint32_t ah23_convolution_cmodel_status(void) { return cm_error; }
const char *ah23_convolution_cmodel_profile(void) { return CM_PROFILE; }
