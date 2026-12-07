/* ah05_reduce：FP32原语数值模型，输入输出字为binary32位型。
 * 原语库位置由构建参数提供；本文件自含所需位型辅助。
 */
#include <stdint.h>
#include <stdlib.h>
#include "alu_model.h"

typedef uint32_t cm_f32;
/* 软件组合错误状态；不表示硬件FPU粘滞标志。 */
static _Thread_local uint32_t cm_error;
enum { CM_OK=0, CM_CONVERSION_INVALID=1, CM_ARGUMENT_DOMAIN=2 };
#define CM_PROFILE "fp32-rne/adjacent-pair-tree/odd-tail-carry/root-plus-zero"

static inline cm_f32 cm_add(cm_f32 a, cm_f32 b) { return alu_fadd(a, b, ALU_RM_RNE).y; }

/* 独立按逻辑层迭代，不读取设备排程/寄存器/中间存储。trace依层、行、列排列。
 * 2026-11-04：正长度参数化；奇数末项原样上送，所有长度复用相同merge2。
 */
int ah05_reduce_tree_trace(const cm_f32 *in, cm_f32 *out, int rows, int cols,
                          cm_f32 *trace, int trace_capacity) {
    cm_error=0;
    if(rows<1 || cols<1 || rows>1024 || cols>1024){cm_error=CM_ARGUMENT_DOMAIN;return -1;}
    size_t n=(size_t)rows*cols;
    cm_f32 *a=malloc(n*sizeof(*a)), *b=malloc(n*sizeof(*b));
    if(!a || !b){free(a);free(b);cm_error=CM_ARGUMENT_DOMAIN;return -1;}
    for(size_t i=0;i<n;++i)a[i]=in[i];
    int width=cols, count=0;
    while(width>1){
        int next=(width+1)/2;
        for(int r=0;r<rows;++r)for(int j=0;j<next;++j){
            int left=2*j;
            cm_f32 v=left+1<width ? cm_add(a[r*width+left],a[r*width+left+1]) : a[r*width+left];
            b[r*next+j]=v;
            if(trace && count<trace_capacity)trace[count]=v;
            ++count;
        }
        cm_f32 *tmp=a;a=b;b=tmp;width=next;
    }
    for(int r=0;r<rows;++r){
        out[r]=cm_add(0,a[r]);
        if(trace && count<trace_capacity)trace[count]=out[r];
        ++count;
    }
    free(a);free(b);
    if(trace && count>trace_capacity){cm_error=CM_ARGUMENT_DOMAIN;return -1;}
    return count;
}

void reduce_fp32_cmodel(const cm_f32 *in,cm_f32 *out,int rows,int cols) {
    (void)ah05_reduce_tree_trace(in,out,rows,cols,NULL,0);
}

uint32_t ah05_reduce_cmodel_status(void) { return cm_error; }
const char *ah05_reduce_cmodel_profile(void) { return CM_PROFILE; }
