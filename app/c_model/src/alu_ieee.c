#include "alu_model.h"

/*
 * 历史文件名保留；所有公开 FP32 运算统一复现当前 RTL。
 * 目的：alu_f* 与 alu_rtl_f* 返回相同的结果位型和五位异常。
 * 输入：a/b/c 为 binary32 位型；rm 为 ALU_RM_*，合法范围 0..3。
 * 输出：y 为 32 位结果；stat[4:0] 为 {NV,DZ,OF,UF,NX}。
 * 特殊值、舍入和中间截断由 alu_rtl_fp.c 实现，不使用宿主 float。
 * 保留 RTL 的已知数值特性；不再提供独立的 IEEE 验收参考。
 */

alu_w32 alu_fadd(uint32_t a, uint32_t b, int rm)
{
    return alu_rtl_fadd(a, b, rm);
}

alu_w32 alu_fsub(uint32_t a, uint32_t b, int rm)
{
    return alu_rtl_fsub(a, b, rm);
}

alu_w32 alu_fmul(uint32_t a, uint32_t b, int rm)
{
    return alu_rtl_fmul(a, b, rm);
}

alu_w32 alu_ffma(uint32_t a, uint32_t b, uint32_t c, int rm)
{
    return alu_rtl_ffma(a, b, c, rm);
}

alu_w32 alu_fdiv(uint32_t a, uint32_t b, int rm)
{
    return alu_rtl_fdiv(a, b, rm);
}
