#ifndef ALU_MODEL_H
#define ALU_MODEL_H
/*
 * cbb_alul_ops_r0p4 的 RTL 数值模型，固定 32 位数据。
 * 所有公开运算函数均以当前 RTL 位型和状态位为准，包括历史 math 入口。
 * 输入是整数或 binary32 位型，不使用宿主浮点运算计算结果。
 * 编码、valid、占用和单元延迟见 alu_issue.h；不含逐拍状态机。
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ALU_RM_RNE = 0,
    ALU_RM_RTZ = 1,
    ALU_RM_RUP = 2,
    ALU_RM_RDN = 3
};

enum {
    ALU_NV = 16,
    ALU_DZ = 8,
    ALU_OF = 4,
    ALU_UF = 2,
    ALU_NX = 1
};

enum {
    ALU_XFC = 4,
    ALU_NEG = 2,
    ALU_ZERO = 1
};

typedef struct alu_w32 {
    uint32_t y;
    uint32_t stat;
} alu_w32;

typedef struct alu_w64 {
    uint32_t lo;
    uint32_t hi;
} alu_w64;

/* Group 0. hevy op2 is acc and op3 is seq. medm op2 is seq and op3 is sne. */
alu_w32 alu_iadd_u(uint32_t a, uint32_t b);
alu_w32 alu_isub_u(uint32_t a, uint32_t b);
alu_w32 alu_iacc(uint32_t acc, uint32_t a);
alu_w32 alu_seq(uint32_t a, uint32_t b);
alu_w32 alu_sne(uint32_t a, uint32_t b);
alu_w32 alu_slt_s(uint32_t a, uint32_t b);
alu_w32 alu_slt_u(uint32_t a, uint32_t b);
alu_w32 alu_iadd_s(uint32_t a, uint32_t b);
alu_w32 alu_isub_s(uint32_t a, uint32_t b);

/* Group 1. lut is lop3_lut[7:0]. */
alu_w32 alu_and(uint32_t a, uint32_t b);
alu_w32 alu_or(uint32_t a, uint32_t b);
alu_w32 alu_not(uint32_t a);
alu_w32 alu_xor(uint32_t a, uint32_t b);
alu_w32 alu_popc(uint32_t a);
alu_w32 alu_flo(uint32_t a);
alu_w32 alu_prmt(uint32_t a, uint32_t b, uint32_t sel);
alu_w32 alu_brev(uint32_t a);
alu_w32 alu_logic_and(uint32_t a, uint32_t b);
alu_w32 alu_logic_or(uint32_t a, uint32_t b);
alu_w32 alu_logic_not(uint32_t a);
alu_w32 alu_logic_xor(uint32_t a, uint32_t b);
alu_w32 alu_mux(uint32_t a, uint32_t b, uint32_t cond);
alu_w32 alu_lop3(uint32_t a, uint32_t b, uint32_t c, uint8_t lut);

/* Group 2. Amount encoding matches upu_shf_b32, including in==32. */
alu_w32 alu_shl(uint32_t a, uint32_t b);
alu_w32 alu_shr_u(uint32_t a, uint32_t b);
alu_w32 alu_shr_s(uint32_t a, uint32_t b);
alu_w32 alu_shf_l(uint32_t lo, uint32_t hi, uint32_t amt, int clamp);
alu_w32 alu_shf_r(uint32_t lo, uint32_t hi, uint32_t amt, int clamp);

/* Group 3 integer AGU. All results are mod 2^32. stride uses c even if its valid is 0. */
alu_w32 alu_agu_add(uint32_t a, uint32_t b);
alu_w32 alu_agu_sub(uint32_t a, uint32_t b);
alu_w32 alu_agu_mad(uint32_t a, uint32_t b, uint32_t c);
alu_w32 alu_agu_stride(uint32_t a, uint32_t c);
alu_w32 alu_agu_sum3(uint32_t a, uint32_t b, uint32_t c);
alu_w32 alu_agu_add_shr2(uint32_t a, uint32_t b, uint32_t c);

/* Group 4 integer multiply. mode 0..3 is 1x32, 2x16, 4x8, 8x4.
 * imad adds the zero-extended lane of c. mul.hi.s is the only signed product. */
alu_w64 alu_imul_full(uint32_t a, uint32_t b, uint32_t c, int mode, int sg, int imad);
alu_w32 alu_imul_lo(uint32_t a, uint32_t b, int mode);
alu_w32 alu_imul_hi_u(uint32_t a, uint32_t b, int mode);
alu_w32 alu_imad_lo(uint32_t a, uint32_t b, uint32_t c, int mode);
alu_w32 alu_imul_hi_s(uint32_t a, uint32_t b, int mode);
alu_w32 alu_idiv_u(uint32_t a, uint32_t b);
alu_w32 alu_idiv_s(uint32_t a, uint32_t b);
alu_w32 alu_irem_u(uint32_t a, uint32_t b);
alu_w32 alu_irem_s(uint32_t a, uint32_t b);

/* FP32 主入口：与下面对应 alu_rtl_f* 完全相同。
 * a/b/c 为 binary32 位型；rm 合法值 0..3；NaN 输出为 0x7fc00000。
 * y 和 stat[4:0] 一起 bitmatch，不以理想 IEEE 数学结果替代当前 RTL。 */
alu_w32 alu_fadd(uint32_t a, uint32_t b, int rm);
alu_w32 alu_fsub(uint32_t a, uint32_t b, int rm);
alu_w32 alu_fmul(uint32_t a, uint32_t b, int rm);
alu_w32 alu_ffma(uint32_t a, uint32_t b, uint32_t c, int rm);
alu_w32 alu_fdiv(uint32_t a, uint32_t b, int rm);

/* RTL round_pack 数值路径：FMA 的零乘积指数为 -126，指数差先截断为 8 位。
 * 裸倒数核 rcp_core 不执行 SFU 外层的输入/输出 FTZ。 */
alu_w32 alu_rtl_fadd(uint32_t a, uint32_t b, int rm);
alu_w32 alu_rtl_fsub(uint32_t a, uint32_t b, int rm);
alu_w32 alu_rtl_fmul(uint32_t a, uint32_t b, int rm);
alu_w32 alu_rtl_ffma(uint32_t a, uint32_t b, uint32_t c, int rm);
alu_w32 alu_rtl_fdiv(uint32_t a, uint32_t b, int rm);
alu_w32 alu_rtl_rcp_core(uint32_t a, int rm);

/* SFU algorithm: same dataflow as the pipes in cbb_alu_ops.v. */
alu_w32 alu_sfu_alg(int op, uint32_t x, int rm);
/* 历史兼容入口：等价于 alu_sfu_alg(op,x,ALU_RM_RNE)，含全部异常位。
 * 名称中的 math 不再表示独立数学参考。 */
alu_w32 alu_sfu_math(int op, uint32_t x);
/* 诊断工具：返回两个 FP32 位型的 ULP 距离，NaN 返回 UINT32_MAX。
 * 不用于放宽 RTL bitmatch 判定；+0 与 -0 的距离为 0。 */
uint32_t alu_fp_ulp(uint32_t a, uint32_t b);

/* CORDIC. phase is signed(in0) * pi / 2^31. Result is {sin, cos} Q1.15. */
alu_w32 alu_cordic_alg(uint32_t phase);
/* 历史兼容入口：含 stat，等价于 alu_cordic_alg。 */
alu_w32 alu_cordic_math(uint32_t phase);
uint32_t alu_q15_ulps(uint32_t alg_pack, uint32_t math_pack);

enum {
    ALU_SFU_RCP = 0,
    ALU_SFU_RSQRT = 1,
    ALU_SFU_SQRT = 2,
    ALU_SFU_EXP = 3,
    ALU_SFU_LOG = 4,
    ALU_SFU_TANH = 5,
    ALU_SFU_SIGMOID = 6,
    ALU_SFU_ERF = 7
};

#ifdef __cplusplus
}
#endif
#endif
