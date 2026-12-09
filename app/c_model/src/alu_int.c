#include "alu_model.h"

/* 整数运算组说明
 * 输入：32 位位型；带 s 的比较/除法显式按补码解释。
 * 输出：y 保留低 32 位，stat={xfc,neg,zero}，高位为 0。
 * 溢出：普通运算回绕，不饱和；只有 add/sub/acc 报告相应 xfc。
 * 对应 RTL：hevy/medm 组 0..4；分片乘法见 alu_imul_full 注释。 */

static alu_w32 pack_i(uint32_t y, uint32_t xfc)
{
    alu_w32 r;
    r.y = y;
    r.stat = ((xfc & 1u) << 2) | ((y >> 31) << 1) | (uint32_t)(y == 0);
    return r;
}

static int32_t sex32(uint32_t x)
{
    /* 以补码解释位型；中间差值始终落在 int32_t 范围内。 */
    return (int32_t)((int64_t)x - ((x & 0x80000000u) ? 4294967296LL : 0));
}

alu_w32 alu_iadd_u(uint32_t a, uint32_t b)
{
    uint64_t raw = (uint64_t)a + b;
    return pack_i((uint32_t)raw, (uint32_t)(raw >> 32));
}

alu_w32 alu_isub_u(uint32_t a, uint32_t b)
{
    uint32_t y = a - b;
    return pack_i(y, (uint32_t)(a < b));
}

alu_w32 alu_iacc(uint32_t acc, uint32_t a)
{
    uint64_t raw = (uint64_t)acc + a;
    return pack_i((uint32_t)raw, (uint32_t)(raw >> 32));
}

alu_w32 alu_seq(uint32_t a, uint32_t b)
{
    return pack_i((uint32_t)(a == b), 0);
}

alu_w32 alu_sne(uint32_t a, uint32_t b)
{
    return pack_i((uint32_t)(a != b), 0);
}

alu_w32 alu_slt_s(uint32_t a, uint32_t b)
{
    return pack_i((uint32_t)(sex32(a) < sex32(b)), 0);
}

alu_w32 alu_slt_u(uint32_t a, uint32_t b)
{
    return pack_i((uint32_t)(a < b), 0);
}

alu_w32 alu_iadd_s(uint32_t a, uint32_t b)
{
    uint32_t y = a + b;
    uint32_t xfc = ((a ^ b) & 0x80000000u) == 0 && ((a ^ y) & 0x80000000u) != 0;
    return pack_i(y, xfc);
}

alu_w32 alu_isub_s(uint32_t a, uint32_t b)
{
    uint32_t y = a - b;
    uint32_t xfc = ((a ^ b) & (a ^ y) & 0x80000000u) != 0;
    return pack_i(y, xfc);
}

alu_w32 alu_and(uint32_t a, uint32_t b) { return pack_i(a & b, 0); }
alu_w32 alu_or(uint32_t a, uint32_t b) { return pack_i(a | b, 0); }
alu_w32 alu_not(uint32_t a) { return pack_i(~a, 0); }
alu_w32 alu_xor(uint32_t a, uint32_t b) { return pack_i(a ^ b, 0); }

alu_w32 alu_popc(uint32_t a)
{
    uint32_t n = 0;
    while (a) {
        n += a & 1u;
        a >>= 1;
    }
    return pack_i(n, 0);
}

alu_w32 alu_flo(uint32_t a)
{
    int i;
    if (a == 0)
        return pack_i(0xffffffffu, 0);
    for (i = 31; i >= 0; --i)
        if ((a >> i) & 1u)
            return pack_i((uint32_t)i, 0);
    return pack_i(0xffffffffu, 0);
}

alu_w32 alu_prmt(uint32_t a, uint32_t b, uint32_t sel)
{
    uint64_t source = (uint64_t)a | ((uint64_t)b << 32);
    uint32_t out = 0;
    int i;
    for (i = 0; i < 4; ++i) {
        uint32_t s = (sel >> (4 * i)) & 15u;
        uint32_t byte = (uint32_t)((source >> (8 * (s & 7u))) & 255u);
        if (s & 8u)
            byte = (byte & 128u) ? 255u : 0u;
        out |= byte << (8 * i);
    }
    return pack_i(out, 0);
}

alu_w32 alu_brev(uint32_t a)
{
    uint32_t y = 0;
    int i;
    for (i = 0; i < 32; ++i)
        y |= ((a >> i) & 1u) << (31 - i);
    return pack_i(y, 0);
}

alu_w32 alu_logic_and(uint32_t a, uint32_t b)
{
    return pack_i((uint32_t)((a != 0) && (b != 0)), 0);
}

alu_w32 alu_logic_or(uint32_t a, uint32_t b)
{
    return pack_i((uint32_t)((a != 0) || (b != 0)), 0);
}

alu_w32 alu_logic_not(uint32_t a)
{
    return pack_i((uint32_t)(a == 0), 0);
}

alu_w32 alu_logic_xor(uint32_t a, uint32_t b)
{
    return pack_i((uint32_t)((a != 0) ^ (b != 0)), 0);
}

alu_w32 alu_mux(uint32_t a, uint32_t b, uint32_t cond)
{
    return pack_i(cond != 0 ? a : b, 0);
}

alu_w32 alu_lop3(uint32_t a, uint32_t b, uint32_t c, uint8_t lut)
{
    uint32_t y = 0;
    int i;
    for (i = 0; i < 32; ++i) {
        uint32_t idx = (((c >> i) & 1u) << 2) | (((b >> i) & 1u) << 1) | ((a >> i) & 1u);
        y |= (uint32_t)((lut >> idx) & 1u) << i;
    }
    return pack_i(y, 0);
}

/* upu_shf_b32: if the shift word is greater than 32 the amount is 32,
 * otherwise it is the low 6 bits. 32 itself is greater than 31 and fits in
 * those 6 bits, so it shifts by 32 and a 32-bit shift yields 0. */
static uint32_t sh_amt32(uint32_t n)
{
    return n > 32u ? 32u : (n & 63u);
}

static uint32_t vshift_l(uint32_t v, uint32_t n)
{
    return n >= 32u ? 0u : (v << n);
}

static uint32_t vshift_r(uint32_t v, uint32_t n)
{
    return n >= 32u ? 0u : (v >> n);
}

alu_w32 alu_shl(uint32_t a, uint32_t b)
{
    return pack_i(vshift_l(a, sh_amt32(b)), 0);
}

alu_w32 alu_shr_u(uint32_t a, uint32_t b)
{
    return pack_i(vshift_r(a, sh_amt32(b)), 0);
}

alu_w32 alu_shr_s(uint32_t a, uint32_t b)
{
    uint32_t n = sh_amt32(b);
    uint32_t y;
    if (n >= 32u)
        y = a & 0x80000000u ? 0xffffffffu : 0u;
    else if (n == 0u)
        y = a;
    else if (a & 0x80000000u)
        y = (0xffffffffu << (32u - n)) | (a >> n);
    else
        y = a >> n;
    return pack_i(y, 0);
}

static uint32_t funnel_amt(uint32_t amt, int clamp)
{
    if (clamp)
        return sh_amt32(amt);
    return amt & 31u;
}

alu_w32 alu_shf_l(uint32_t lo, uint32_t hi, uint32_t amt, int clamp)
{
    uint32_t n = funnel_amt(amt, clamp);
    uint32_t y = vshift_l(hi, n) | vshift_r(lo, 32u - n);
    return pack_i(y, 0);
}

alu_w32 alu_shf_r(uint32_t lo, uint32_t hi, uint32_t amt, int clamp)
{
    uint32_t n = funnel_amt(amt, clamp);
    uint32_t y = vshift_l(hi, 32u - n) | vshift_r(lo, n);
    return pack_i(y, 0);
}

alu_w32 alu_agu_add(uint32_t a, uint32_t b) { return pack_i(a + b, 0); }
alu_w32 alu_agu_sub(uint32_t a, uint32_t b) { return pack_i(a - b, 0); }

alu_w32 alu_agu_mad(uint32_t a, uint32_t b, uint32_t c)
{
    return pack_i(a * b + c, 0);
}

alu_w32 alu_agu_stride(uint32_t a, uint32_t c)
{
    return pack_i(c + a, 0);
}

alu_w32 alu_agu_sum3(uint32_t a, uint32_t b, uint32_t c)
{
    return pack_i(a + b + c, 0);
}

alu_w32 alu_agu_add_shr2(uint32_t a, uint32_t b, uint32_t c)
{
    return pack_i(a + (b >> 2) + c, 0);
}

static int32_t sex_w(uint32_t x, int width)
{
    uint32_t m = (width == 32) ? 0xffffffffu : ((1u << width) - 1u);
    uint32_t s = 1u << (width - 1);
    x &= m;
    return (x & s) ? (int32_t)((int64_t)x - (1LL << width)) : (int32_t)x;
}

alu_w64 alu_imul_full(uint32_t a, uint32_t b, uint32_t c, int mode, int sg, int imad)
{
    static const int widths[4] = {32, 16, 8, 4};
    int width = widths[mode & 3];
    uint32_t lane = (width == 32) ? 0xffffffffu : ((1u << width) - 1u);
    int n = 32 / width;
    uint32_t low = 0, high = 0;
    int i;
    for (i = 0; i < n; ++i) {
        uint32_t aa = (a >> (i * width)) & lane;
        uint32_t bb = (b >> (i * width)) & lane;
        uint32_t cc = (c >> (i * width)) & lane;
        uint64_t bits;
        uint64_t mask = (width == 32) ? 0xffffffffffffffffULL : ((1ULL << (2 * width)) - 1ULL);
        /* 目的：复现每个 lane 的 2W 位乘积及零扩展加数。
         * 输入：aa/bb/cc 为 W 位位型，W=32/16/8/4。
         * 输出：先保留乘积低 2W 位，再分别打包高/低 W 位。
         * 溢出：无符号运算按模 2^64 回绕，禁止用有符号溢出模拟 RTL。
         * 有符号 32x32 的乘积本身可由 int64_t 精确表示。 */
        if (sg)
            bits = (uint64_t)((int64_t)sex_w(aa, width) * (int64_t)sex_w(bb, width));
        else
            bits = (uint64_t)aa * (uint64_t)bb;
        if (imad)
            bits += (uint64_t)cc;
        bits &= mask;
        low |= (uint32_t)(bits & lane) << (i * width);
        high |= (uint32_t)((bits >> width) & lane) << (i * width);
    }
    alu_w64 r;
    r.lo = low;
    r.hi = high;
    return r;
}

alu_w32 alu_imul_lo(uint32_t a, uint32_t b, int mode)
{
    return pack_i(alu_imul_full(a, b, 0, mode, 0, 0).lo, 0);
}

alu_w32 alu_imul_hi_u(uint32_t a, uint32_t b, int mode)
{
    return pack_i(alu_imul_full(a, b, 0, mode, 0, 0).hi, 0);
}

alu_w32 alu_imad_lo(uint32_t a, uint32_t b, uint32_t c, int mode)
{
    return pack_i(alu_imul_full(a, b, c, mode, 0, 1).lo, 0);
}

alu_w32 alu_imul_hi_s(uint32_t a, uint32_t b, int mode)
{
    return pack_i(alu_imul_full(a, b, 0, mode, 1, 0).hi, 0);
}

static void idiv_raw(uint32_t a, uint32_t b, int sg, uint32_t *q, uint32_t *r)
{
    int64_t aa, bb, qq, rr;
    if (b == 0) {
        *q = 0xffffffffu;
        *r = a;
        return;
    }
    if (sg && a == 0x80000000u && b == 0xffffffffu) {
        *q = a;
        *r = 0;
        return;
    }
    if (sg) {
        aa = (int64_t)sex32(a);
        bb = (int64_t)sex32(b);
    } else {
        aa = (int64_t)a;
        bb = (int64_t)b;
    }
    if (aa < 0)
        aa = -aa;
    if (bb < 0)
        bb = -bb;
    /* INT_MIN magnitude stays 2^31; the / -1 case already returned. */
    if (sg && a == 0x80000000u)
        aa = 2147483648LL;
    qq = aa / bb;
    if (sg && (sex32(a) < 0) != (sex32(b) < 0))
        qq = -qq;
    if (sg)
        rr = (int64_t)sex32(a) - (int64_t)sex32(b) * qq;
    else
        rr = (int64_t)a - (int64_t)b * qq;
    *q = (uint32_t)qq;
    *r = (uint32_t)rr;
}

alu_w32 alu_idiv_u(uint32_t a, uint32_t b)
{
    uint32_t q, r;
    idiv_raw(a, b, 0, &q, &r);
    return pack_i(q, 0);
}

alu_w32 alu_idiv_s(uint32_t a, uint32_t b)
{
    uint32_t q, r;
    idiv_raw(a, b, 1, &q, &r);
    return pack_i(q, 0);
}

alu_w32 alu_irem_u(uint32_t a, uint32_t b)
{
    uint32_t q, r;
    idiv_raw(a, b, 0, &q, &r);
    return pack_i(r, 0);
}

alu_w32 alu_irem_s(uint32_t a, uint32_t b)
{
    uint32_t q, r;
    idiv_raw(a, b, 1, &q, &r);
    return pack_i(r, 0);
}
