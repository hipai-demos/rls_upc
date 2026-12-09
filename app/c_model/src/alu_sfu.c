#include "alu_model.h"
#include "alu_lut.h"
#include "alu_rtl_internal.h"
#include <stdint.h>

static uint32_t or5(uint32_t a, uint32_t b)
{
    return (a | b) & 31u;
}

static int64_t sex48(uint64_t v)
{
    v &= (1ULL << 48) - 1ULL;
    /* v 本身可由 int64_t 表示；减去 2^48 显式解释补码符号位。 */
    return (int64_t)v - ((v & (1ULL << 47)) ? (1LL << 48) : 0);
}

/* RTL 算术右移：负数向负无穷取整，不依赖 C 对负数 >> 的实现选择。
 * 本文件调用时 0 < n < 63；除法和余数不会触发有符号溢出。 */
static int64_t asr64(int64_t v, unsigned n)
{
    int64_t scale = (int64_t)(1ULL << n);
    int64_t q = v / scale;
    return q - (v < 0 && v % scale != 0);
}

static uint64_t neg48(uint64_t v)
{
    return ((~v) + 1ULL) & ((1ULL << 48) - 1ULL);
}

static int64_t fp_to_q23(uint32_t x)
{
    int expf = (int)((x >> 23) & 255u);
    uint32_t frac = x & 0x7fffffu;
    int exp, sign = (int)(x >> 31);
    uint64_t sig, mag;
    if (expf == 0 || expf == 255)
        return 0;
    exp = expf - 127;
    sig = 0x800000ULL | frac;
    if (exp >= 24)
        /* RTL upu_sfu_fp_to_q23：48 位有符号最大正数。 */
        mag = 0x7fffffffffffULL;
    else if (exp >= 0)
        mag = sig << exp;
    else if (exp <= -48)
        mag = 0;
    else
        mag = sig >> (unsigned)(-exp);
    if (sign)
        mag = neg48(mag);
    return sex48(mag);
}

static int msb48(uint64_t v)
{
    int i;
    for (i = 47; i >= 0; --i)
        if ((v >> i) & 1ULL)
            return i;
    return 0;
}

static alu_w32 q23_to_fp(int64_t q, int rm)
{
    uint64_t bits = (uint64_t)q & ((1ULL << 48) - 1ULL);
    int sign = (bits >> 47) & 1;
    uint64_t mag = sign ? neg48(bits) : bits;
    alu_w32 rd;
    int lead, sh, exp;
    uint64_t sig;
    if (mag == 0) {
        rd.y = (uint32_t)sign << 31;
        rd.stat = 0;
        return rd;
    }
    lead = msb48(mag);
    sh = 55 - lead;
    sig = (mag << sh) & ((1ULL << 56) - 1ULL);
    exp = lead - 23;
    rtl_round_pack(rm, sign, exp, sig, 0, &rd);
    if (((rd.y >> 23) & 255u) == 0 && (rd.y & 0x7fffffu) != 0) {
        rd.y = (rd.y & 0x80000000u);
        rd.stat |= ALU_UF | ALU_NX;
    }
    return rd;
}

static int64_t smul_asr30(int64_t a, int64_t b)
{
    int neg = (a < 0) ^ (b < 0);
    uint64_t ua = (uint64_t)(a < 0 ? -a : a);
    uint64_t ub = (uint64_t)(b < 0 ? -b : b);
    uint64_t a0 = ua & 0xffffffffULL, a1 = ua >> 32;
    uint64_t b0 = ub & 0xffffffffULL, b1 = ub >> 32;
    uint64_t p0 = a0 * b0, p1 = a0 * b1, p2 = a1 * b0, p3 = a1 * b1;
    uint64_t mid = (p0 >> 32) + (p1 & 0xffffffffULL) + (p2 & 0xffffffffULL);
    uint64_t lo = (p0 & 0xffffffffULL) | (mid << 32);
    uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    uint64_t shifted;
    if (neg) {
        lo = ~lo;
        hi = ~hi;
        lo += 1ULL;
        if (lo == 0)
            hi += 1ULL;
    }
    shifted = (lo >> 30) | (hi << 34);
    return sex48(shifted);
}

static uint64_t mul_shr30_u(uint64_t a, uint64_t b)
{
    uint64_t a0 = a & 0xffffffffULL, a1 = a >> 32;
    uint64_t b0 = b & 0xffffffffULL, b1 = b >> 32;
    uint64_t p0 = a0 * b0, p1 = a0 * b1, p2 = a1 * b0, p3 = a1 * b1;
    uint64_t mid = (p0 >> 32) + (p1 & 0xffffffffULL) + (p2 & 0xffffffffULL);
    uint64_t lo = (p0 & 0xffffffffULL) | (mid << 32);
    uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    return ((lo >> 30) | (hi << 34)) & ((1ULL << 34) - 1ULL);
}

static alu_w32 sfu_rcp(uint32_t x, int rm)
{
    alu_w32 r;
    if (((x >> 23) & 255u) == 0)
        x = x & 0x80000000u;
    r = alu_rtl_rcp_core(x, rm);
    if (((r.y >> 23) & 255u) == 0 && (r.y & 0x7fffffu) != 0) {
        r.y &= 0x80000000u;
        r.stat |= ALU_UF | ALU_NX;
    }
    return r;
}

/* exp 输入和输出均为 binary32 位型，内部严格采用 RTL 的 Q23/Q30。
 * 48 位缩放结果和 16 位 k 的截断发生在范围判定/打包的对应位置。
 * 特殊值覆盖普通路径结果及异常，不能用 libm exp 或宿主 float 代算。 */
static alu_w32 sfu_exp(uint32_t x, int rm)
{
    int nan = ((x >> 23) & 255u) == 255u && (x & 0x7fffffu) != 0;
    int snan = nan && (x & 0x400000u) == 0;
    int pinf = x == 0x7f800000u;
    int ninf = x == 0xff800000u;
    alu_w32 rd;
    int64_t q, sc, kq, frac;
    int k, over, under;
    uint32_t fracq, idx, rem;
    uint64_t base, remq, r2, r3, t1, t2, t3, poly, norm, sig;
    if (((x >> 23) & 255u) == 0)
        x = x & 0x80000000u;
    q = fp_to_q23(x);
    sc = smul_asr30(q, 1549082005LL);
    over = sc > (127LL << 23);
    under = sc < -(126LL << 23);
    /* RTL k_c 为 signed[15:0]，赋值时先截断，再符号扩展。
     * 定点缩放用乘法，避免 C11 中左移负数的未定义行为。 */
    k = (int)((uint64_t)asr64(sc, 23) & 0xffffu);
    if (k & 0x8000)
        k -= 65536;
    kq = (int64_t)k * (1LL << 23);
    frac = sc - kq;
    fracq = (uint32_t)frac & 0x7fffffu;
    idx = fracq >> 18;
    rem = fracq & 0x3ffffu;
    base = alu_ex2_base[idx & 31u];
    remq = ((uint64_t)rem << 7) & ((1ULL << 34) - 1ULL);
    r2 = mul_shr30_u(remq, remq);
    r3 = mul_shr30_u(r2, remq);
    t1 = mul_shr30_u(remq, 744261118ULL);
    t2 = mul_shr30_u(r2, 257941248ULL);
    t3 = mul_shr30_u(r3, 59597083ULL);
    poly = (1073741824ULL + t1 + t2 + t3) & ((1ULL << 34) - 1ULL);
    norm = mul_shr30_u(base, poly);
    sig = (norm & 0x7fffffffULL) << 25;
    rtl_round_pack(rm, 0, k, sig, 0, &rd);
    if (over) {
        rd.y = 0x7f800000u;
        rd.stat = ALU_OF | ALU_NX;
    } else if (under) {
        rd.y = 0;
        rd.stat = ALU_UF | ALU_NX;
    } else if (((rd.y >> 23) & 255u) == 0 && (rd.y & 0x7fffffu) != 0) {
        rd.y = 0;
        rd.stat |= ALU_UF | ALU_NX;
    }
    if (nan) {
        rd.y = 0x7fc00000u;
        rd.stat = snan ? ALU_NV : 0;
    } else if (ninf) {
        rd.y = 0;
        rd.stat = 0;
    } else if (pinf) {
        rd.y = 0x7f800000u;
        rd.stat = 0;
    }
    return rd;
}

static int64_t lg2_q(uint32_t x)
{
    int exp = (int)((x >> 23) & 255u) - 127;
    uint32_t idx = (x >> 17) & 63u;
    uint32_t rem = x & 0x1ffffu;
    uint64_t inv = alu_lg2_inv[idx];
    uint64_t base = alu_lg2_base[idx];
    uint64_t remq = ((uint64_t)rem << 7) & ((1ULL << 34) - 1ULL);
    uint64_t u = mul_shr30_u(remq, inv);
    uint64_t u2 = mul_shr30_u(u, u);
    uint64_t u3 = mul_shr30_u(u2, u);
    uint64_t t1 = mul_shr30_u(u, 1549082005ULL);
    uint64_t t2 = mul_shr30_u(u2, 774541002ULL);
    uint64_t t3 = mul_shr30_u(u3, 516360668ULL);
    int64_t corr = (int64_t)t1 - (int64_t)t2 + (int64_t)t3;
    uint64_t q = ((uint64_t)(int64_t)exp << 23) + base + (uint64_t)asr64(corr, 7);
    return sex48(q);
}

static alu_w32 sfu_log(uint32_t x, int rm)
{
    int sign = (int)(x >> 31);
    int expf = (int)((x >> 23) & 255u);
    int frac = (x & 0x7fffffu) != 0;
    int nan = expf == 255 && frac;
    int snan = nan && (x & 0x400000u) == 0;
    int inf = expf == 255 && !frac;
    int zero = expf == 0;
    int neg = sign && !zero;
    alu_w32 lg, ln;
    int64_t q, lq;
    if (nan || neg || zero || inf) {
        alu_w32 s;
        s.y = nan || neg ? 0x7fc00000u : (zero ? 0xff800000u : 0x7f800000u);
        s.stat = nan ? (snan ? ALU_NV : 0) : (neg ? ALU_NV : (zero ? ALU_DZ : 0));
        return s;
    }
    q = lg2_q(x);
    lg = q23_to_fp(q, rm);
    lq = smul_asr30(q, 744261118LL);
    ln = q23_to_fp(lq, rm);
    ln.stat = or5(lg.stat, ln.stat);
    if (((ln.y >> 23) & 255u) == 0 && (ln.y & 0x7fffffu) != 0) {
        ln.y &= 0x80000000u;
        ln.stat |= ALU_UF | ALU_NX;
    }
    return ln;
}

static alu_w32 flush_sub(alu_w32 r, uint32_t acc)
{
    if (((r.y >> 23) & 255u) == 0 && (r.y & 0x7fffffu) != 0) {
        r.y &= 0x80000000u;
        r.stat = or5(or5(r.stat, acc), ALU_UF | ALU_NX);
    } else {
        r.stat = or5(r.stat, acc);
    }
    return r;
}

static alu_w32 sfu_rsqrt(uint32_t x, int rm, int is_sqrt)
{
    int sign = (int)(x >> 31);
    int expf = (int)((x >> 23) & 255u);
    int frac = (x & 0x7fffffu) != 0;
    int nan = expf == 255 && frac;
    int snan = nan && (x & 0x400000u) == 0;
    int inf = expf == 255 && !frac;
    int zero = expf == 0;
    int neg = sign && !zero;
    uint32_t ftz = zero ? (x & 0x80000000u) : x;
    uint32_t absx = ftz & 0x7fffffffu;
    uint32_t seed = 0x5f375a86u - (absx >> 1);
    alu_w32 half, y0y0, hxy0, term0, y1, y1y1, hxy1, term1, y2, out;
    uint32_t acc;
    if (nan || neg || zero || inf) {
        alu_w32 s;
        if (nan || neg)
            s.y = 0x7fc00000u;
        else if (zero)
            s.y = is_sqrt ? (x & 0x80000000u) : ((uint32_t)sign << 31) | 0x7f800000u;
        else
            s.y = is_sqrt ? 0x7f800000u : 0u;
        s.stat = nan ? (snan ? ALU_NV : 0) : (neg ? ALU_NV : (zero && !is_sqrt ? ALU_DZ : 0));
        return s;
    }
    half = alu_rtl_fmul(absx, 0x3f000000u, rm);
    y0y0 = alu_rtl_fmul(seed, seed, rm);
    hxy0 = alu_rtl_fmul(half.y, y0y0.y, rm);
    term0 = alu_rtl_fsub(0x3fc00000u, hxy0.y, rm);
    y1 = alu_rtl_fmul(seed, term0.y, rm);
    y1y1 = alu_rtl_fmul(y1.y, y1.y, rm);
    hxy1 = alu_rtl_fmul(half.y, y1y1.y, rm);
    term1 = alu_rtl_fsub(0x3fc00000u, hxy1.y, rm);
    y2 = alu_rtl_fmul(y1.y, term1.y, rm);
    acc = half.stat | y0y0.stat | hxy0.stat | term0.stat | y1.stat |
          y1y1.stat | hxy1.stat | term1.stat | y2.stat;
    if (is_sqrt) {
        out = alu_rtl_fmul(ftz, y2.y, rm);
        acc |= out.stat;
    } else {
        out = y2;
    }
    return flush_sub(out, acc);
}

static alu_w32 sfu_sigmoid(uint32_t x, int rm)
{
    int sign = (int)(x >> 31);
    int nan = ((x >> 23) & 255u) == 255u && (x & 0x7fffffu) != 0;
    int snan = nan && (x & 0x400000u) == 0;
    uint32_t ftz = (((x >> 23) & 255u) == 0) ? (x & 0x80000000u) : x;
    int ge = !sign && (ftz & 0x7fffffffu) >= 0x41100000u;
    int le = sign && (ftz & 0x7fffffffu) >= 0x41100000u;
    alu_w32 e, add, r;
    uint32_t negx;
    if (nan || ge || le) {
        alu_w32 s;
        s.y = nan ? 0x7fc00000u : (ge ? 0x3f800000u : 0u);
        s.stat = nan ? (snan ? ALU_NV : 0) : 0;
        return s;
    }
    negx = ftz ^ 0x80000000u;
    e = sfu_exp(negx, rm);
    add = alu_rtl_fadd(0x3f800000u, e.y, rm);
    r = sfu_rcp(add.y, rm);
    return flush_sub(r, e.stat | add.stat);
}

static alu_w32 sfu_tanh(uint32_t x, int rm)
{
    int sign = (int)(x >> 31);
    int expf = (int)((x >> 23) & 255u);
    int nan = expf == 255 && (x & 0x7fffffu) != 0;
    int snan = nan && (x & 0x400000u) == 0;
    int inf = expf == 255 && (x & 0x7fffffu) == 0;
    int zero = expf == 0;
    uint32_t ftz = zero ? (x & 0x80000000u) : x;
    uint32_t absx = ftz & 0x7fffffffu;
    int sat = inf || (ftz & 0x7fffffffu) >= 0x40a00000u;
    alu_w32 m, e, den, num, r, g;
    if (nan || zero || sat) {
        alu_w32 s;
        /* RTL {sign, 8'h7f, 23'b0} 的阶码是 127，即同号 1。 */
        s.y = nan ? 0x7fc00000u : (zero ? (x & 0x80000000u) : ((uint32_t)sign << 31) | 0x3f800000u);
        s.stat = nan ? (snan ? ALU_NV : 0) : 0;
        return s;
    }
    m = alu_rtl_fmul(absx, 0x40000000u, rm);
    e = sfu_exp(m.y | 0x80000000u, rm);
    den = alu_rtl_fadd(0x3f800000u, e.y, rm);
    num = alu_rtl_fsub(0x3f800000u, e.y, rm);
    r = sfu_rcp(den.y, rm);
    g = alu_rtl_fmul(num.y, r.y, rm);
    g.y = ((uint32_t)sign << 31) | (g.y & 0x7fffffffu);
    return flush_sub(g, m.stat | e.stat | den.stat | num.stat | r.stat);
}

static alu_w32 sfu_erf(uint32_t x, int rm)
{
    int sign = (int)(x >> 31);
    int expf = (int)((x >> 23) & 255u);
    int nan = expf == 255 && (x & 0x7fffffu) != 0;
    int snan = nan && (x & 0x400000u) == 0;
    int inf = expf == 255 && (x & 0x7fffffu) == 0;
    int zero = expf == 0;
    uint32_t ftz = zero ? (x & 0x80000000u) : x;
    uint32_t absx = ftz & 0x7fffffffu;
    int sat = inf || (ftz & 0x7fffffffu) >= 0x40600000u;
    alu_w32 sq, pa, den, e, r, p0, p1, a, p2, b, p3, c, p4, d, g, fin;
    uint32_t acc;
    if (nan || zero || sat) {
        alu_w32 s;
        /* RTL 饱和值为同号 1，特殊分支覆盖内部多项式的异常位。 */
        s.y = nan ? 0x7fc00000u : (zero ? (x & 0x80000000u) : ((uint32_t)sign << 31) | 0x3f800000u);
        s.stat = nan ? (snan ? ALU_NV : 0) : 0;
        return s;
    }
    sq = alu_rtl_fmul(absx, absx, rm);
    pa = alu_rtl_fmul(absx, 0x3ea7ba05u, rm);
    den = alu_rtl_fadd(0x3f800000u, pa.y, rm);
    e = sfu_exp(sq.y | 0x80000000u, rm);
    r = sfu_rcp(den.y, rm);
    p0 = alu_rtl_fmul(0x3f87dc22u, r.y, rm);
    p1 = alu_rtl_fadd(p0.y, 0xbfba00e3u, rm);
    a = alu_rtl_fmul(p1.y, r.y, rm);
    p2 = alu_rtl_fadd(a.y, 0x3fb5f0e3u, rm);
    b = alu_rtl_fmul(p2.y, r.y, rm);
    p3 = alu_rtl_fadd(b.y, 0xbe91a98eu, rm);
    c = alu_rtl_fmul(p3.y, r.y, rm);
    p4 = alu_rtl_fadd(c.y, 0x3e827906u, rm);
    d = alu_rtl_fmul(p4.y, r.y, rm);
    g = alu_rtl_fmul(d.y, e.y, rm);
    fin = alu_rtl_fsub(0x3f800000u, g.y, rm);
    fin.y = ((uint32_t)sign << 31) | (fin.y & 0x7fffffffu);
    acc = sq.stat | pa.stat | den.stat | e.stat | r.stat | p0.stat | p1.stat |
          a.stat | p2.stat | b.stat | p3.stat | c.stat | p4.stat | d.stat | g.stat;
    return flush_sub(fin, acc);
}

/*
 * 目的：复现八条 upu_sfu_*_pipe 的标量数值数据流。
 * 输入：op=0..7，x 为 binary32 位型，rm=0..3。
 * 输出：y 及五位异常；次正规冲零和各级异常相或按 RTL 分支处理。
 * 时序：本函数没有流水寄存器，接受/延迟由 alu_issue.h 辅助接口描述。
 */
alu_w32 alu_sfu_alg(int op, uint32_t x, int rm)
{
    switch (op) {
    case ALU_SFU_RCP: return sfu_rcp(x, rm);
    case ALU_SFU_RSQRT: return sfu_rsqrt(x, rm, 0);
    case ALU_SFU_SQRT: return sfu_rsqrt(x, rm, 1);
    case ALU_SFU_EXP: return sfu_exp(x, rm);
    case ALU_SFU_LOG: return sfu_log(x, rm);
    case ALU_SFU_TANH: return sfu_tanh(x, rm);
    case ALU_SFU_SIGMOID: return sfu_sigmoid(x, rm);
    default: return sfu_erf(x, rm);
    }
}

/* 兼容入口：沿用历史签名，没有 rm 参数，固定使用 RNE。
 * 结果和异常位均来自当前 RTL 算法；不调用 libm。 */
alu_w32 alu_sfu_math(int op, uint32_t x)
{
    return alu_sfu_alg(op, x, ALU_RM_RNE);
}

uint32_t alu_fp_ulp(uint32_t a, uint32_t b)
{
    uint32_t oa, ob;
    if (((a >> 23) & 255u) == 255u && (a & 0x7fffffu))
        return 0xffffffffu;
    if (((b >> 23) & 255u) == 255u && (b & 0x7fffffu))
        return 0xffffffffu;
    if ((a & 0x7fffffffu) == 0 && (b & 0x7fffffffu) == 0)
        return 0;
    oa = (a >> 31) ? (~a & 0xffffffffu) : (a | 0x80000000u);
    ob = (b >> 31) ? (~b & 0xffffffffu) : (b | 0x80000000u);
    return oa > ob ? oa - ob : ob - oa;
}

static const uint32_t cordic_atan[20] = {
    0x20000000u, 0x12e4051eu, 0x09fb385bu, 0x051111d4u, 0x028b0d43u, 0x0145d7e1u,
    0x00a2f61eu, 0x00517c55u, 0x0028be53u, 0x00145f2fu, 0x000a2f98u, 0x000517ccu,
    0x00028be6u, 0x000145f3u, 0x0000a2fau, 0x0000517du, 0x000028beu, 0x0000145fu,
    0x00000a30u, 0x00000518u
};

static int32_t sex_bits(uint32_t v, int bits)
{
    uint32_t m = (bits == 32) ? 0xffffffffu : ((1u << bits) - 1u);
    v &= m;
    if (v & (1u << (bits - 1)))
        return (int32_t)((int64_t)v - (1LL << bits));
    return (int32_t)v;
}

static int32_t asr32(int32_t v, int n)
{
    if (n <= 0)
        return v;
    if (n >= 31)
        return v < 0 ? -1 : 0;
    if (v >= 0)
        return v >> n;
    return sex_bits(~((~((uint32_t)v)) >> n), 32);
}

static uint32_t pack_q15(int32_t value)
{
    uint32_t raw = (uint32_t)value & 0xffffffu;
    int32_t rounded = asr32(sex_bits(raw, 24), 7);
    if ((raw & 0x40u) && ((raw & 0x3fu) || (rounded & 1)))
        rounded += 1;
    if (rounded > 32767)
        return 0x7fffu;
    if (rounded < -32768)
        return 0x8000u;
    return (uint32_t)rounded & 0xffffu;
}

/*
 * 目的：复现 upu_cordic_sincos_pipe 的 20 次整数旋转与打包。
 * 输入：phase 的补码值乘 pi/2^31；所有 32 位相位编码都有效。
 * 输出：{sin_Q1.15,cos_Q1.15}，stat={0,result[31],result==0}。
 * 位宽：x/y 每次截为 24 位；z 按 32 位回绕；打包 ties-to-even 后饱和。
 */
alu_w32 alu_cordic_alg(uint32_t phase)
{
    int32_t z0 = sex_bits(phase, 32);
    int folded = z0 >= 0x40000000 || z0 < -0x40000000;
    int32_t x = folded ? -2547003 : 2547003;
    int32_t y = 0;
    uint32_t z = folded ? (phase + 0x80000000u) : phase;
    int i;
    alu_w32 r;
    for (i = 0; i < 20; ++i) {
        int32_t xs = sex_bits((uint32_t)x, 24);
        int32_t ys = sex_bits((uint32_t)y, 24);
        int32_t zs = sex_bits(z, 32);
        if (zs >= 0) {
            x = xs - asr32(ys, i);
            y = ys + asr32(xs, i);
            z -= cordic_atan[i];
        } else {
            x = xs + asr32(ys, i);
            y = ys - asr32(xs, i);
            z += cordic_atan[i];
        }
        x &= 0xffffff;
        y &= 0xffffff;
    }
    r.y = (pack_q15(y) << 16) | pack_q15(x);
    r.stat = ((r.y >> 31) << 1) | (uint32_t)(r.y == 0);
    return r;
}

/* 兼容入口：含 stat，与整数 CORDIC 的 RTL 算法完全相同。 */
alu_w32 alu_cordic_math(uint32_t phase)
{
    return alu_cordic_alg(phase);
}

uint32_t alu_q15_ulps(uint32_t alg_pack, uint32_t math_pack)
{
    uint32_t ds, dc;
    int32_t as = sex_bits(alg_pack >> 16, 16);
    int32_t ac = sex_bits(alg_pack & 0xffffu, 16);
    int32_t ms = sex_bits(math_pack >> 16, 16);
    int32_t mc = sex_bits(math_pack & 0xffffu, 16);
    ds = (uint32_t)(as > ms ? as - ms : ms - as);
    dc = (uint32_t)(ac > mc ? ac - mc : mc - ac);
    return ds > dc ? ds : dc;
}
