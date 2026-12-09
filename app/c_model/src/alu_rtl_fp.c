#include "alu_model.h"
#include "alu_lut.h"
#include <string.h>

typedef struct {
    uint64_t lo;
    uint64_t hi;
} w128;

static uint32_t ovf_bits(int rm, int sign)
{
    uint32_t mag;
    if (rm == ALU_RM_RTZ)
        mag = 0x7f7fffffu;
    else if (rm == ALU_RM_RUP)
        mag = sign ? 0x7f7fffffu : 0x7f800000u;
    else if (rm == ALU_RM_RDN)
        mag = sign ? 0x7f800000u : 0x7f7fffffu;
    else
        mag = 0x7f800000u;
    return ((uint32_t)sign << 31) | mag;
}

/*
 * 目的：复现 upu_fpu_round_pack 的最终舍入和异常。
 * 输入：rm=0..3；sign=0/1；exp_work 为非偏置指数；sig_work 取低 56 位。
 * 输出：binary32 位型及 OF/UF/NX，调用前级负责 NV/DZ 和特殊值覆盖。
 * 位宽：主尾数 24 位，bit31 为 guard，低 31 位和 sticky 合成 tail。
 * 下溢：先按 RTL 右移，再按舍入后的阶码与 inexact 判断。
 */
void rtl_round_pack(int rm, int sign, int exp_work, uint64_t sig_work, int sticky, alu_w32 *o)
{
    int overflow = 0, underflow = 0, inexact = 0;
    int exp_field = 0;
    o->y = (uint32_t)(sign & 1) << 31;
    o->stat = 0;
    sig_work &= (1ULL << 56) - 1ULL;
    if (sig_work != 0 || sticky) {
        if (exp_work > 127) {
            overflow = 1;
            inexact = 1;
            o->y = ovf_bits(rm, sign);
        } else {
            uint32_t sig_main, sig_round;
            int guard, tail, inc;
            if (exp_work < -126) {
                int sh = -126 - exp_work;
                if (sh >= 56) {
                    if (sig_work)
                        sticky = 1;
                    sig_work = 0;
                } else if (sh > 0) {
                    if (sig_work & ((1ULL << sh) - 1ULL))
                        sticky = 1;
                    sig_work >>= sh;
                }
                exp_field = 0;
            } else {
                exp_field = exp_work + 127;
            }
            guard = (int)((sig_work >> 31) & 1ULL);
            tail = ((sig_work & 0x7fffffffULL) != 0) || sticky;
            inexact = guard || tail;
            sig_main = (uint32_t)((sig_work >> 32) & 0xffffffULL);
            if (rm == ALU_RM_RNE)
                inc = guard && (tail || (sig_main & 1u));
            else if (rm == ALU_RM_RTZ)
                inc = 0;
            else if (rm == ALU_RM_RUP)
                inc = (!sign) && inexact;
            else
                inc = sign && inexact;
            sig_round = sig_main + (uint32_t)inc;
            if (exp_field == 0) {
                if (sig_round & 0x800000u)
                    o->y = ((uint32_t)sign << 31) | (1u << 23) | (sig_round & 0x7fffffu);
                else
                    o->y = ((uint32_t)sign << 31) | (sig_round & 0x7fffffu);
            } else {
                int exp_w = exp_field;
                if (sig_round & 0x1000000u) {
                    exp_w = exp_field + 1;
                    sig_round = (sig_round >> 1) & 0xffffffu;
                }
                if (exp_w >= 255) {
                    overflow = 1;
                    inexact = 1;
                    o->y = ovf_bits(rm, sign);
                } else {
                    o->y = ((uint32_t)sign << 31) | ((uint32_t)exp_w << 23) | (sig_round & 0x7fffffu);
                }
            }
            if (!overflow)
                underflow = inexact && (((o->y >> 23) & 0xffu) == 0);
        }
    }
    o->stat = (overflow ? ALU_OF : 0) | (underflow ? ALU_UF : 0) | (inexact ? ALU_NX : 0);
}

static int lead_low(uint32_t sig, int nbits)
{
    int i, lead = 0;
    for (i = 0; i < nbits; ++i)
        if ((sig >> i) & 1u)
            lead = i;
    return lead;
}

static void norm_sig(uint32_t *sig, int *exp, uint32_t frac, int exp_field)
{
    if (exp_field == 0) {
        *sig = frac;
        *exp = -126;
        if (frac != 0) {
            int lead = lead_low(frac, 24);
            int sh = 23 - lead;
            *sig = frac << sh;
            *exp = -126 - sh;
        }
    } else {
        *sig = 0x800000u | frac;
        *exp = exp_field - 127;
    }
}

static void classify(uint32_t x, int *sign, int *nan, int *snan, int *inf, int *zero, int *exp, uint32_t *sig)
{
    uint32_t e = (x >> 23) & 255u;
    uint32_t f = x & 0x7fffffu;
    *sign = (int)(x >> 31);
    *nan = e == 255u && f != 0;
    *snan = *nan && (f & 0x400000u) == 0;
    *inf = e == 255u && f == 0;
    *zero = e == 0 && f == 0;
    norm_sig(sig, exp, e == 0 ? f : (0x800000u | f), (int)e);
    if (e == 0 && f == 0) {
        *sig = 0;
        *exp = -126;
    }
}

static alu_w32 addsub_rtl(uint32_t a, uint32_t b, int sub, int rm)
{
    int as, bs0, an, bn, asn, bsn, ai, bi, az, bz, aexp, bexp;
    uint32_t asig, bsig;
    int bsign;
    alu_w32 sp, rd;
    classify(a, &as, &an, &asn, &ai, &az, &aexp, &asig);
    classify(b, &bs0, &bn, &bsn, &bi, &bz, &bexp, &bsig);
    bsign = bs0 ^ (sub ? 1 : 0);
    sp.y = 0;
    sp.stat = 0;
    if (an || bn) {
        sp.y = 0x7fc00000u;
        sp.stat = (asn || bsn) ? ALU_NV : 0;
        return sp;
    }
    if (ai && bi && as != bsign) {
        sp.y = 0x7fc00000u;
        sp.stat = ALU_NV;
        return sp;
    }
    if (ai) {
        sp.y = ((uint32_t)as << 31) | 0x7f800000u;
        sp.stat = 0;
        return sp;
    }
    if (bi) {
        sp.y = ((uint32_t)bsign << 31) | 0x7f800000u;
        sp.stat = 0;
        return sp;
    }
    if (az && bz) {
        int s;
        if (as && bsign)
            s = 1;
        else if (rm == ALU_RM_RDN && (as || bsign))
            s = 1;
        else
            s = 0;
        sp.y = (uint32_t)s << 31;
        sp.stat = 0;
        return sp;
    }
    if (az) {
        sp.y = ((uint32_t)bsign << 31) | (b & 0x7fffffffu);
        sp.stat = 0;
        return sp;
    }
    if (bz) {
        sp.y = a;
        sp.stat = 0;
        return sp;
    }
    {
        int lsign, ssign, lexp, sexp, sticky = 0, i;
        uint32_t lsig, ssig;
        uint64_t large, small, sum;
        int exp_diff;
        if (aexp > bexp || (aexp == bexp && asig >= bsig)) {
            lsign = as; lexp = aexp; lsig = asig;
            ssign = bsign; sexp = bexp; ssig = bsig;
        } else {
            lsign = bsign; lexp = bexp; lsig = bsig;
            ssign = as; sexp = aexp; ssig = asig;
        }
        exp_diff = lexp - sexp;
        large = (uint64_t)lsig << 32;
        small = (uint64_t)ssig << 32;
        if (exp_diff >= 56) {
            if (small)
                sticky = 1;
            small = 0;
        } else if (exp_diff > 0) {
            for (i = 0; i < exp_diff; ++i)
                if ((small >> i) & 1ULL)
                    sticky = 1;
            small >>= exp_diff;
        }
        sum = (lsign == ssign) ? (large + small) : (large - small);
        if (sum == 0) {
            rtl_round_pack(rm, rm == ALU_RM_RDN, -126, 0, 0, &rd);
            return rd;
        }
        if (sum & (1ULL << 56)) {
            rtl_round_pack(rm, lsign, lexp + 1, sum >> 1, sticky || (sum & 1ULL), &rd);
            return rd;
        }
        {
            int lead = 0, sh;
            for (i = 0; i < 56; ++i)
                if ((sum >> i) & 1ULL)
                    lead = i;
            sh = 55 - lead;
            rtl_round_pack(rm, lsign, lexp - sh, (sum << sh) & ((1ULL << 56) - 1ULL), sticky, &rd);
            return rd;
        }
    }
}

alu_w32 alu_rtl_fadd(uint32_t a, uint32_t b, int rm) { return addsub_rtl(a, b, 0, rm); }
alu_w32 alu_rtl_fsub(uint32_t a, uint32_t b, int rm) { return addsub_rtl(a, b, 1, rm); }

static void mul_raw(uint32_t a, uint32_t b,
                    int *ps, int *an, int *bn, int *asn, int *bsn, int *ai, int *bi,
                    int *az, int *bz, int *pzero, int *pinf,
                    uint64_t *product, int *plead, int *pexp)
{
    int as, bs, aexp, bexp;
    uint32_t asig, bsig;
    uint64_t prod;
    int i, lead = 0;
    classify(a, &as, an, asn, ai, az, &aexp, &asig);
    classify(b, &bs, bn, bsn, bi, bz, &bexp, &bsig);
    *ps = as ^ bs;
    *pzero = *az || *bz;
    *pinf = *ai || *bi;
    prod = (uint64_t)asig * bsig;
    *product = prod;
    for (i = 0; i < 48; ++i)
        if ((prod >> i) & 1ULL)
            lead = i;
    *plead = lead;
    if (prod != 0 && !*pzero)
        *pexp = aexp + bexp + lead - 46;
    else
        *pexp = -126;
}

static alu_w32 mul_from_raw(int rm, int ps, int an, int bn, int asn, int bsn,
                            int ai, int bi, int az, int bz, int pzero, int pinf,
                            uint64_t product, int plead, int pexp)
{
    alu_w32 sp, rd;
    if (an || bn) {
        sp.y = 0x7fc00000u;
        sp.stat = (asn || bsn) ? ALU_NV : 0;
        return sp;
    }
    if ((ai && bz) || (bi && az)) {
        sp.y = 0x7fc00000u;
        sp.stat = ALU_NV;
        return sp;
    }
    if (pinf) {
        sp.y = ((uint32_t)ps << 31) | 0x7f800000u;
        sp.stat = 0;
        return sp;
    }
    if (pzero) {
        sp.y = (uint32_t)ps << 31;
        sp.stat = 0;
        return sp;
    }
    {
        uint64_t wide = product << 8;
        int pshift = 47 - (plead & 63);
        uint64_t sig = (wide << pshift) & ((1ULL << 56) - 1ULL);
        rtl_round_pack(rm, ps, pexp, sig, 0, &rd);
        return rd;
    }
}

alu_w32 alu_rtl_fmul(uint32_t a, uint32_t b, int rm)
{
    int ps, an, bn, asn, bsn, ai, bi, az, bz, pz, pi, lead, exp;
    uint64_t prod;
    mul_raw(a, b, &ps, &an, &bn, &asn, &bsn, &ai, &bi, &az, &bz, &pz, &pi, &prod, &lead, &exp);
    return mul_from_raw(rm, ps, an, bn, asn, bsn, ai, bi, az, bz, pz, pi, prod, lead, exp);
}

static int w_or(w128 a)
{
    return a.lo != 0 || a.hi != 0;
}

static w128 w_shl(w128 a, int n)
{
    w128 r;
    if (n <= 0) return a;
    if (n >= 128) { r.lo = 0; r.hi = 0; return r; }
    if (n >= 64) {
        r.lo = 0;
        r.hi = a.lo << (n - 64);
    } else {
        r.lo = a.lo << n;
        r.hi = (a.hi << n) | (a.lo >> (64 - n));
    }
    return r;
}

static int w_bit(w128 a, int i)
{
    if (i < 0 || i >= 128) return 0;
    if (i < 64) return (int)((a.lo >> i) & 1ULL);
    return (int)((a.hi >> (i - 64)) & 1ULL);
}

static w128 w_shr_sticky(w128 a, int n, int *sticky)
{
    w128 r;
    int i;
    if (n <= 0) return a;
    if (n >= 113) {
        if (w_or(a))
            *sticky = 1;
        r.lo = 0; r.hi = 0;
        return r;
    }
    for (i = 0; i < n; ++i)
        if (w_bit(a, i))
            *sticky = 1;
    if (n >= 64) {
        r.lo = a.hi >> (n - 64);
        r.hi = 0;
    } else {
        r.lo = (a.lo >> n) | (a.hi << (64 - n));
        r.hi = a.hi >> n;
    }
    r.hi &= (1ULL << (113 - 64)) - 1ULL;
    return r;
}

static int w_cmp(w128 a, w128 b)
{
    if (a.hi != b.hi) return a.hi > b.hi ? 1 : -1;
    if (a.lo != b.lo) return a.lo > b.lo ? 1 : -1;
    return 0;
}

static w128 w_add(w128 a, w128 b)
{
    w128 r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo);
    return r;
}

static w128 w_sub(w128 a, w128 b)
{
    w128 r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo);
    return r;
}

/*
 * 目的：复现当前 FMA 核的有限位宽累加，不用理想 IEEE FMA 替换。
 * 输入：a/b/c 为 binary32 位型，rm=0..3。
 * 输出：32 位结果和 {NV,DZ,OF,UF,NX}。
 * RTL：upu_fpu_fma_accum_core / upu_fpu_fma_pipe。
 * 角点：零乘积仍带指数 -126；指数差为 8 位；累加通路为 113 位。
 */
alu_w32 alu_rtl_ffma(uint32_t a, uint32_t b, uint32_t c, int rm)
{
    int ps, an, bn, asn, bsn, ai, bi, az, bz, pz, pi, plead, pexp;
    int cs, cn, csn, ci, cz, cexp;
    uint32_t csig;
    uint64_t prod;
    alu_w32 sp, rd;
    w128 prod_ext, c_ext, large, small, sum;
    int lsign, ssign, lexp, sexp, sticky = 0, diff, i, lead = 0;
    mul_raw(a, b, &ps, &an, &bn, &asn, &bsn, &ai, &bi, &az, &bz, &pz, &pi, &prod, &plead, &pexp);
    classify(c, &cs, &cn, &csn, &ci, &cz, &cexp, &csig);
    if (an || bn || cn) {
        sp.y = 0x7fc00000u;
        sp.stat = (asn || bsn || csn) ? ALU_NV : 0;
        return sp;
    }
    if ((ai && bz) || (bi && az)) {
        sp.y = 0x7fc00000u;
        sp.stat = ALU_NV;
        return sp;
    }
    if (pi && ci && ps != cs) {
        sp.y = 0x7fc00000u;
        sp.stat = ALU_NV;
        return sp;
    }
    if (pi) {
        sp.y = ((uint32_t)ps << 31) | 0x7f800000u;
        sp.stat = 0;
        return sp;
    }
    if (ci) {
        sp.y = ((uint32_t)cs << 31) | 0x7f800000u;
        sp.stat = 0;
        return sp;
    }
    memset(&prod_ext, 0, sizeof prod_ext);
    memset(&c_ext, 0, sizeof c_ext);
    if (prod != 0 && !pz) {
        int sh = 111 - plead;
        w128 p;
        p.lo = prod;
        p.hi = 0;
        prod_ext = w_shl(p, sh);
        prod_ext.hi &= (1ULL << (112 - 64)) - 1ULL;
    }
    if (!cz) {
        w128 t;
        t.lo = csig;
        t.hi = 0;
        c_ext = w_shl(t, 88);
    }
    if (pexp > cexp || (pexp == cexp && w_cmp(prod_ext, c_ext) >= 0)) {
        large = prod_ext; lexp = pexp; lsign = ps;
        small = c_ext; sexp = cexp; ssign = cs;
    } else {
        large = c_ext; lexp = cexp; lsign = cs;
        small = prod_ext; sexp = pexp; ssign = ps;
    }
    /* RTL 对应：upu_fpu_fma_{accum_core,pipe}.exp_diff[7:0]。
     * 指数差先按 8 位截断，再决定是否移出整个 113 位尾数。
     * 这也保留当前 RTL 在指数差 >=256 时的回绕行为。 */
    diff = (lexp - sexp) & 255;
    if (diff >= 113) {
        if (w_or(small)) sticky = 1;
        small.lo = 0; small.hi = 0;
    } else if (diff > 0) {
        small = w_shr_sticky(small, diff, &sticky);
        if (sticky)
            small.lo |= 1ULL;
    }
    large.hi &= (1ULL << 49) - 1ULL;
    small.hi &= (1ULL << 49) - 1ULL;
    sum = (lsign == ssign) ? w_add(large, small) : w_sub(large, small);
    sum.hi &= (1ULL << 49) - 1ULL;
    if (!w_or(sum)) {
        rtl_round_pack(rm, rm == ALU_RM_RDN, -126, 0, 0, &rd);
        return rd;
    }
    for (i = 0; i < 113; ++i)
        if (w_bit(sum, i))
            lead = i;
    if (lead > 111) {
        uint64_t sig = ((sum.lo >> 57) | (sum.hi << 7)) & ((1ULL << 56) - 1ULL);
        int st = (sum.lo & ((1ULL << 57) - 1ULL)) != 0;
        rtl_round_pack(rm, lsign, lexp + 1, sig, st, &rd);
        return rd;
    }
    {
        int nsh = 111 - lead;
        uint64_t sig;
        int pst;
        sum = w_shl(sum, nsh);
        sum.hi &= (1ULL << 49) - 1ULL;
        sig = ((sum.lo >> 56) | (sum.hi << 8)) & ((1ULL << 56) - 1ULL);
        pst = (sum.lo & ((1ULL << 56) - 1ULL)) != 0;
        rtl_round_pack(rm, lsign, lexp - nsh, sig, pst, &rd);
        return rd;
    }
}

alu_w32 alu_rtl_fdiv(uint32_t a, uint32_t b, int rm)
{
    int as, bs, an, bn, asn, bsn, ai, bi, az, bz, aexp, bexp;
    uint32_t asig, bsig;
    alu_w32 rd;
    classify(a, &as, &an, &asn, &ai, &az, &aexp, &asig);
    classify(b, &bs, &bn, &bsn, &bi, &bz, &bexp, &bsig);
    if (an || bn) {
        rd.y = 0x7fc00000u;
        rd.stat = (asn || bsn) ? ALU_NV : 0;
        return rd;
    }
    if ((az && bz) || (ai && bi)) {
        rd.y = 0x7fc00000u;
        rd.stat = ALU_NV;
        return rd;
    }
    if (ai) {
        rd.y = ((uint32_t)(as ^ bs) << 31) | 0x7f800000u;
        rd.stat = 0;
        return rd;
    }
    if (bz) {
        rd.y = ((uint32_t)(as ^ bs) << 31) | 0x7f800000u;
        rd.stat = ALU_DZ;
        return rd;
    }
    if (bi || az) {
        rd.y = (uint32_t)(as ^ bs) << 31;
        rd.stat = 0;
        return rd;
    }
    {
        int dexp = aexp - bexp;
        uint32_t num = asig, den = bsig;
        uint64_t q = 1ULL << 56;
        uint32_t rem, div1, div2, div3;
        int i;
        if (asig < bsig) {
            num = asig << 1;
            dexp -= 1;
        }
        rem = num - den;
        div1 = den;
        div2 = den << 1;
        div3 = div2 + div1;
        for (i = 0; i < 28; ++i) {
            uint32_t trial = (rem << 2) & 0x7ffffffu;
            uint32_t digit;
            if (trial >= div3) { digit = 3; rem = trial - div3; }
            else if (trial >= div2) { digit = 2; rem = trial - div2; }
            else if (trial >= div1) { digit = 1; rem = trial - div1; }
            else { digit = 0; rem = trial; }
            q |= (uint64_t)(digit >> 1) << (55 - 2 * i);
            q |= (uint64_t)(digit & 1u) << (54 - 2 * i);
            rem &= 0x7ffffffu;
        }
        rtl_round_pack(rm, as ^ bs, dexp, (q >> 1) & ((1ULL << 56) - 1ULL),
                       (int)((q & 1ULL) || rem != 0), &rd);
        return rd;
    }
}

static uint64_t mul_shr30(uint64_t a, uint64_t b)
{
    uint64_t a0 = a & 0xffffffffULL, a1 = a >> 32;
    uint64_t b0 = b & 0xffffffffULL, b1 = b >> 32;
    uint64_t p0 = a0 * b0;
    uint64_t p1 = a0 * b1;
    uint64_t p2 = a1 * b0;
    uint64_t p3 = a1 * b1;
    uint64_t mid = (p0 >> 32) + (p1 & 0xffffffffULL) + (p2 & 0xffffffffULL);
    uint64_t lo = (p0 & 0xffffffffULL) | (mid << 32);
    uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    return ((lo >> 30) | (hi << 34)) & ((1ULL << 34) - 1ULL);
}

alu_w32 alu_rtl_rcp_core(uint32_t a, int rm)
{
    int sign, nan, snan, inf, zero, exp;
    uint32_t sig;
    alu_w32 rd;
    classify(a, &sign, &nan, &snan, &inf, &zero, &exp, &sig);
    if (nan) {
        rd.y = 0x7fc00000u;
        rd.stat = snan ? ALU_NV : 0;
        return rd;
    }
    if (zero) {
        rd.y = ((uint32_t)sign << 31) | 0x7f800000u;
        rd.stat = ALU_DZ;
        return rd;
    }
    if (inf) {
        rd.y = (uint32_t)sign << 31;
        rd.stat = 0;
        return rd;
    }
    {
        uint64_t m = ((uint64_t)sig << 7) & ((1ULL << 34) - 1ULL);
        uint64_t seed = alu_rcp_seed[(sig >> 18) & 31u];
        uint64_t mx0 = mul_shr30(m, seed);
        uint64_t x1 = mul_shr30(seed, (1ULL << 31) - mx0);
        uint64_t mx1 = mul_shr30(m, x1);
        uint64_t x2 = mul_shr30(x1, (1ULL << 31) - mx1);
        uint64_t norm;
        int rexp;
        uint64_t pack_sig;
        if (x2 >= (1ULL << 30)) {
            norm = x2;
            rexp = -exp;
        } else {
            norm = (x2 << 1) & ((1ULL << 34) - 1ULL);
            rexp = -exp - 1;
        }
        pack_sig = (norm & 0x7fffffffULL) << 25;
        rtl_round_pack(rm, sign, rexp, pack_sig, 0, &rd);
        return rd;
    }
}
