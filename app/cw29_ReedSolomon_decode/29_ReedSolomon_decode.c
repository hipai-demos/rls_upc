#include "cw_int.h"

/* RS(15,11) syndrome check and single-symbol correction over GF(16).
 * Returns 0 if the code is clean, 1 if one symbol was corrected, -1 otherwise.
 */

#define CW_RS_N 15

static uint8_t gf16_exp[32];
static uint8_t gf16_log[16];
static int gf16_ready = 0;

static void gf16_init(void)
{
    int i;
    if (gf16_ready) return;
    gf16_exp[0] = 1;
    for (i = 1; i < 15; i++) {
        int v = gf16_exp[i - 1] << 1;
        if (v & 0x10) v ^= 0x13;
        gf16_exp[i] = (uint8_t)(v & 0xF);
    }
    for (i = 15; i < 32; i++) gf16_exp[i] = gf16_exp[i - 15];
    gf16_log[0] = 0xFF;
    for (i = 0; i < 15; i++) gf16_log[gf16_exp[i]] = (uint8_t)i;
    gf16_ready = 1;
}

static uint8_t gf16_mul(uint8_t a, uint8_t b)
{
    if (!a || !b) return 0;
    return gf16_exp[gf16_log[a] + gf16_log[b]];
}

static uint8_t gf16_div(uint8_t a, uint8_t b)
{
    if (!a) return 0;
    return gf16_exp[(gf16_log[a] + 15 - gf16_log[b]) % 15];
}

int32_t ReedSolomon_decode(uint8_t *code)
{
    uint8_t syn[4];
    int i, j, errors = 0;

    gf16_init();
    for (i = 0; i < 4; i++) {
        uint8_t s = 0, a = gf16_exp[i + 1], x = 1;
        for (j = 0; j < CW_RS_N; j++) {
            s ^= gf16_mul(code[j], x);
            x = gf16_mul(x, a);
        }
        syn[i] = s;
        if (s) errors = 1;
    }
    if (!errors) return 0;

    if (syn[0]) {
        uint8_t X = gf16_div(syn[1], syn[0]);
        uint8_t Y = syn[0];
        int loc = -1;
        uint8_t p = 1;
        for (i = 0; i < CW_RS_N; i++) {
            if (p == X) { loc = i; break; }
            p = gf16_mul(p, gf16_exp[1]);
        }
        if (loc >= 0) {
            code[loc] ^= Y;
            return 1;
        }
    }
    return -1;
}
