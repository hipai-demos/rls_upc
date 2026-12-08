/* upt0 program for official matrix_test, N from mat_params.
 * Ten phases, same order as core_matrix.c. s16 data, s32 accumulators.
 * cpu0 calls upu_core_bench_matrix once per list item of type 1.
 * A is updated in place and restored by the last add.
 */
#include "coremark.h"

static ee_s16 s16_wrap(int x)
{
	return (ee_s16)x;
}

static ee_s32 bit_extract(ee_s32 x, int from, int to)
{
	unsigned mask = (~(0xFFFFFFFFu << to)) & 0xFFFFFFFFu;
	return (ee_s32)((x >> from) & (ee_s32)mask);
}

static ee_s16 matrix_big(ee_s16 x)
{
	return (ee_s16)(0xF000 | ((unsigned)x & 0xFFFFu));
}

static void upu_add_const(ee_u32 n, ee_s16 *a, ee_s16 val)
{
	ee_u32 i;
	for (i = 0; i < n * n; i++)
		a[i] = s16_wrap(a[i] + val);
}

static void upu_mul_const(ee_u32 n, ee_s32 *c, const ee_s16 *a, ee_s16 val)
{
	ee_u32 i;
	for (i = 0; i < n * n; i++)
		c[i] = (ee_s32)a[i] * (ee_s32)val;
}

static void upu_mul_vect(ee_u32 n, ee_s32 *c, const ee_s16 *a, const ee_s16 *b)
{
	ee_u32 i, j;
	for (i = 0; i < n; i++) {
		ee_s32 acc = 0;
		for (j = 0; j < n; j++)
			acc += (ee_s32)a[i * n + j] * (ee_s32)b[j];
		c[i] = acc;
	}
}

static void upu_mul_matrix(ee_u32 n, ee_s32 *c, const ee_s16 *a, const ee_s16 *b)
{
	ee_u32 i, j, k;
	for (i = 0; i < n; i++) {
		for (j = 0; j < n; j++) {
			ee_s32 acc = 0;
			for (k = 0; k < n; k++)
				acc += (ee_s32)a[i * n + k] * (ee_s32)b[k * n + j];
			c[i * n + j] = acc;
		}
	}
}

static void upu_mul_bitextract(ee_u32 n, ee_s32 *c, const ee_s16 *a, const ee_s16 *b)
{
	ee_u32 i, j, k;
	for (i = 0; i < n; i++) {
		for (j = 0; j < n; j++) {
			ee_s32 acc = 0;
			for (k = 0; k < n; k++) {
				ee_s32 tmp = (ee_s32)a[i * n + k] * (ee_s32)b[k * n + j];
				acc += bit_extract(tmp, 2, 4) * bit_extract(tmp, 5, 7);
			}
			c[i * n + j] = acc;
		}
	}
}

static ee_s16 upu_matrix_sum(ee_u32 n, const ee_s32 *c, ee_s16 clipval)
{
	ee_s32 tmp = 0, prev = 0;
	ee_s16 ret = 0;
	ee_u32 i;
	for (i = 0; i < n * n; i++) {
		ee_s32 cur = c[i];
		tmp += cur;
		if (tmp > clipval) {
			ret = s16_wrap(ret + 10);
			tmp = 0;
		} else {
			ret = s16_wrap(ret + (cur > prev ? 1 : 0));
		}
		prev = cur;
	}
	return ret;
}

static ee_s16 upu_matrix_test(ee_u32 n, ee_s32 *c, ee_s16 *a, ee_s16 *b, ee_s16 val)
{
	ee_s16 clip = matrix_big(val);
	ee_u16 crc = 0;

	upu_add_const(n, a, val);
	upu_mul_const(n, c, a, val);
	crc = crc16(upu_matrix_sum(n, c, clip), crc);
	upu_mul_vect(n, c, a, b);
	crc = crc16(upu_matrix_sum(n, c, clip), crc);
	upu_mul_matrix(n, c, a, b);
	crc = crc16(upu_matrix_sum(n, c, clip), crc);
	upu_mul_bitextract(n, c, a, b);
	crc = crc16(upu_matrix_sum(n, c, clip), crc);
	upu_add_const(n, a, s16_wrap(-val));
	return (ee_s16)crc;
}

ee_u16 upu_core_bench_matrix(mat_params *p, ee_s16 seed, ee_u16 crc)
{
	ee_s16 inner = upu_matrix_test(p->N, (ee_s32 *)p->C, (ee_s16 *)p->A,
				       (ee_s16 *)p->B, (ee_s16)seed);
	return crc16(inner, crc);
}
