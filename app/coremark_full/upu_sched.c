/* UPU schedule for one official matrix_test, N = 9.
 * upt0 hevy upu0 does one arithmetic result per steady cycle (M1 measured II = 1,
 * 256 results, e2e 283, so the pipe fill is 27 cycles). Each kernel launch
 * pays that fill. Ten launches:
 *   add, mul_const, sum, mul_vect, sum, mul_matrix, sum, bitextract, sum, add undo.
 * Elementwise and mul_vect are N*N ops. The two matrix products are N*N*N ops.
 * bitextract stays II = 1: the shift/mul chain is pipelined, the accumulator
 * add is the only recurrence.
 * cpu0 issues the call and waits. A and B stay in upt0 UDM after init.
 */
#include <stdint.h>

#define UPU_MAT_N        9
#define UPU_PIPE_FILL    28
#define UPU_LAUNCHES     10
#define UPU_ISSUE_CYCLES 64

int upu_matrix_test_cycles(void)
{
	const int n = UPU_MAT_N;
	const int elem = n * n;
	const int gemm = n * n * n;
	return (elem * 8 + gemm * 2) + UPU_PIPE_FILL * UPU_LAUNCHES;
}

int upu_issue_cycles(void)
{
	return UPU_ISSUE_CYCLES;
}
