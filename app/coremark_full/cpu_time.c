/* Mixed-programming timers.
 * cpu0 runs list, state, CRC, and the iterate loop.
 * The four core_bench_matrix calls per iteration are the upt0 job.
 * Wrappers call the real CPU body so the CRC stays the official one,
 * and record how many cycles that body took. The speedup script
 * replaces those cycles with upu_matrix_test_cycles().
 */
#include "coremark.h"
#include "perf_monitor.h"

extern int upu_matrix_test_cycles(void);
extern int upu_issue_cycles(void);

static unsigned long long list_calls, list_cycles;
static unsigned long long matrix_calls, matrix_cycles;
static unsigned long long state_calls, state_cycles;

ee_u16 __real_core_bench_list(core_results *res, ee_s16 finder_idx);
ee_u16 __real_core_bench_matrix(mat_params *p, ee_s16 seed, ee_u16 crc);
ee_u16 __real_core_bench_state(ee_u32 blksize, ee_u8 *memblock,
			       ee_s16 seed1, ee_s16 seed2, ee_s16 step, ee_u16 crc);
ee_u16 upu_core_bench_matrix(mat_params *p, ee_s16 seed, ee_u16 crc);

ee_u16 __wrap_core_bench_list(core_results *res, ee_s16 finder_idx)
{
	unsigned long long t0 = rd_cycles();
	ee_u16 r = __real_core_bench_list(res, finder_idx);
	list_cycles += rd_cycles() - t0;
	list_calls++;
	return r;
}

ee_u16 __wrap_core_bench_matrix(mat_params *p, ee_s16 seed, ee_u16 crc)
{
	unsigned long long t0 = rd_cycles();
#ifdef COREMARK_UPU
	ee_u16 r = upu_core_bench_matrix(p, seed, crc);
#else
	ee_u16 r = __real_core_bench_matrix(p, seed, crc);
#endif
	matrix_cycles += rd_cycles() - t0;
	matrix_calls++;
	return r;
}

ee_u16 __wrap_core_bench_state(ee_u32 blksize, ee_u8 *memblock,
			       ee_s16 seed1, ee_s16 seed2, ee_s16 step, ee_u16 crc)
{
	unsigned long long t0 = rd_cycles();
	ee_u16 r = __real_core_bench_state(blksize, memblock, seed1, seed2, step, crc);
	state_cycles += rd_cycles() - t0;
	state_calls++;
	return r;
}

static void report(void) __attribute__((destructor));
static void report(void)
{
	printf("BENCH cpu_cycles=%llu\n", coremark_cycles);
	printf("BENCH list_calls=%llu list_cycles=%llu\n", list_calls, list_cycles);
	printf("BENCH matrix_calls=%llu matrix_cycles=%llu\n", matrix_calls, matrix_cycles);
	printf("BENCH state_calls=%llu state_cycles=%llu\n", state_calls, state_cycles);
	printf("BENCH upu_per_call=%d issue=%d\n",
	       upu_matrix_test_cycles(), upu_issue_cycles());
}
