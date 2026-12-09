/* AH16 GEMM，行主序 A[M,K]、B[K,N]、C[M,N]。
 * 修订 2026-12-02，Codex：正式参考改为 INT32 模 2^32 乘加，FP32 修订见 bak。
 */
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void gemm_int32(int M, int N, int K, const int32_t *A, const int32_t *B, int32_t *C)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            uint32_t sum = 0;
            for (int k = 0; k < K; ++k) {
                uint32_t a = (uint32_t)A[(size_t)i * K + k];
                uint32_t b = (uint32_t)B[(size_t)k * N + j];
                uint64_t product = (uint64_t)a * b;
                sum = (uint32_t)((uint64_t)sum + (uint32_t)product);
            }
            memcpy(&C[(size_t)i * N + j], &sum, sizeof sum);
        }
    }
}

#ifndef AIHOT_NO_MAIN
int main(void)
{
    enum { M = 8, N = 8, K = 16 };
    int32_t a[M * K], b[K * N], c[M * N];
    for (int i = 0; i < M * K; ++i)
        a[i] = i % 17 - 8;
    for (int i = 0; i < K * N; ++i)
        b[i] = i % 7 - 3;
    gemm_int32(M, N, K, a, b, c);
    printf("gemm_int32: m=%d n=%d k=%d C[0,0]=%" PRId32 " C[7,7]=%" PRId32 "\n",
           M, N, K, c[0], c[M * N - 1]);
    return 0;
}
#endif
