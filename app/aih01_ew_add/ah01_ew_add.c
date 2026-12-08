#include <stdint.h>
#include <stdio.h>

/* y[i] = a[i] + b[i], uint32 wrap. Ventus-aligned N=64 vecadd. */
void ew_add(const int32_t *a, const int32_t *b, int32_t *y, int n)
{
    int i;
    for (i = 0; i < n; i++)
        y[i] = (int32_t)((uint32_t)a[i] + (uint32_t)b[i]);
}

int main(void)
{
    enum { N = 64 };
    int32_t a[N], b[N], y[N];
    int i, fail = 0;
    for (i = 0; i < N; i++) {
        a[i] = i;
        b[i] = 1;
    }
    ew_add(a, b, y, N);
    for (i = 0; i < N; i++)
        if (y[i] != i + 1)
            fail = 1;
    printf(fail ? "FAIL ah01_ew_add\n" : "PASS ah01_ew_add N=64\n");
    return fail;
}
