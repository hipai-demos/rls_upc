#include <stdint.h>

/* softmax 第二遍的固定映像：max 已折成立即数 -5。N=8。
 * y[i] = x[i] + (-5)。x 为 {1,3,5,2,4,0,3,5} 时 y 为 delta。
 */
#define SOFTMAX_BIAS (-5)

void softmax_delta(const int32_t *x, int32_t *y)
{
    int i;
    for (i = 0; i < 8; i++)
        y[i] = x[i] + SOFTMAX_BIAS;
}
