/* FP32 bit-pattern reference for the finite domain of cw04_l1_clip0_1.
 * Compare monotonic keys, then select the original word or a boundary word.
 * r0p0: independent ordered-key reference. Codex, 2026/11/26
 */
#include <stdint.h>

static uint32_t ordered_key(uint32_t word)
{
    return word ^ ((word >> 31) ? UINT32_MAX : UINT32_C(0x80000000));
}

void cw04_l1_clip0_1_cmodel(const uint32_t *input, uint32_t *output, int n)
{
    const uint32_t lower = ordered_key(UINT32_C(0x80000000)); /* -0 */
    const uint32_t upper = ordered_key(UINT32_C(0x3f800000)); /* +1 */
    for (int i = 0; i < n; ++i) {
        const uint32_t word = input[i];
        const uint32_t key = ordered_key(word);
        if (key < lower) {
            output[i] = 0;
        } else if (key > upper) {
            output[i] = UINT32_C(0x3f800000);
        } else {
            output[i] = word;
        }
    }
}
