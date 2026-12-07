#include "cw_int.h"

/* Walk the integer Huffman tree. Returns the number of symbols written, or -1. */
int32_t Huffman_decode(const uint8_t *bitbuf, int32_t nbits, const HuffNode *nodes, int32_t root,
                       uint8_t *out, int32_t out_cap)
{
    int32_t bitpos = 0, o = 0;
    while (bitpos < nbits && o < out_cap) {
        int32_t idx = root;
        while (nodes[idx].left >= 0 || nodes[idx].right >= 0) {
            int32_t byte = bitpos / 8;
            int32_t bit = 7 - (bitpos % 8);
            int32_t bitv = (bitbuf[byte] >> bit) & 1;
            bitpos++;
            idx = bitv ? nodes[idx].right : nodes[idx].left;
            if (bitpos > nbits) return -1;
        }
        out[o++] = (uint8_t)nodes[idx].sym;
    }
    return o;
}
