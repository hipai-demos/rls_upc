#include "cw_int.h"

/* Huffman encode. Frequencies and tree nodes are integers.
 * codes/clen are 256 entries. Returns the root index, or -1 on bitbuf overflow.
 */

static void huff_build_codes(HuffNode *nodes, int32_t idx, uint32_t code, int32_t len,
                             uint32_t *codes, int32_t *clen)
{
    if (nodes[idx].left < 0 && nodes[idx].right < 0) {
        if (nodes[idx].sym >= 0) {
            codes[nodes[idx].sym] = code;
            clen[nodes[idx].sym] = len ? len : 1;
        }
        return;
    }
    if (nodes[idx].left >= 0)
        huff_build_codes(nodes, nodes[idx].left, code << 1, len + 1, codes, clen);
    if (nodes[idx].right >= 0)
        huff_build_codes(nodes, nodes[idx].right, (code << 1) | 1u, len + 1, codes, clen);
}

int32_t Huffman_encode(const uint8_t *in, int32_t n, uint8_t *bitbuf, int32_t bitbuf_cap,
                       uint32_t *codes, int32_t *clen, int32_t *nbits_out,
                       HuffNode *nodes_out, int32_t *nnodes_out)
{
    int32_t freq[256];
    int32_t i, nn = 0;
    HuffNode nodes[512];
    int32_t active[256], an = 0;
    int32_t root;

    memset(freq, 0, sizeof(freq));
    for (i = 0; i < n; i++) freq[in[i]]++;

    for (i = 0; i < 256; i++) {
        if (freq[i] > 0) {
            nodes[nn].sym = i;
            nodes[nn].freq = freq[i];
            nodes[nn].left = -1;
            nodes[nn].right = -1;
            active[an++] = nn++;
        }
    }
    if (an == 0) {
        *nbits_out = 0;
        if (nnodes_out) *nnodes_out = 0;
        return 0;
    }

    while (an > 1) {
        int32_t ia = 0, ib = 1, t;
        for (i = 1; i < an; i++)
            if (nodes[active[i]].freq < nodes[active[ia]].freq) ia = i;
        t = active[0]; active[0] = active[ia]; active[ia] = t;
        ib = 1;
        for (i = 2; i < an; i++)
            if (nodes[active[i]].freq < nodes[active[ib]].freq) ib = i;
        t = active[1]; active[1] = active[ib]; active[ib] = t;
        {
            int32_t a = active[0], b = active[1];
            nodes[nn].sym = -1;
            nodes[nn].freq = nodes[a].freq + nodes[b].freq;
            nodes[nn].left = a;
            nodes[nn].right = b;
            active[0] = nn++;
            active[1] = active[an - 1];
            an--;
        }
    }
    root = active[0];

    memset(codes, 0, 256 * sizeof(uint32_t));
    memset(clen, 0, 256 * sizeof(int32_t));
    huff_build_codes(nodes, root, 0, 0, codes, clen);

    {
        int32_t bitpos = 0;
        memset(bitbuf, 0, (size_t)bitbuf_cap);
        for (i = 0; i < n; i++) {
            uint8_t s = in[i];
            int32_t L = clen[s];
            uint32_t c = codes[s];
            int32_t b;
            for (b = L - 1; b >= 0; b--) {
                int32_t byte = bitpos / 8;
                int32_t bit = 7 - (bitpos % 8);
                if (byte >= bitbuf_cap) return -1;
                if ((c >> b) & 1u) bitbuf[byte] |= (uint8_t)(1u << bit);
                bitpos++;
            }
        }
        *nbits_out = bitpos;
    }
    if (nodes_out && nnodes_out) {
        memcpy(nodes_out, nodes, (size_t)nn * sizeof(HuffNode));
        *nnodes_out = nn;
    }
    return root;
}
