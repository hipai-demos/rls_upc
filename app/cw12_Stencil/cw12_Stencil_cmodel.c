/* Independent binary32 reference for the ordered five-point stencil.
 * r0p0: expose four intermediate sums before the final multiply. Codex, 2026/11/26
 */
static float add32(float a, float b) { volatile float r = a + b; return r; }
static float mul32(float a, float b) { volatile float r = a * b; return r; }

void cw12_Stencil_cmodel(const float *in, float *out, int h, int w, float *steps)
{
    if (h <= 0 || w <= 0)
        return;
    for (int i = 0; i < h*w; ++i) {
        const int row = i / w;
        const int col = i % w;
        const float center = in[i];
        const float north = in[row > 0 ? i-w : i];
        const float south = in[row+1 < h ? i+w : i];
        const float east = in[col+1 < w ? i+1 : i];
        const float west = in[col > 0 ? i-1 : i];
        const float first = add32(center, north);
        const float vertical = add32(first, south);
        const float through_east = add32(vertical, east);
        const float full = add32(through_east, west);
        if (steps) {
            steps[4*i] = first;
            steps[4*i+1] = vertical;
            steps[4*i+2] = through_east;
            steps[4*i+3] = full;
        }
        out[i] = mul32(full, 0.2f);
    }
}
