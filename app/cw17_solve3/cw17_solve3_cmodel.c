
/* FP32 rounding checkpoints for the fixed 3x3 Gauss-Jordan contract.
 * r0p0: expose accepted pivot and complete stage image. Codex, 2026/11/26
 */
#include <math.h>

int solve3_model_trace(const float A[3][3], const float b[3], float x[3],
                       float stages[3][12], int pivot[3], int *steps)
{
    float m[3][4];
    *steps=0;
    for (int r=0; r<3; ++r) {
        for (int c=0; c<3; ++c) m[r][c]=A[r][c];
        m[r][3]=b[r];
        pivot[r]=-1;
    }

    for (int k=0; k<3; ++k) {
        int p=k;
        for (int r=k+1; r<3; ++r)
            if (fabsf(m[r][k])>fabsf(m[p][k])) p=r;
        pivot[k]=p;
        if (fabsf(m[p][k])<1e-8f) return -1;

        for (int c=k; c<4; ++c) {
            const float a=m[k][c];
            m[k][c]=m[p][c];
            m[p][c]=a;
        }
        const float diag=m[k][k];
        for (int c=k; c<4; ++c)
            m[k][c]=m[k][c]/diag;
        for (int r=0; r<3; ++r) {
            if (r==k) continue;
            const float factor=m[r][k];
            for (int c=k; c<4; ++c) {
                const float product=factor*m[k][c];
                m[r][c]=m[r][c]-product;
            }
        }
        for (int r=0; r<3; ++r)
            for (int c=0; c<4; ++c) stages[k][4*r+c]=m[r][c];
        ++*steps;
    }
    for (int r=0; r<3; ++r) x[r]=m[r][3];
    return 0;
}
