// B[j][m] = sum_k T[j][k] A[m][k]: sine transform of the last axis (n points), which becomes the first one.
// T[j][n-1-k] = +T[j][k] for even j and -T[j][k] for odd j, so only half of k are summed, over A[k] +- A[n-1-k].
// Ported from gpaw/OpenCL/sine_transform.cl. TJ is passed at build time.
#define TM 48
#define TK 12
__kernel __attribute__((reqd_work_group_size(TJ / 4, TM / 4, 1)))
void transform(__global const float* A, __global const float* T, __global float* B, const int M, const int n, __local float4* lp, __local float4* lm, __local float4* lt)
{
    const int x = get_local_id(0), y = get_local_id(1), nw = TJ / 4 * TM / 4, id = y * (TJ / 4) + x, m0 = get_group_id(1) * TM, j0 = get_group_id(0) * TJ, nk = (n + 1) / 2;
    float4 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int k0 = 0; k0 < nk; k0 += TK) {
        for (int i = id; i < TM * TK; i += nw) {
            const int m = m0 + i / TK, k = k0 + i % TK, l = (i % TK) * TM + i / TK;
            float a = 0.0f, b = 0.0f;
            if (m < M && k < nk) { a = A[m * n + k]; b = 2 * k == n - 1 ? 0.0f : A[m * n + n - 1 - k]; }
            ((__local float*)lp)[l] = a + b;
            ((__local float*)lm)[l] = a - b;
        }
        for (int i = id; i < TJ * TK; i += nw) {
            const int j = j0 + i % TJ, k = k0 + i / TJ;
            ((__local float*)lt)[i] = (j < n && k < nk) ? T[k * n + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TK; k++) {
            const float4 p = lp[k * (TM / 4) + y], q = lm[k * (TM / 4) + y], t = lt[k * (TJ / 4) + x];
            c0 = fma(p, (float4)t.x, c0);
            c1 = fma(q, (float4)t.y, c1);
            c2 = fma(p, (float4)t.z, c2);
            c3 = fma(q, (float4)t.w, c3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int j = j0 + 4 * x, m = m0 + 4 * y;
    const float4 c[4] = {c0, c1, c2, c3};
    for (int i = 0; i < 4; i++) if (j + i < n) {
        __global float* b = B + (j + i) * M + m;
        if (m + 3 < M) vstore4(c[i], 0, b);
        else { if (m < M) b[0] = c[i].x; if (m + 1 < M) b[1] = c[i].y; if (m + 2 < M) b[2] = c[i].z; }
    }
}
