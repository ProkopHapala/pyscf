// DF exchange from occupied orbitals, FP32; driver: df_k.py. Register-tiled GEMM after gemm_regtile of dftbplus/rust_dftb gpu_gemm.cl.
// One workgroup computes one output tile of (TY*RTY) x (TX*RTX) elements; each work-item keeps RTY x RTX of them in registers
// and the k-dimension is staged through local memory in slices of TK. Defines TX, TY, RTX, RTY, TK come from df_k.py.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define WM (TY * RTY)
#define WN (TX * RTX)
#define LSZ (TX * TY)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)

// acc[r][c] += sum_kk As[kk][ty*RTY+r] Bs[kk][tx*RTX+c]
#define FMA_SLICE \
    for (int kk = 0; kk < TK; ++kk) { \
        union { CAT(float, RTY) v; float f[RTY]; } a; union { CAT(float, RTX) v; float f[RTX]; } b; \
        a.v = CAT(vload, RTY)(0, &As[kk * WM + ty * RTY]); \
        b.v = CAT(vload, RTX)(0, &Bs[kk * WN + tx * RTX]); \
        for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) acc[r][c] = fma(a.f[r], b.f[c], acc[r][c]); \
    }

// Lower triangles [nP][nao(nao+1)/2] -> full symmetric [nP][nao][nao]
__kernel void unpack_tril(__global const float *tril, __global float *full, int nP, int nao) {
    const int m = get_global_id(0), n = get_global_id(1), P = get_global_id(2);
    const int hi = max(m, n), lo = min(m, n);
    full[((size_t)P * nao + m) * nao + n] = tril[(size_t)P * (nao * (nao + 1) / 2) + hi * (hi + 1) / 2 + lo];
}

// [P][k][n] -> out[P][n][k0+k], row length nk
__kernel void swap12(__global const float *in, __global float *out, int no, int nk, int k0) {
    const size_t n = get_global_id(0), k = get_global_id(1), P = get_global_id(2), nao = get_global_size(0);
    out[(P * nao + n) * nk + k0 + k] = in[(P * no + k) * nao + n];
}

// X[r,i] = sum_n B[r,n] C[n,i],  r = P*nao+m < M,  i < N. One workgroup per tile (r, i).
__kernel __attribute__((reqd_work_group_size(LSZ, 1, 1)))
void df_x(__global const float *B, __global const float *C, __global float *X, int M, int nao, int N, __local float *As, __local float *Bs) {
    const int lid = get_local_id(0), tx = lid % TX, ty = lid / TX;
    const int nt = (N + WN - 1) / WN, m0 = get_group_id(0) / nt * WM, n0 = get_group_id(0) % nt * WN;
    float acc[RTY][RTX];
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) acc[r][c] = 0.0f;
    for (int k0 = 0; k0 < nao; k0 += TK) {
        for (int t = lid; t < WM * TK; t += LSZ) {
            const int r = t / TK, kk = t % TK;
            As[kk * WM + r] = (m0 + r < M && k0 + kk < nao) ? B[(size_t)(m0 + r) * nao + k0 + kk] : 0.0f;
        }
        for (int t = lid; t < WN * TK; t += LSZ) {
            const int kk = t / WN, c = t % WN;
            Bs[kk * WN + c] = (k0 + kk < nao && n0 + c < N) ? C[(k0 + kk) * N + n0 + c] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        FMA_SLICE
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) {
        const int gr = m0 + ty * RTY + r, gc = n0 + tx * RTX + c;
        if (gr < M && gc < N) X[(size_t)gr * N + gc] = acc[r][c];
    }
}

// Kpart[split,m,n] = sum_{P, i0<=i<i1} X[P,m,i] X[P,n,i] over the k = (P,i) range of this split; tiles with m0 >= n0 only.
// k runs over the flattened (P,i), so no slice is padded. One workgroup per (tile pair, split).
__kernel __attribute__((reqd_work_group_size(LSZ, 1, 1)))
void df_xx(__global const float *X, __global float *Kpart, int nP, int nao, int N, int i0, int i1, int nsplit, __local float *As, __local float *Bs) {
    const int lid = get_local_id(0), tx = lid % TX, ty = lid / TX;
    const int pair = get_group_id(0) / nsplit, split = get_group_id(0) % nsplit;
    int tm = 0;
    while ((tm + 1) * (tm + 2) / 2 <= pair) ++tm;
    const int m0 = tm * WM, n0 = (pair - tm * (tm + 1) / 2) * WN;
    const int no = i1 - i0, nk = nP * no, dk = (nk + nsplit * TK - 1) / (nsplit * TK) * TK, kend = min(nk, (split + 1) * dk);
    float acc[RTY][RTX];
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) acc[r][c] = 0.0f;
    for (int k0 = split * dk; k0 < kend; k0 += TK) {
        const int P0 = k0 / no, j0 = k0 - P0 * no;
        for (int t = lid; t < WM * TK; t += LSZ) {
            const int r = t / TK, kk = t % TK;
            int P = P0, i = j0 + kk;
            while (i >= no) { i -= no; ++P; }
            const size_t o = (size_t)P * nao * N + i0 + i;
            const int in = k0 + kk < kend;
            As[kk * WM + r] = (in && m0 + r < nao) ? X[o + (m0 + r) * N] : 0.0f;
            Bs[kk * WN + r] = (in && n0 + r < nao) ? X[o + (n0 + r) * N] : 0.0f;  // WM == WN
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        FMA_SLICE
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) {
        const int gr = m0 + ty * RTY + r, gc = n0 + tx * RTX + c;
        if (gr < nao && gc <= gr) Kpart[((size_t)split * nao + gr) * nao + gc] = acc[r][c];
    }
}

// K[m,n] += sign * sum_split Kpart (lower triangle, FP64)
__kernel void df_k_add(__global const float *Kpart, __global double *K, int nao, int nsplit, int set, double sign) {
    const int m = get_global_id(0), n = get_global_id(1);
    if (n > m) return;
    double s = 0.0;
    for (int p = 0; p < nsplit; ++p) s += Kpart[((size_t)p * nao + m) * nao + n];
    K[((size_t)set * nao + m) * nao + n] += sign * s;
}
