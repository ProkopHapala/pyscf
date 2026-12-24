// Seminumerical exchange, driver cosx.py. Compiled after box_gemm.cl (eval_ao_*_gto) and df_k.cl (tile constants, FMA_SLICE); integral kernels cosx_<la><lb> are generated.
// Points come in superboxes of SB; superbox s has the active Cartesian AOs list[off[s]:off[s+1]]. A chunk is a run of superboxes from s0, o0 = off[s0].
// phi[(i - o0) * SB + g]: AO list[i] at point g of its superbox.   F, G [N][ng]: N = NSET * nc, ng points of the chunk.

// values of the active AOs
__kernel void cosx_phi(__global const float4 *gr, __global const float4 *atoms, __global const int2 *range, __global const float4 *prim, __global const int4 *meta,
                       __global const int *off, __global const int *list, __global float *phi, int s0) {
    const int p = get_global_id(0), s = s0 + p / SB, g = p % SB, G = s0 * SB + p, o0 = off[s0];
    for (int i = off[s]; i < off[s + 1]; i++) {
        const int4 m = meta[list[i]];
        const float4 d = (gr[2 * G] - atoms[2 * m.x]) + (gr[2 * G + 1] - atoms[2 * m.x + 1]);
        phi[(size_t)(i - o0) * SB + g] = eval_ao_val_gto(d, m.y, m.z, range, prim);
    }
}

// G[m][g] = w phi_m (G zeroed before)
__kernel void cosx_dense(__global const float *w, __global const int *off, __global const int *list, __global const float *phi, __global float *G, int s0, int ng) {
    const int p = get_global_id(0), s = s0 + p / SB, g = p % SB, o0 = off[s0];
    for (int i = off[s]; i < off[s + 1]; i++) G[(size_t)list[i] * ng + p] = w[s0 * SB + p] * phi[(size_t)(i - o0) * SB + g];
}

// F[n][g] = w_g sum_i W[n][list[i]] phi_i(g). One workgroup: 64 points x WM functions n
__kernel __attribute__((reqd_work_group_size(LSZ, 1, 1)))
void cosx_f(__global const float *W, __global const float *phi, __global const float *w, __global const int *off, __global const int *list, __global float *F,
            int s0, int ng, int nc, int N, __local float *As, __local float *Bs) {
    const int lid = get_local_id(0), tx = lid % TX, ty = lid / TX, nt = (N + WM - 1) / WM;
    const int n0 = get_group_id(0) % nt * WM, p0 = get_group_id(0) / nt * WN, s = s0 + p0 / SB, g0 = p0 % SB, o0 = off[s0], i1 = off[s + 1];
    float acc[RTY][RTX];
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) acc[r][c] = 0.0f;
    for (int k0 = off[s]; k0 < i1; k0 += TK) {
        for (int t = lid; t < WM * TK; t += LSZ) {
            const int r = t / TK, kk = t % TK;
            As[kk * WM + r] = (n0 + r < N && k0 + kk < i1) ? W[(size_t)(n0 + r) * nc + list[k0 + kk]] : 0.0f;
        }
        for (int t = lid; t < WN * TK; t += LSZ) {
            const int kk = t / WN, c = t % WN;
            Bs[kk * WN + c] = k0 + kk < i1 ? phi[(size_t)(k0 + kk - o0) * SB + g0 + c] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        FMA_SLICE
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) {
        const int n = n0 + ty * RTY + r, p = p0 + tx * RTX + c;
        if (n < N) F[(size_t)n * ng + p] = w[s0 * SB + p] * acc[r][c];
    }
}

// Kpart[i - o0][n] = sum_g phi_i(g) G[n][g] over the SB points of one superbox; task = (superbox, first list index)
__kernel __attribute__((reqd_work_group_size(LSZ, 1, 1)))
void cosx_k(__global const float *phi, __global const float *G, __global const int *off, __global const int2 *task, __global float *Kpart,
            int s0, int ng, int N, __local float *As, __local float *Bs) {
    const int lid = get_local_id(0), tx = lid % TX, ty = lid / TX, nt = (N + WN - 1) / WN;
    const int n0 = get_group_id(0) % nt * WN, s = task[get_group_id(0) / nt].x, i0 = task[get_group_id(0) / nt].y, i1 = off[s + 1], o0 = off[s0], p0 = (s - s0) * SB;
    float acc[RTY][RTX], sum[RTY][RTX], cor[RTY][RTX];
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) acc[r][c] = sum[r][c] = cor[r][c] = 0.0f;
    for (int k0 = 0; k0 < SB; k0 += TK) {
        for (int t = lid; t < WM * TK; t += LSZ) {
            const int r = t / TK, kk = t % TK;
            As[kk * WM + r] = i0 + r < i1 ? phi[(size_t)(i0 + r - o0) * SB + k0 + kk] : 0.0f;
            Bs[kk * WN + r] = n0 + r < N ? G[(size_t)(n0 + r) * ng + p0 + k0 + kk] : 0.0f;  // WM == WN
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        FMA_SLICE
        if ((k0 + TK) % KSUM == 0) for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) {  // Kahan sum over blocks: plain FP32 over 512 points biases E_x by ~5e-7
            const float y = acc[r][c] - cor[r][c], t = sum[r][c] + y;
            cor[r][c] = (t - sum[r][c]) - y; sum[r][c] = t; acc[r][c] = 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) {
        const int i = i0 + ty * RTY + r, n = n0 + tx * RTX + c;
        if (i < i1 && n < N) Kpart[(size_t)(i - o0) * N + n] = sum[r][c];
    }
}

// K[m][n] += sum of the rows of Kpart that belong to AO m, FP64
__kernel void cosx_add(__global const float *Kpart, __global const int *row_off, __global const int *rows, __global double *K, int N) {
    const int n = get_global_id(0), m = get_global_id(1);
    double s = 0.0;
    for (int j = row_off[m]; j < row_off[m + 1]; j++) s += Kpart[(size_t)rows[j] * N + n];
    K[(size_t)m * N + n] += s;
}

// Fm[shell][tile] = max |F| over 64 points and the components of the shell (all sets)
__kernel void cosx_fmax(__global const float *F, __global const int2 *shell, __global float *Fm, int ng, int nc) {
    const int s = get_global_id(0), t = get_global_id(1);
    float m = 0.0f;
    for (int k = 0; k < NSET; k++) for (int c = 0; c < shell[s].y; c++) {
        __global const float *f = F + (size_t)(shell[s].x + c + k * nc) * ng + t * 64;
        for (int i = 0; i < 64; i++) m = fmax(m, fabs(f[i]));
    }
    Fm[s * (ng / 64) + t] = m;
}

// Y[m][g] = sum_n D[m][n] G[n][g] for the active m of each superbox (other elements undefined)
__kernel __attribute__((reqd_work_group_size(LSZ, 1, 1)))
void cosx_y(__global const float *D, __global const float *G, __global const int *off, __global const int *list, __global const int2 *task, __global float *Y,
            int s0, int ng, int N, __local float *As, __local float *Bs) {
    const int lid = get_local_id(0), tx = lid % TX, ty = lid / TX, nt = SB / WN;
    const int s = task[get_group_id(0) / nt].x, i0 = task[get_group_id(0) / nt].y, i1 = off[s + 1], p0 = (s - s0) * SB + get_group_id(0) % nt * WN;
    float acc[RTY][RTX];
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) acc[r][c] = 0.0f;
    for (int k0 = 0; k0 < N; k0 += TK) {
        for (int t = lid; t < WM * TK; t += LSZ) {
            const int r = t / TK, kk = t % TK;
            As[kk * WM + r] = (i0 + r < i1 && k0 + kk < N) ? D[(size_t)list[i0 + r] * N + k0 + kk] : 0.0f;
        }
        for (int t = lid; t < WN * TK; t += LSZ) {
            const int kk = t / WN, c = t % WN;
            Bs[kk * WN + c] = k0 + kk < N ? G[(size_t)(k0 + kk) * ng + p0 + c] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        FMA_SLICE
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < RTY; ++r) for (int c = 0; c < RTX; ++c) {
        const int i = i0 + ty * RTY + r;
        if (i < i1) Y[(size_t)list[i] * ng + p0 + tx * RTX + c] = acc[r][c];
    }
}

// f[i - o0] = sum_g grad phi_i(g) Y[list[i]][g] over the superbox of list element i; sb[i - o0] is that superbox
__kernel void cosx_grad(__global const float4 *gr, __global const float4 *atoms, __global const int2 *range, __global const float4 *prim, __global const int4 *meta,
                        __global const int *list, __global const int *sb, __global const float *Y, __global double4 *f, int s0, int o0, int ng) {
    const int i = get_global_id(0), s = sb[i], ao = list[o0 + i];
    const int4 m = meta[ao];
    const float4 ahi = atoms[2 * m.x], alo = atoms[2 * m.x + 1];
    double4 sum = 0.0;
    for (int b = 0; b < SB; b += 64) {
        float4 a = 0.0f;
        for (int g = b; g < b + 64; g++) {
            const int G = s * SB + g;
            a += Y[(size_t)ao * ng + (s - s0) * SB + g] * eval_ao_deriv_gto((gr[2 * G] - ahi) + (gr[2 * G + 1] - alo), m.y, m.z, range, prim);
        }
        sum += convert_double4(a);
    }
    f[i] = sum;  // (value, x, y, z) in the order of COMP(): x = .y, y = .z, z = .w
}
