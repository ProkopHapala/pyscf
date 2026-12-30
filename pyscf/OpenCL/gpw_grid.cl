// GPW fine-grid chain: 6th-order interp/restrict, smooth Gaussian rho_ion + force,
// open-box DST Poisson with remove_moment<=9, vacuum mask, FD6 GGA XC (PBE/PBE0, wB97 family, or CPU libxc).
// Layout: [x][y][z], z contiguous. Build options: -DXC_MODE=0|1|2 -DFD_ORDER=2|3 -DNN=3 -DEX_SCALE=1.0
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define INSIDE(x, y, z, N) if ((z) >= (N).z || (y) >= (N).y || (x) >= (N).x) return;
#define AT(f, i, n, st) ((i) >= 0 && (i) < (n) ? (f)[(i) * (st)] : 0.0)
#define ATF(f, i, n, st) ((i) >= 0 && (i) < (n) ? (f)[(i) * (st)] : 0.0f)

#ifndef FD_ORDER
#define FD_ORDER 3
#endif
#if FD_ORDER == 3
#define D1(f, i, n, s) (0.75 * (AT(f, (i) + 1, n, s) - AT(f, (i) - 1, n, s)) - 0.15 * (AT(f, (i) + 2, n, s) - AT(f, (i) - 2, n, s)) + (1.0 / 60.0) * (AT(f, (i) + 3, n, s) - AT(f, (i) - 3, n, s)))
#define D1F(f, i, n, s) (0.75f * (ATF(f, (i) + 1, n, s) - ATF(f, (i) - 1, n, s)) - 0.15f * (ATF(f, (i) + 2, n, s) - ATF(f, (i) - 2, n, s)) + 0.0166666667f * (ATF(f, (i) + 3, n, s) - ATF(f, (i) - 3, n, s)))
#else
#define D1(f, i, n, s) ((2.0 / 3.0) * (AT(f, (i) + 1, n, s) - AT(f, (i) - 1, n, s)) - (1.0 / 12.0) * (AT(f, (i) + 2, n, s) - AT(f, (i) - 2, n, s)))
#define D1F(f, i, n, s) (0.6666666667f * (ATF(f, (i) + 1, n, s) - ATF(f, (i) - 1, n, s)) - 0.0833333333f * (ATF(f, (i) + 2, n, s) - ATF(f, (i) - 2, n, s)))
#endif

// ---------------------------------------------------------------------------
// 1. Interpolation / Restriction (exact 6th-order transpose) & precision casts
// ---------------------------------------------------------------------------
__kernel void f32_to_f64(__global const float* a, __global double* b, const int n) {
    const int g = get_global_id(0);
    if (g < n) b[g] = (double)a[g];
}

__kernel void f64_to_f32_scale(__global const double* a, __global float* b, const double s, const int n) {
    const int g = get_global_id(0);
    if (g < n) b[g] = (float)(s * a[g]);
}

__kernel void add_f32_to_f64(__global const float* a, __global double* b, const int n) {
    const int g = get_global_id(0);
    if (g < n) b[g] += (double)a[g];
}

// b = P a along one axis, na -> 2 na + 1; s = stride after this axis
__kernel void interpolate1d(__global const double* a, __global double* b, const int na, const int s, const double4 c) {
    const int j = get_global_id(1), i = (j - 1) >> 1, o = get_global_id(2) * s, t = get_global_id(0);
    if (t >= s || j > 2 * na) return;
    __global const double* f = a + o * na + t;
    double x;
    if (j & 1) x = f[i * s];
    else {
        x = c.x * (AT(f, i, na, s) + AT(f, i + 1, na, s))
          + c.y * (AT(f, i - 1, na, s) + AT(f, i + 2, na, s))
          + c.z * (AT(f, i - 2, na, s) + AT(f, i + 3, na, s))
          + c.w * (AT(f, i - 3, na, s) + AT(f, i + 4, na, s));
    }
    b[o * (2 * na + 1) + j * s + t] = x;
}

// a = 0.5 P^T b along one axis, 2 na + 1 -> na
__kernel void restrict1d(__global const double* b, __global double* a, const int na, const int s, const double4 c) {
    const int i = get_global_id(1), j = 2 * i + 1, n = 2 * na + 1, o = get_global_id(2) * s, t = get_global_id(0);
    if (t >= s || i >= na) return;
    __global const double* f = b + o * n + t;
    a[o * na + i * s + t] = 0.5 * (f[j * s]
        + c.x * (AT(f, j - 1, n, s) + AT(f, j + 1, n, s))
        + c.y * (AT(f, j - 3, n, s) + AT(f, j + 3, n, s))
        + c.z * (AT(f, j - 5, n, s) + AT(f, j + 5, n, s))
        + c.w * (AT(f, j - 7, n, s) + AT(f, j + 7, n, s)));
}

// ---------------------------------------------------------------------------
// 2. Smooth Gaussian ionic charge rho_ion and its analytical force on fine grid
//    Work-group bounding-box atom screening in __local memory (8x8x4 WGs)
// ---------------------------------------------------------------------------
#define MAX_LOC_ATMS 64
__kernel void fill_rho_ion(__global const double4* atoms, const int natm, const double alpha, const double pref, const double rcut, const double4 origin, const double4 h, const int4 N, __global double* rho_ion) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    const int lid = (get_local_id(2) * get_local_size(1) + get_local_id(1)) * get_local_size(0) + get_local_id(0);
    const int lsz = get_local_size(0) * get_local_size(1) * get_local_size(2);
    const int x0 = get_group_id(2) * get_local_size(2), y0 = get_group_id(1) * get_local_size(1), z0 = get_group_id(0) * get_local_size(0);
    const float3 bmin = convert_float3(origin.xyz + (double3)(x0 * h.x, y0 * h.y, z0 * h.z));
    const float3 bmax = convert_float3(origin.xyz + (double3)(min(x0 + (int)get_local_size(2) - 1, N.x - 1) * h.x,
                                                              min(y0 + (int)get_local_size(1) - 1, N.y - 1) * h.y,
                                                              min(z0 + (int)get_local_size(0) - 1, N.z - 1) * h.z));
    const float rcut2_f = (float)(rcut * rcut);
    __local int l_n;
    __local double4 l_a[MAX_LOC_ATMS];
    if (lid == 0) l_n = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int ia = lid; ia < natm; ia += lsz) {
        const double4 a = atoms[ia];
        const float3 p = convert_float3(a.xyz);
        const float3 d = p - clamp(p, bmin, bmax);
        if (dot(d, d) <= rcut2_f) {
            const int idx = atomic_inc(&l_n);
            if (idx < MAX_LOC_ATMS) l_a[idx] = a;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    INSIDE(x, y, z, N)
    const int na = min(l_n, MAX_LOC_ATMS);
    if (na == 0) { rho_ion[(x * N.y + y) * N.z + z] = 0.0; return; }
    const double3 p = origin.xyz + (double3)(x * h.x, y * h.y, z * h.z);
    const double rcut2 = rcut * rcut;
    double s = 0.0;
    for (int i = 0; i < na; i++) {
        const double4 a = l_a[i];
        const double3 d = p - a.xyz;
        const double r2 = dot(d, d);
        if (r2 < rcut2) s -= a.w * pref * exp(-alpha * r2);
    }
    rho_ion[(x * N.y + y) * N.z + z] = s;
}

__kernel void add_rho_ion(__global const double* rho_e, __global const double* rho_ion, __global double* rho_tot, const int ng) {
    const int g = get_global_id(0);
    if (g < ng) rho_tot[g] = rho_e[g] + rho_ion[g];
}

// n_split work groups (128 threads each) per atom over its local rcut box
__kernel void force_rho_ion(__global const double* v_es, __global const double4* atoms, const double alpha, const double pref, const double rcut, const double4 origin, const double4 h, const double dv, const int4 N, const int n_split, __global double* out_f) {
    const int gid = get_group_id(0), ia = gid / n_split, sp = gid % n_split, lid = get_local_id(0);
    const double4 a = atoms[ia];
    const double rcut2 = rcut * rcut;
    const int x0 = max(0, (int)floor((a.x - rcut - origin.x) / h.x));
    const int x1 = min(N.x, (int)ceil((a.x + rcut - origin.x) / h.x) + 1);
    const int y0 = max(0, (int)floor((a.y - rcut - origin.y) / h.y));
    const int y1 = min(N.y, (int)ceil((a.y + rcut - origin.y) / h.y) + 1);
    const int z0 = max(0, (int)floor((a.z - rcut - origin.z) / h.z));
    const int z1 = min(N.z, (int)ceil((a.z + rcut - origin.z) / h.z) + 1);
    const int nx = max(0, x1 - x0), ny = max(0, y1 - y0), nz = max(0, z1 - z0);
    const int ntot = nx * ny * nz;
    const int stride = n_split * 128;
    double fx = 0.0, fy = 0.0, fz = 0.0;
    const double c = -2.0 * alpha * a.w * pref * dv;
    for (int idx = sp * 128 + lid; idx < ntot; idx += stride) {
        const int lz = idx % nz, t = idx / nz, ly = t % ny, lx = t / ny;
        const int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
        const double3 d = origin.xyz + (double3)(gx * h.x, gy * h.y, gz * h.z) - a.xyz;
        const double r2 = dot(d, d);
        if (r2 < rcut2) {
            const double w = c * exp(-alpha * r2) * v_es[(gx * N.y + gy) * N.z + gz];
            fx += w * d.x; fy += w * d.y; fz += w * d.z;
        }
    }
    __local double red[3][128];
    red[0][lid] = fx; red[1][lid] = fy; red[2][lid] = fz;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (lid < s) { red[0][lid] += red[0][lid + s]; red[1][lid] += red[1][lid + s]; red[2][lid] += red[2][lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < 3) out_f[3 * gid + lid] = red[lid][0];
}

// ---------------------------------------------------------------------------
// 2b. Short-range GTH local potential vbar = V_loc^GTH - V_ion(r_ion) and its force on fine grid
//     vloc_params[ia] = (rloc, C1, C2, C3, C4, 0, 0, 0) as double8
//     Evaluates erf/exp in FP32 (~32x faster on GTX 1650; ~1e-7 accuracy << grid error)
// ---------------------------------------------------------------------------
__kernel void fill_vbar(__global const double4* atoms, __global const double8* vloc, const int natm, const double r_ion, const double rcut, const double4 origin, const double4 h, const int4 N, __global double* vbar) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    const int lid = (get_local_id(2) * get_local_size(1) + get_local_id(1)) * get_local_size(0) + get_local_id(0);
    const int lsz = get_local_size(0) * get_local_size(1) * get_local_size(2);
    const int x0 = get_group_id(2) * get_local_size(2), y0 = get_group_id(1) * get_local_size(1), z0 = get_group_id(0) * get_local_size(0);
    const float3 bmin = convert_float3(origin.xyz + (double3)(x0 * h.x, y0 * h.y, z0 * h.z));
    const float3 bmax = convert_float3(origin.xyz + (double3)(min(x0 + (int)get_local_size(2) - 1, N.x - 1) * h.x,
                                                              min(y0 + (int)get_local_size(1) - 1, N.y - 1) * h.y,
                                                              min(z0 + (int)get_local_size(0) - 1, N.z - 1) * h.z));
    const float rcut2_f = (float)(rcut * rcut);
    __local int l_n;
    __local float4 l_a[MAX_LOC_ATMS];
    __local float8 l_v[MAX_LOC_ATMS];
    if (lid == 0) l_n = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int ia = lid; ia < natm; ia += lsz) {
        const double4 a = atoms[ia];
        const float3 p = convert_float3(a.xyz);
        const float3 d = p - clamp(p, bmin, bmax);
        if (dot(d, d) <= rcut2_f) {
            const int idx = atomic_inc(&l_n);
            if (idx < MAX_LOC_ATMS) { l_a[idx] = convert_float4(a); l_v[idx] = convert_float8(vloc[ia]); }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    INSIDE(x, y, z, N)
    const int na = min(l_n, MAX_LOC_ATMS);
    if (na == 0) { vbar[(x * N.y + y) * N.z + z] = 0.0; return; }
    const float3 p = convert_float3(origin.xyz + (double3)(x * h.x, y * h.y, z * h.z));
    const float rion_f = (float)r_ion, inv_s2_rion = 0.70710678f / rion_f, s2_pi = 0.79788456f;
    double s = 0.0;
    for (int i = 0; i < na; i++) {
        const float4 a = l_a[i];
        const float3 d = p - a.xyz;
        const float r2 = dot(d, d);
        if (r2 >= rcut2_f) continue;
        const float8 vp = l_v[i];
        const float rloc = vp.s0;
        if (rloc <= 0.0f) continue;
        const float r = sqrt(r2);
        const float u1 = r * (0.70710678f / rloc), u2 = r * inv_s2_rion;
        const float vlr = (r > 1e-5f) ? (-a.w * (erf(u1) - erf(u2)) / r) : (-a.w * s2_pi * (1.0f / rloc - 1.0f / rion_f));
        const float x2 = r2 / (rloc * rloc);
        const float vsr = (x2 < 40.0f) ? ((vp.s1 + x2 * (vp.s2 + x2 * (vp.s3 + x2 * vp.s4))) * native_exp(-0.5f * x2)) : 0.0f;
        s += (double)(vlr + vsr);
    }
    vbar[(x * N.y + y) * N.z + z] = s;
}

__kernel void force_vbar(__global const double* rho_f, __global const double4* atoms, __global const double8* vloc, const double r_ion, const double rcut, const double4 origin, const double4 h, const double dv, const int4 N, const int n_split, __global double* out_f) {
    const int gid = get_group_id(0), ia = gid / n_split, sp = gid % n_split, lid = get_local_id(0);
    const double4 a = atoms[ia];
    const float8 vp = convert_float8(vloc[ia]);
    const float rloc = vp.s0;
    const float rcut2 = (float)(rcut * rcut);
    const int x0 = max(0, (int)floor((a.x - rcut - origin.x) / h.x));
    const int x1 = min(N.x, (int)ceil((a.x + rcut - origin.x) / h.x) + 1);
    const int y0 = max(0, (int)floor((a.y - rcut - origin.y) / h.y));
    const int y1 = min(N.y, (int)ceil((a.y + rcut - origin.y) / h.y) + 1);
    const int z0 = max(0, (int)floor((a.z - rcut - origin.z) / h.z));
    const int z1 = min(N.z, (int)ceil((a.z + rcut - origin.z) / h.z) + 1);
    const int nx = max(0, x1 - x0), ny = max(0, y1 - y0), nz = max(0, z1 - z0);
    const int ntot = nx * ny * nz;
    const int stride = n_split * 128;
    const float rion_f = (float)r_ion, aw = (float)a.w;
    const float inv_s2_rloc = (rloc > 0.0f) ? (0.70710678f / rloc) : 0.0f;
    const float inv_s2_rion = 0.70710678f / rion_f;
    const float s2_pi = 0.79788456f;
    const float inv_rloc2 = (rloc > 0.0f) ? (1.0f / (rloc * rloc)) : 0.0f;
    const float3 a3 = convert_float3(a.xyz), org3 = convert_float3(origin.xyz), h3 = convert_float3(h.xyz);
    double fx = 0.0, fy = 0.0, fz = 0.0;
    if (rloc > 0.0f) {
        for (int idx = sp * 128 + lid; idx < ntot; idx += stride) {
            const int lz = idx % nz, t = idx / nz, ly = t % ny, lx = t / ny;
            const int gx = x0 + lx, gy = y0 + ly, gz = z0 + lz;
            const float3 d = org3 + (float3)(gx * h3.x, gy * h3.y, gz * h3.z) - a3;
            const float r2 = dot(d, d);
            if (r2 >= rcut2) continue;
            const float r = sqrt(r2);
            float dvlr_r;
            if (r > 1e-4f) {
                const float u1 = r * inv_s2_rloc, u2 = r * inv_s2_rion;
                dvlr_r = (aw * (erf(u1) - erf(u2)) / r - aw * s2_pi * (native_exp(-u1 * u1) / rloc - native_exp(-u2 * u2) / rion_f)) / r2;
            } else {
                dvlr_r = (aw * s2_pi / 3.0f) * (1.0f / (rloc * rloc * rloc) - 1.0f / (rion_f * rion_f * rion_f));
            }
            const float x2 = r2 * inv_rloc2;
            float dvsr_r = 0.0f;
            if (x2 < 40.0f) {
                const float P = vp.s1 + x2 * (vp.s2 + x2 * (vp.s3 + x2 * vp.s4));
                const float dP = vp.s2 + x2 * (2.0f * vp.s3 + 3.0f * x2 * vp.s4);
                dvsr_r = (2.0f * inv_rloc2) * (dP - 0.5f * P) * native_exp(-0.5f * x2);
            }
            const double w = -(double)(dvlr_r + dvsr_r) * rho_f[(gx * N.y + gy) * N.z + gz] * dv;
            fx += w * (double)d.x; fy += w * (double)d.y; fz += w * (double)d.z;
        }
    }
    __local double red[3][128];
    red[0][lid] = fx; red[1][lid] = fy; red[2][lid] = fz;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (lid < s) { red[0][lid] += red[0][lid + s]; red[1][lid] += red[1][lid + s]; red[2][lid] += red[2][lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < 3) out_f[3 * gid + lid] = red[lid][0];
}

// ---------------------------------------------------------------------------
// 3. Multipoles (remove_moment <= 9) and DST Poisson residual/update
// ---------------------------------------------------------------------------
#define MIDDLE(i, j, k, N, h) ((double3)((i) - 0.5 * ((N).x - 1), (j) - 0.5 * ((N).y - 1), (k) - 0.5 * ((N).z - 1)) * (h).xyz)
#define MIDDLEF(i, j, k, N, h) ((float3)((i) - 0.5f * ((N).x - 1), (j) - 0.5f * ((N).y - 1), (k) - 0.5f * ((N).z - 1)) * (h).xyz)

__kernel void fill_gauss(__global float* E, __global float* P0, __global float* P1, __global float* P2, const int4 N, const double4 h, const double a, const int lmax) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    INSIDE(x, y, z, N)
    const int g = (x * N.y + y) * N.z + z;
    const double3 d = MIDDLE(x, y, z, N, h);
    const double r2 = fmax(dot(d, d), 1e-12), r = sqrt(r2), s = sqrt(a) * r, e = exp(-a * r2), f = erf(s);
    E[g] = (float)e;
    P0[g] = (float)(f / r);
    if (lmax > 0) P1[g] = (float)(s < 1e-2 ? a * sqrt(a) * (4.0 / 3.0 - 0.8 * s * s) : (1.7724538509055159 * f - 2.0 * s * e) / (r * r2));
    if (lmax > 1) P2[g] = (float)(s < 3e-2 ? a * a * sqrt(a) * (1.6 - 8.0 / 7.0 * s * s) : (5.3173615527165481 * f - (6.0 + 4.0 * s * s) * s * e) / (r * r2 * r2));
}

__kernel void add_multipoles(__global const float* f0, __global const float* f1, __global const float* f2, __global double* a, const int4 N, const float4 h, const float16 c, const int lmax) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    INSIDE(x, y, z, N)
    const int g = (x * N.y + y) * N.z + z;
    const float3 d = MIDDLEF(x, y, z, N, h);
    float s = c.s0 * f0[g];
    if (lmax > 0) s += (c.s1 * d.x + c.s2 * d.y + c.s3 * d.z) * f1[g];
    if (lmax > 1) s += (c.s4 * d.x * d.x + c.s5 * d.y * d.y + c.s6 * d.z * d.z + c.s7 * d.x * d.y + c.s8 * d.y * d.z + c.s9 * d.x * d.z) * f2[g];
    a[g] += (double)s;
}

__kernel void moment_lines(__global const double* rho, __global double* lines, const int4 N, const double4 h) {
    const int l = get_global_id(0);
    if (l >= N.x * N.y) return;
    const double z0 = -0.5 * (N.z - 1) * h.z;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int z = 0; z < N.z; z++) { const double n = rho[l * N.z + z], dz = z0 + z * h.z; s0 += n; s1 += n * dz; s2 += n * dz * dz; }
    lines[3 * l] = s0; lines[3 * l + 1] = s1; lines[3 * l + 2] = s2;
}

__kernel void moment_sums(__global const double* lines, __global double* out, const int4 N, const double4 h) {
    const int i = get_global_id(0), stride = get_global_size(0);
    double m[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int l = i; l < N.x * N.y; l += stride) {
        const double3 d = MIDDLE(l / N.y, l % N.y, 0, N, h);
        const double s0 = lines[3 * l], s1 = lines[3 * l + 1], s2 = lines[3 * l + 2];
        m[0] += s0; m[1] += d.x * s0; m[2] += d.y * s0; m[3] += s1;
        m[4] += d.x * d.x * s0; m[5] += d.y * d.y * s0; m[6] += s2;
        m[7] += d.x * d.y * s0; m[8] += d.y * s1; m[9] += d.x * s1;
    }
    for (int k = 0; k < 10; k++) out[10 * i + k] = m[k];
}

inline double odd(__global const double* f, int i, const int n, const int s) {
    if (i < 0) { i = -2 - i; return i < 0 ? 0.0 : -f[i * s]; }
    if (i >= n) { i = 2 * n - i; return i == n ? 0.0 : -f[i * s]; }
    return f[i * s];
}

__kernel void residual(__global const double* rho, __global const double* phi, __global float* res, const int4 N, __constant double* c) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2), sy = N.z, sx = N.y * N.z, g = x * sx + y * sy + z;
    INSIDE(x, y, z, N)
    __global const double* fx = phi + y * sy + z;
    __global const double* fy = phi + x * sx + z;
    __global const double* fz = phi + x * sx + y * sy;
    double a = c[0] * phi[g];
    for (int k = 1; k <= NN; k++)
        a += c[3 * k - 2] * (odd(fx, x - k, N.x, sx) + odd(fx, x + k, N.x, sx))
           + c[3 * k - 1] * (odd(fy, y - k, N.y, sy) + odd(fy, y + k, N.y, sy))
           + c[3 * k    ] * (odd(fz, z - k, N.z, 1)  + odd(fz, z + k, N.z, 1));
    res[g] = (float)(rho[g] - a);
}

__kernel void divide(__global float* f, __global const float* lx, __global const float* ly, __global const float* lz, const float c) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    f[(x * get_global_size(1) + y) * get_global_size(0) + z] *= c / (lx[x] + ly[y] + lz[z]);
}

__kernel void add_float(__global const float* d, __global double* phi, const int ng) {
    const int g = get_global_id(0);
    if (g < ng) phi[g] += (double)d[g];
}

// ---------------------------------------------------------------------------
// 4. Vacuum mask, FD6 gradient, XC evaluation, divergence + total potential
// ---------------------------------------------------------------------------
#define BLOCK(m) ((m)[(get_group_id(2) * get_num_groups(1) + get_group_id(1)) * get_num_groups(0) + get_group_id(0)])

__kernel void block_mask(__global const double* n, __global uchar* mask, const int4 N, const int4 B, const double t) {
    const int bz = get_global_id(0), by = get_global_id(1), bx = get_global_id(2);
    uchar m = 0;
    for (int x = bx * B.x; x < min((bx + 1) * B.x, N.x) && !m; x++)
        for (int y = by * B.y; y < min((by + 1) * B.y, N.y) && !m; y++)
            for (int z = bz * B.z; z < min((bz + 1) * B.z, N.z); z++)
                m |= (n[(x * N.y + y) * N.z + z] > t);
    mask[(bx * get_global_size(1) + by) * get_global_size(0) + bz] = m;
}

__kernel void block_margin(__global const uchar* a, __global uchar* b) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    const int nz = get_global_size(0), ny = get_global_size(1), nx = get_global_size(2);
    uchar m = 0;
    for (int i = max(x - 1, 0); i <= min(x + 1, nx - 1); i++)
        for (int j = max(y - 1, 0); j <= min(y + 1, ny - 1); j++)
            for (int k = max(z - 1, 0); k <= min(z + 1, nz - 1); k++) m |= a[(i * ny + j) * nz + k];
    b[(x * ny + y) * nz + z] = m;
}

inline double3 fd_grad_pt(__global const double* n, const int x, const int y, const int z, const int4 N, const double4 ih) {
    const int sy = N.z, sx = N.y * N.z;
    return (double3)(ih.x * D1((n + y * sy + z), x, N.x, sx), ih.y * D1((n + x * sx + z), y, N.y, sy), ih.z * D1((n + x * sx + y * sy), z, N.z, 1));
}

#if XC_MODE == 0
// PBE / PBE0 (EX_SCALE = 1.0 for PBE, 0.75 for PBE0) in FP32 with FP64 input gradients
#define XC_BETA  0.066725f
#define XC_GAMMA 0.031091f
#define XC_MU    0.2195149727645171f
#define XC_KAPPA 0.804f
#define XC_C0I   0.238732414637843f
#define XC_C1   -0.45816529328314287f
#define XC_C2    0.26053088059892404f
#define XC_C3    0.10231023756535741f
#ifndef EX_SCALE
#define EX_SCALE 1.0f
#endif

inline float pbe_G(float rs, float q, float A, float a1, float b1, float b2, float b3, float b4, float* dG) {
    const float Q0 = -2.0f * A * (1.0f + a1 * rs);
    const float Q1 = 2.0f * A * q * (b1 + q * (b2 + q * (b3 + q * b4)));
    const float dQ1 = A * (b1 / q + 2.0f * b2 + q * (3.0f * b3 + 4.0f * b4 * q));
    const float G = Q0 * log1p(1.0f / Q1);
    *dG = -2.0f * A * a1 * G / Q0 - Q0 * dQ1 / (Q1 * (Q1 + 1.0f));
    return G;
}

inline float pbe_eval(float n, float a2, float* v, float* ds) {
    if (n <= 1.0e-12f) { *v = 0.0f; *ds = 0.0f; return 0.0f; }
    const float rs = cbrt(XC_C0I / n);
    const float ex0 = XC_C1 / rs;
    float c = XC_C2 * rs / n; c *= c;
    const float sk = XC_MU * a2 * c / XC_KAPPA, x = 1.0f + sk;
    const float Fx = 1.0f + XC_KAPPA - XC_KAPPA / x;
    const float dFx = XC_MU / (x * x);
    const float ex = (float)EX_SCALE * ex0 * Fx;
    const float dex = (float)EX_SCALE * ((-ex0 / rs) * Fx + ex0 * dFx * 8.0f * c * a2 / rs);
    const float dexda2 = (float)EX_SCALE * ex0 * dFx * c;

    float dec;
    float ec = pbe_G(rs, sqrt(rs), XC_GAMMA, 0.21370f, 7.5957f, 3.5876f, 1.6382f, 0.49294f, &dec);
    const float y = -ec / XC_GAMMA, em1 = expm1(y);
    const float A = XC_BETA / (XC_GAMMA * (em1 != 0.0f ? em1 : y));
    const float dt2 = XC_C3 * rs / (n * n), t2 = fmin(dt2 * a2, 1.0e18f / A);
    const float At2 = A * t2, nom = 1.0f + At2, den = nom + At2 * At2, u = t2 * (nom / den);
    const float gb = XC_GAMMA * XC_BETA / (XC_BETA * u + XC_GAMMA);
    const float dHdt2 = (1.0f + 2.0f * At2) / (den * den) * gb;
    const float dHdA = -(At2 * (2.0f + At2) / den) * (t2 / den * t2) * gb;
    const float Ht = dHdt2 * t2, decda2 = dHdt2 * dt2, He = dHdA * (A * A * (em1 + 1.0f) / XC_BETA);
    ec += XC_GAMMA * log1p((XC_BETA / XC_GAMMA) * u);
    dec += 7.0f * Ht / rs + He * dec;

    *v = ex + ec - rs * (dex + dec) / 3.0f;
    *ds = n * (dexda2 + decda2);
    return n * (ex + ec);
}

__kernel void grid_xc(__global const double* n, __global double* e, __global float4* hv, const int4 N, const double4 ih, __global const uchar* mask) {
    if (!BLOCK(mask)) return;
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    INSIDE(x, y, z, N)
    const int g = (x * N.y + y) * N.z + z;
    const double ng = n[g];
    if (ng <= 1.0e-12) { e[g] = 0.0; hv[g] = (float4)(0.0f); return; }
    const double3 gr = fd_grad_pt(n, x, y, z, N, ih);
    const float3 gf = convert_float3(gr);
    float v, ds;
    e[g] = (double)pbe_eval((float)ng, dot(gf, gf), &v, &ds);
    hv[g] = (float4)(ds * gf.x, ds * gf.y, ds * gf.z, v);
}
#elif XC_MODE == 1
// wB97 family: wb97.cl is prepended (provides double point(double r[1][4], double v[1][4]))
__kernel void grid_xc(__global const double* n, __global double* e, __global float4* hv, const int4 N, const double4 ih, __global const uchar* mask) {
    if (!BLOCK(mask)) return;
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    INSIDE(x, y, z, N)
    const int g = (x * N.y + y) * N.z + z;
    const double ng = n[g];
    if (ng <= 1.0e-12) { e[g] = 0.0; hv[g] = (float4)(0.0f); return; }
    const double3 gr = fd_grad_pt(n, x, y, z, N, ih);
    double r[1][4], v[1][4];
    r[0][0] = ng; r[0][1] = gr.x; r[0][2] = gr.y; r[0][3] = gr.z;
    e[g] = point(r, v);
    // point() puts 2 * de/dsigma * grad_n in v[0][1..3]; total_potential applies -2 * div(hv.xyz)
    hv[g] = (float4)((float)(0.5 * v[0][1]), (float)(0.5 * v[0][2]), (float)(0.5 * v[0][3]), (float)v[0][0]);
}
#elif XC_MODE == 3
// B3LYP (libxc): 0.08*LDA_X + 0.72*B88_X + 0.19*VWN_RPA + 0.81*LYP_C in FP32
inline float b3lyp_eval(float n, float a2, float* v_out, float* ds_out) {
    if (n <= 1.0e-12f) { *v_out = 0.0f; *ds_out = 0.0f; return 0.0f; }
    const float n13 = cbrt(n), n43 = n * n13, inv13 = 1.0f / n13;
    const float gr = sqrt(a2);

    // 1. Slater LDA_X + B88_X (0.08*LDA + 0.72*B88 = 0.80*LDA + 0.72*dB88)
    const float cx = -0.7385587663820224f;
    const float ex_lda = cx * n43, vx_lda = (4.0f / 3.0f) * cx * n13;
    const float beta = 0.0042f, c2_p = 1.2599210498948732f, c2_m = 0.7937005259840998f;
    const float x = c2_p * gr / n43;
    const float ash = asinh(x);
    const float den = 1.0f + 6.0f * beta * x * ash;
    const float gb = -beta * x * x / den;
    const float dg_over_x = -beta * (2.0f + 6.0f * beta * x * (ash - x * rsqrt(1.0f + x * x))) / (den * den);
    const float dg = dg_over_x * x;
    const float ex = 0.80f * ex_lda + 0.72f * c2_m * n43 * gb;
    const float vx = 0.80f * vx_lda + 0.72f * (4.0f / 3.0f) * c2_m * n13 * (gb - x * dg);
    const float ds_x = 0.72f * 0.5f * c2_p * dg_over_x / n43;

    // 2. VWN_RPA (0.19 * VWN_RPA)
    const float rs = 0.6203504908994000f * inv13, sq = sqrt(rs);
    const float A = 0.0310907f, x0 = -0.409286f, b = 13.0720f, c = 42.7198f;
    const float X = rs + b * sq + c, X0 = x0 * x0 + b * x0 + c;
    const float Qv = 0.04489988864f, t = atan(Qv / (2.0f * sq + b));
    const float bx0_X0 = (b * x0) / X0;
    const float ec_vwn = A * (log(rs / X) + (2.0f * b / Qv) * t - bx0_X0 * (log((sq - x0) * (sq - x0) / X) + (2.0f * (b + 2.0f * x0) / Qv) * t));
    const float dec_dsq = A * (2.0f / sq - (2.0f * sq + b) / X - b / X - bx0_X0 * (2.0f / (sq - x0) - (2.0f * sq + b) / X - (b + 2.0f * x0) / X));
    const float vc_vwn = ec_vwn - (sq / 6.0f) * dec_dsq;

    // 3. LYP_C (0.81 * LYP)
    const float al = 0.04918f, bl = 0.132f, cl = 0.2533f, dl_c = 0.349f, CF = 2.8712340001881911f;
    const float u = 1.0f / (1.0f + dl_c * inv13);
    const float efac = native_exp(-cl * inv13) * u; // = om * n^(11/3)
    const float dl = (cl + dl_c * u) * inv13;
    const float du_n = dl_c * u * u * inv13 / 3.0f;           // n * du/dn
    const float ddl_n = -(dl - dl_c * dl_c * u * u * inv13 * inv13) / 3.0f; // n * d(dl)/dn
    const float g_lyp = (-3.0f - 7.0f * dl) * (1.0f / 72.0f);
    const float om_n2 = efac / (n * n13 * n13);               // om * n^2 = efac * n^(-5/3)
    const float e_lyp = -al * n * u - al * bl * CF * efac * n - al * bl * om_n2 * g_lyp * a2;
    const float v_lyp = -al * (u + du_n) - al * bl * CF * efac * (dl + 3.0f) / 3.0f
                      - al * bl * (om_n2 / n) * a2 * (g_lyp * (dl - 5.0f) / 3.0f + (-7.0f / 72.0f) * ddl_n);
    const float ds_lyp = -al * bl * om_n2 * g_lyp;

    *v_out = vx + 0.19f * vc_vwn + 0.81f * v_lyp;
    *ds_out = ds_x + 0.81f * ds_lyp;
    return ex + 0.19f * n * ec_vwn + 0.81f * e_lyp;
}

__kernel void grid_xc(__global const double* n, __global double* e, __global float4* hv, const int4 N, const double4 ih, __global const uchar* mask) {
    if (!BLOCK(mask)) return;
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    INSIDE(x, y, z, N)
    const int g = (x * N.y + y) * N.z + z;
    const double ng = n[g];
    if (ng <= 1.0e-12) { e[g] = 0.0; hv[g] = (float4)(0.0f); return; }
    const double3 gr = fd_grad_pt(n, x, y, z, N, ih);
    const float3 gf = convert_float3(gr);
    float v, ds;
    e[g] = (double)b3lyp_eval((float)ng, dot(gf, gf), &v, &ds);
    hv[g] = (float4)(ds * gf.x, ds * gf.y, ds * gf.z, v);
}
#else
// XC_MODE == 2 (libxc on CPU for arbitrary GGA): GPU computes gradient only
__kernel void grid_grad(__global const double* n, __global float4* rho4, const int4 N, const double4 ih, __global const uchar* mask) {
    if (!BLOCK(mask)) return;
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    INSIDE(x, y, z, N)
    const int g = (x * N.y + y) * N.z + z;
    const double ng = n[g];
    if (ng <= 1.0e-12) { rho4[g] = (float4)(0.0f); return; }
    const double3 gr = fd_grad_pt(n, x, y, z, N, ih);
    rho4[g] = (float4)((float)ng, (float)gr.x, (float)gr.y, (float)gr.z);
}
#endif

// vt = de/dn - 2 div(de/dsigma grad n) + v_es + vbar
__kernel void total_potential(__global const float* hv, __global const double* v_es, __global const double* vbar, __global double* vt, const int4 N, const double4 ih, __global const uchar* margin) {
    const int z = get_global_id(0), y = get_global_id(1), x = get_global_id(2), sy = N.z, sx = N.y * N.z, g = x * sx + y * sy + z;
    INSIDE(x, y, z, N)
    if (!BLOCK(margin)) { vt[g] = v_es[g] + vbar[g]; return; }
    double v = (double)hv[4 * g + 3];
    __global const float* fx = hv + 4 * (y * sy + z);
    __global const float* fy = hv + 4 * (x * sx + z) + 1;
    __global const float* fz = hv + 4 * (x * sx + y * sy) + 2;
    const float3 i3 = convert_float3(ih.xyz);
    v -= 2.0 * (double)(i3.x * D1F(fx, x, N.x, 4 * sx) + i3.y * D1F(fy, y, N.y, 4 * sy) + i3.z * D1F(fz, z, N.z, 4));
    vt[g] = v + v_es[g] + vbar[g];
}

__kernel void energies(__global const double* e, __global const double* v_es, __global const double* rho_e, __global const double* rho_ion, __global const double* vbar, __global double* out, const int ng) {
    const int i = get_global_id(0), stride = get_global_size(0);
    double a = 0.0, b = 0.0, c = 0.0;
    for (int g = i; g < ng; g += stride) {
        const double re = rho_e[g];
        a += e[g];
        b += v_es[g] * (re + rho_ion[g]);
        c += vbar[g] * re;
    }
    out[3 * i] = a; out[3 * i + 1] = b; out[3 * i + 2] = c;
}
