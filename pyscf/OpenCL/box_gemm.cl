// Spatial-Box Compact-AO GEMM XC kernels (Species-Hermite OTF + Direct Contracted GTO)
// + Sparse Block-Diagonal c2s transform kernels.
//
// Architectural properties:
// - Species-deduplicated cubic Hermite tables float2(y, du*dy_du) (~22-45 KB, L1 resident)
//   OR direct contracted GTO evaluation via native_exp2 / exp2 (~0.5 KB in L1/const, zero sqrt/log1p/1/r)
// - Per-shell screening -> compact active Cartesian AO lists (zero MAX_AO_ATOM padding)
// - Activity-sorted super-boxes + 64-pt micro-tile bitmask skip inside vmat_gga_box_gemm*
// - 4x4 register-tiled 64x64x16 GEMM (256 threads = 16x16 WG, 2.0 FMAs/LDS, 0 bank conflicts, 0 spills)
// - Coordinates are split hi + lo (coords[g], coords[ngrids+g]; atom_coords[2*a], [2*a+1]): a single FP32 at |x| ~ 10 bohr is
//   off by ~5e-7, which alone gave 6e-5 Ha/bohr force error on PTCDA. (c_hi - a_hi) is exact near a nucleus.
// - Zero atomics (disjoint split super-boxes -> partial_vmat + reduce_split_vmat)
// - Sparse CSR c2s transform (1-3 nonzeros/row for l<=3 -> replaces 4 dense O(N^3) GEMMs)

#ifdef GTO_FAST_EXP
#define GTO_EXP2(x) native_exp2(x)
#else
#define GTO_EXP2(x) exp2(x)
#endif

// Compile-time, not a kernel argument: a runtime switch keeps both paths live and loses 2/3 of the gain (GTX 1650).
#ifdef PHI_CACHE
#define BOX_PHI(eval) phi[(ao0 + jy) * 64 + col]
#else
#define BOX_PHI(eval) (eval)
#endif

// MGGA (compile-time): 5th component of rho = tau = 1/2 sum D_ij grad_i.grad_j, of wv = weight * dE/dtau / 2 (only the *_gto kernels).
// Pass ic = 0 is the GGA part; passes 1..3 repeat the contraction with d/dx, d/dy, d/dz of the AOs. Without MGGA all of it compiles away.
#ifdef MGGA
#define NVAR 5
#define NPASS 4
#else
#define NVAR 4
#define NPASS 1
#endif
inline float COMP(float4 v, int ic) { return ic == 1 ? v.y : ic == 2 ? v.z : v.w; }  // derivative ic of (value, d/dx, d/dy, d/dz)
inline float4 RHO_PASS(int ic, float4 d) { return ic == 0 ? d : (float4)(0.5f * COMP(d, ic), 0.0f, 0.0f, 0.0f); }
#ifdef MGGA
#define RHO_ADD(i, s) { if (ic == 0) l_rho[i] += (s); else l_tau[i] += (s).x; }
#else
#define RHO_ADD(i, s) l_rho[i] += (s);
#endif

// ============================================================
// Shared Cartesian angular monomial helpers (l = 0..3, codes 0..19)
// ============================================================

inline float apply_ang_val(float x, float y, float z, float R, int ang)
{
    switch (ang) {
        case 0: return R;
        case 1: return R * x;
        case 2: return R * y;
        case 3: return R * z;
        case 4: return R * x * x;
        case 5: return R * x * y;
        case 6: return R * x * z;
        case 7: return R * y * y;
        case 8: return R * y * z;
        case 9: return R * z * z;
        case 10: return R * x * x * x;
        case 11: return R * x * x * y;
        case 12: return R * x * x * z;
        case 13: return R * x * y * y;
        case 14: return R * x * y * z;
        case 15: return R * x * z * z;
        case 16: return R * y * y * y;
        case 17: return R * y * y * z;
        case 18: return R * y * z * z;
        default: return R * z * z * z;
    }
}

inline float4 apply_ang_deriv(float x, float y, float z, float R, float dR_r, int ang)
{
    float gx = dR_r * x, gy = dR_r * y, gz = dR_r * z;
    switch (ang) {
        case 0: return (float4)(R, gx, gy, gz);
        case 1: return (float4)(R * x, fma(gx, x, R), gy * x, gz * x);
        case 2: return (float4)(R * y, gx * y, fma(gy, y, R), gz * y);
        case 3: return (float4)(R * z, gx * z, gy * z, fma(gz, z, R));
        case 4: { float a = x * x; return (float4)(R * a, fma(gx, a, 2.0f * R * x), gy * a, gz * a); }
        case 5: { float a = x * y; return (float4)(R * a, fma(gx, a, R * y), fma(gy, a, R * x), gz * a); }
        case 6: { float a = x * z; return (float4)(R * a, fma(gx, a, R * z), gy * a, fma(gz, a, R * x)); }
        case 7: { float a = y * y; return (float4)(R * a, gx * a, fma(gy, a, 2.0f * R * y), gz * a); }
        case 8: { float a = y * z; return (float4)(R * a, gx * a, fma(gy, a, R * z), fma(gz, a, R * y)); }
        case 9: { float a = z * z; return (float4)(R * a, gx * a, gy * a, fma(gz, a, 2.0f * R * z)); }
        case 10: { float a = x*x*x; return (float4)(R*a, fma(gx, a, 3.0f*R*x*x), gy*a, gz*a); }
        case 11: { float a = x*x*y; return (float4)(R*a, fma(gx, a, 2.0f*R*x*y), fma(gy, a, R*x*x), gz*a); }
        case 12: { float a = x*x*z; return (float4)(R*a, fma(gx, a, 2.0f*R*x*z), gy*a, fma(gz, a, R*x*x)); }
        case 13: { float a = x*y*y; return (float4)(R*a, fma(gx, a, R*y*y), fma(gy, a, 2.0f*R*x*y), gz*a); }
        case 14: { float a = x*y*z; return (float4)(R*a, fma(gx, a, R*y*z), fma(gy, a, R*x*z), fma(gz, a, R*x*y)); }
        case 15: { float a = x*z*z; return (float4)(R*a, fma(gx, a, R*z*z), gy*a, fma(gz, a, 2.0f*R*x*z)); }
        case 16: { float a = y*y*y; return (float4)(R*a, gx*a, fma(gy, a, 3.0f*R*y*y), gz*a); }
        case 17: { float a = y*y*z; return (float4)(R*a, gx*a, fma(gy, a, 2.0f*R*y*z), fma(gz, a, R*y*y)); }
        case 18: { float a = y*z*z; return (float4)(R*a, gx*a, fma(gy, a, R*z*z), fma(gz, a, 2.0f*R*y*z)); }
        default: { float a = z*z*z; return (float4)(R*a, gx*a, gy*a, fma(gz, a, 3.0f*R*z*z)); }
    }
}

inline float apply_ang_aow(float x, float y, float z, float R, float dR_r,
                           float w0, float wx, float wy, float wz, int ang)
{
    float c0 = fma(dR_r, wx * x + wy * y + wz * z, w0 * R);
    switch (ang) {
        case 0: return c0;
        case 1: return fma(c0, x, wx * R);
        case 2: return fma(c0, y, wy * R);
        case 3: return fma(c0, z, wz * R);
        case 4: return fma(c0, x * x, 2.0f * wx * R * x);
        case 5: return fma(c0, x * y, R * fma(wx, y, wy * x));
        case 6: return fma(c0, x * z, R * fma(wx, z, wz * x));
        case 7: return fma(c0, y * y, 2.0f * wy * R * y);
        case 8: return fma(c0, y * z, R * fma(wy, z, wz * y));
        case 9: return fma(c0, z * z, 2.0f * wz * R * z);
        case 10: return fma(c0, x*x*x, 3.0f * wx * R * x*x);
        case 11: return fma(c0, x*x*y, R * (2.0f*wx*x*y + wy*x*x));
        case 12: return fma(c0, x*x*z, R * (2.0f*wx*x*z + wz*x*x));
        case 13: return fma(c0, x*y*y, R * (wx*y*y + 2.0f*wy*x*y));
        case 14: return fma(c0, x*y*z, R * (wx*y*z + wy*x*z + wz*x*y));
        case 15: return fma(c0, x*z*z, R * (wx*z*z + 2.0f*wz*x*z));
        case 16: return fma(c0, y*y*y, 3.0f * wy * R * y*y);
        case 17: return fma(c0, y*y*z, R * (2.0f*wy*y*z + wz*y*y));
        case 18: return fma(c0, y*z*z, R * (wy*z*z + 2.0f*wz*y*z));
        default: return fma(c0, z*z*z, 3.0f * wz * R * z*z);
    }
}

// ============================================================
// Species-deduplicated cubic Hermite radial evaluators
// ============================================================

inline float eval_ao_val_species(
    float4 d, int sp, int ang,
    __global const float2 *sp_rad_node,
    float inv_r0, float inv_du, int nrad)
{
    float x = d.x, y = d.y, z = d.z;
    float r = sqrt(x * x + y * y + z * z);
    float uf = log1p(r * inv_r0) * inv_du;
    int ik = max(0, min((int)floor(uf), nrad - 2));
    float t = clamp(uf - (float)ik, 0.0f, 1.0f);
    float t1m = t - 1.0f;
    int base = sp * nrad + ik;
    float2 n0 = sp_rad_node[base];
    float2 n1 = sp_rad_node[base + 1];
    float dy = n1.x - n0.x;
    float R = n0.x + t * t * (3.0f - 2.0f * t) * dy + t * t1m * (t1m * n0.y + t * n1.y);
    return apply_ang_val(x, y, z, R, ang);
}

inline float4 eval_ao_deriv_species(
    float4 d, int sp, int ang,
    __global const float2 *sp_rad_node,
    float r0, float inv_r0, float inv_du, int nrad)
{
    float x = d.x, y = d.y, z = d.z;
    float r = sqrt(x * x + y * y + z * z);
    float uf = log1p(r * inv_r0) * inv_du;
    int ik = max(0, min((int)floor(uf), nrad - 2));
    float t = clamp(uf - (float)ik, 0.0f, 1.0f);
    float t1m = t - 1.0f;
    int base = sp * nrad + ik;
    float2 n0 = sp_rad_node[base];
    float2 n1 = sp_rad_node[base + 1];
    float dy = n1.x - n0.x;
    float R = n0.x + t * t * (3.0f - 2.0f * t) * dy + t * t1m * (t1m * n0.y + t * n1.y);
    float dR_du = (6.0f * t * (1.0f - t) * dy + (3.0f * t - 1.0f) * t1m * n0.y + t * (3.0f * t - 2.0f) * n1.y) * inv_du;
    float invr = r > 1e-20f ? 1.0f / r : 0.0f;
    float dR_r = (dR_du / (r + r0)) * invr;
    return apply_ang_deriv(x, y, z, R, dR_r, ang);
}

inline float2 eval_aow_val_species(
    float4 d, int sp, int ang,
    float w0, float wx, float wy, float wz,
    __global const float2 *sp_rad_node,
    float r0, float inv_r0, float inv_du, int nrad)
{
    float x = d.x, y = d.y, z = d.z;
    float r = sqrt(x * x + y * y + z * z);
    float uf = log1p(r * inv_r0) * inv_du;
    int ik = max(0, min((int)floor(uf), nrad - 2));
    float t = clamp(uf - (float)ik, 0.0f, 1.0f);
    float t1m = t - 1.0f;
    int base = sp * nrad + ik;
    float2 n0 = sp_rad_node[base];
    float2 n1 = sp_rad_node[base + 1];
    float dy = n1.x - n0.x;
    float R = n0.x + t * t * (3.0f - 2.0f * t) * dy + t * t1m * (t1m * n0.y + t * n1.y);
    float dR_du = (6.0f * t * (1.0f - t) * dy + (3.0f * t - 1.0f) * t1m * n0.y + t * (3.0f * t - 2.0f) * n1.y) * inv_du;
    float invr = r > 1e-20f ? 1.0f / r : 0.0f;
    float dR_r = (dR_du / (r + r0)) * invr;
    return (float2)(apply_ang_aow(x, y, z, R, dR_r, w0, wx, wy, wz, ang), apply_ang_val(x, y, z, R, ang));
}

#if 0  // unused since the vmat block fusion (eval_aow_val_* serves both sides)
inline float eval_aow_species(
    float4 d, int sp, int ang,
    float w0, float wx, float wy, float wz,
    __global const float2 *sp_rad_node,
    float r0, float inv_r0, float inv_du, int nrad)
{
    float x = d.x, y = d.y, z = d.z;
    float r = sqrt(x * x + y * y + z * z);
    float uf = log1p(r * inv_r0) * inv_du;
    int ik = max(0, min((int)floor(uf), nrad - 2));
    float t = clamp(uf - (float)ik, 0.0f, 1.0f);
    float t1m = t - 1.0f;
    int base = sp * nrad + ik;
    float2 n0 = sp_rad_node[base];
    float2 n1 = sp_rad_node[base + 1];
    float dy = n1.x - n0.x;
    float R = n0.x + t * t * (3.0f - 2.0f * t) * dy + t * t1m * (t1m * n0.y + t * n1.y);
    float dR_du = (6.0f * t * (1.0f - t) * dy + (3.0f * t - 1.0f) * t1m * n0.y + t * (3.0f * t - 2.0f) * n1.y) * inv_du;
    float invr = r > 1e-20f ? 1.0f / r : 0.0f;
    float dR_r = (dR_du / (r + r0)) * invr;
    return apply_ang_aow(x, y, z, R, dR_r, w0, wx, wy, wz, ang);
}
#endif

// ============================================================
// Direct contracted GTO radial evaluators (zero sqrt/log1p/1/r)
// sp_gto_range[sp] = (p0, p1)
// sp_gto_prim[k]   = (-alpha * LOG2E, c_k, -2 * alpha * c_k, 4 * alpha^2 * c_k)
// ============================================================

inline float eval_ao_val_gto(
    float4 d, int sp, int ang,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim)
{
    float x = d.x, y = d.y, z = d.z;
    float r2 = x * x + y * y + z * z;
    int2 pr = sp_gto_range[sp];
    float R = 0.0f;
    for (int k = pr.x; k < pr.y; k++) {
        float4 p = sp_gto_prim[k];
        float arg = p.x * r2;
        if (arg > -126.0f) R = fma(p.y, GTO_EXP2(arg), R);
    }
    return apply_ang_val(x, y, z, R, ang);
}

inline float4 eval_ao_deriv_gto(
    float4 d, int sp, int ang,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim)
{
    float x = d.x, y = d.y, z = d.z;
    float r2 = x * x + y * y + z * z;
    int2 pr = sp_gto_range[sp];
    float R = 0.0f;
    float dR_r = 0.0f;
    for (int k = pr.x; k < pr.y; k++) {
        float4 p = sp_gto_prim[k];
        float arg = p.x * r2;
        if (arg > -126.0f) {
            float e = GTO_EXP2(arg);
            R    = fma(p.y, e, R);
            dR_r = fma(p.z, e, dR_r);
        }
    }
    return apply_ang_deriv(x, y, z, R, dR_r, ang);
}

inline float2 eval_aow_val_gto(
    float4 d, int sp, int ang,
    float w0, float wx, float wy, float wz,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim)
{
    float x = d.x, y = d.y, z = d.z;
    float r2 = x * x + y * y + z * z;
    int2 pr = sp_gto_range[sp];
    float R = 0.0f;
    float dR_r = 0.0f;
    for (int k = pr.x; k < pr.y; k++) {
        float4 p = sp_gto_prim[k];
        float arg = p.x * r2;
        if (arg > -126.0f) {
            float e = GTO_EXP2(arg);
            R    = fma(p.y, e, R);
            dR_r = fma(p.z, e, dR_r);
        }
    }
    return (float2)(apply_ang_aow(x, y, z, R, dR_r, w0, wx, wy, wz, ang), apply_ang_val(x, y, z, R, ang));
}

#if 0  // unused since the vmat block fusion (eval_aow_val_* serves both sides)
inline float eval_aow_gto(
    float4 d, int sp, int ang,
    float w0, float wx, float wy, float wz,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim)
{
    float x = d.x, y = d.y, z = d.z;
    float r2 = x * x + y * y + z * z;
    int2 pr = sp_gto_range[sp];
    float R = 0.0f;
    float dR_r = 0.0f;
    for (int k = pr.x; k < pr.y; k++) {
        float4 p = sp_gto_prim[k];
        float arg = p.x * r2;
        if (arg > -126.0f) {
            float e = GTO_EXP2(arg);
            R    = fma(p.y, e, R);
            dR_r = fma(p.z, e, dR_r);
        }
    }
    return apply_ang_aow(x, y, z, R, dR_r, w0, wx, wy, wz, ang);
}
#endif

// ============================================================
// Kernel 0: fill the phi cache of the rho kernels (once per geometry; rho re-reads phi per 64-AO row block)
// ============================================================
__kernel void fill_box_phi(
    __global const float4 *coords, __global const float4 *atom_coords, __global const float2 *sp_rad_node, float inv_r0, float inv_du, int nrad,
    __global const int4 *cart_meta, __global const int *box_ao_off, __global const int *box_ao_list,
    __global float *phi, int ngrids)
{
    int p = get_local_id(0), t = get_group_id(0), g = t * 64 + p;
    float4 cg = (g < ngrids) ? coords[g] : (float4)(0.0f);
    float4 cl = (g < ngrids) ? coords[ngrids + g] : (float4)(0.0f);
    for (int k = box_ao_off[t]; k < box_ao_off[t + 1]; k++) {
        int4 m = cart_meta[box_ao_list[k]];
        phi[k * 64 + p] = (g < ngrids) ? eval_ao_val_species((cg - atom_coords[2 * m.x]) + (cl - atom_coords[2 * m.x + 1]), m.y, m.z, sp_rad_node, inv_r0, inv_du, nrad) : 0.0f;
    }
}

__kernel void fill_box_phi_gto(
    __global const float4 *coords, __global const float4 *atom_coords, __global const int2 *sp_gto_range, __global const float4 *sp_gto_prim,
    __global const int4 *cart_meta, __global const int *box_ao_off, __global const int *box_ao_list,
    __global float *phi, int ngrids)
{
    int p = get_local_id(0), t = get_group_id(0), g = t * 64 + p;
    float4 cg = (g < ngrids) ? coords[g] : (float4)(0.0f);
    float4 cl = (g < ngrids) ? coords[ngrids + g] : (float4)(0.0f);
    for (int k = box_ao_off[t]; k < box_ao_off[t + 1]; k++) {
        int4 m = cart_meta[box_ao_list[k]];
        phi[k * 64 + p] = (g < ngrids) ? eval_ao_val_gto((cg - atom_coords[2 * m.x]) + (cl - atom_coords[2 * m.x + 1]), m.y, m.z, sp_gto_range, sp_gto_prim) : 0.0f;
    }
}

// ============================================================
// Kernel 1a: rho_gga_box_gemm (Species Hermite OTF)
// Local: (16, 16) = 256 threads. One WG per 64-pt grid tile.
// ============================================================
__kernel void rho_gga_box_gemm(
    __global const float4 *coords,       // [ngrids]
    __global const float4 *atom_coords,  // [natoms]
    __global const float2 *sp_rad_node,  // [n_sp_rad, nrad] = (y, du*dy_du)
    __global const int4   *cart_meta,    // [ncart] = (atom_id, sp_rad_id, ang_code, 0)
    __global const float  *dm_cart,      // [ncart, ncart]
    __global const int    *box_ao_off,   // [n_gtile + 1]
    __global const int    *box_ao_list,  // active Cartesian AO indices per 64-pt box
    __global float        *rho,          // [4, ngrids]
    float r0, float inv_r0, float inv_du,
    int nrad, int ncart, int ngrids,
    __global const float *phi)  // phi[k*64+p]: cached AO value of box_ao_list[k] at box point p (read iff PHI_CACHE)
{
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int lid = ly * 16 + lx;
    const int gTile = get_group_id(0);
    const int g0 = gTile * 64;

    __local float4 l_cg[64];
    __local float4 l_cl[64];
    __local float4 l_rho[64];
    __local union {
        float  D_sub[64][17];
        float4 red[16][17];
    } sm;
    __local float  P_sub[16][65];
    __local int    l_i_mu[64];

    if (lid < 64) {
        int g = g0 + lid;
        l_cg[lid] = (g < ngrids) ? coords[g] : (float4)(0.0f);
        l_cl[lid] = (g < ngrids) ? coords[ngrids + g] : (float4)(0.0f);
        l_rho[lid] = (float4)(0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int ao0 = box_ao_off[gTile];
    const int ao1 = box_ao_off[gTile + 1];
    const int n_act = ao1 - ao0;

    for (int i0 = 0; i0 < n_act; i0 += 64) {
        if (lid < 64) {
            int ii = i0 + lid;
            l_i_mu[lid] = (ii < n_act) ? box_ao_list[ao0 + ii] : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float F00=0.f, F01=0.f, F02=0.f, F03=0.f;
        float F10=0.f, F11=0.f, F12=0.f, F13=0.f;
        float F20=0.f, F21=0.f, F22=0.f, F23=0.f;
        float F30=0.f, F31=0.f, F32=0.f, F33=0.f;

        for (int j0 = 0; j0 < n_act; j0 += 16) {
            int jx = j0 + lx;
            int mu_jx = (jx < n_act) ? box_ao_list[ao0 + jx] : -1;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int row = ly + r * 16;
                int mu_i = l_i_mu[row];
                sm.D_sub[row][lx] = (mu_i >= 0 && mu_jx >= 0) ? dm_cart[mu_i * ncart + mu_jx] : 0.0f;
            }

            int jy = j0 + ly;
            if (jy < n_act) {
                int mu_jy = box_ao_list[ao0 + jy];
                int4 meta = cart_meta[mu_jy];
                float4 ac = atom_coords[2 * meta.x], al = atom_coords[2 * meta.x + 1];
                int sp = meta.y, ang = meta.z;
                for (int c = 0; c < 4; c++) {
                    int col = lx + c * 16;
                    P_sub[ly][col] = (g0 + col < ngrids)
                        ? BOX_PHI(eval_ao_val_species((l_cg[col] - ac) + (l_cl[col] - al), sp, ang, sp_rad_node, inv_r0, inv_du, nrad))
                        : 0.0f;
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; c++) P_sub[ly][lx + c * 16] = 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float d0 = sm.D_sub[ly     ][k], d1 = sm.D_sub[ly + 16][k];
                float d2 = sm.D_sub[ly + 32][k], d3 = sm.D_sub[ly + 48][k];
                float p0 = P_sub[k][lx     ], p1 = P_sub[k][lx + 16];
                float p2 = P_sub[k][lx + 32], p3 = P_sub[k][lx + 48];
                F00 = fma(d0, p0, F00); F01 = fma(d0, p1, F01); F02 = fma(d0, p2, F02); F03 = fma(d0, p3, F03);
                F10 = fma(d1, p0, F10); F11 = fma(d1, p1, F11); F12 = fma(d1, p2, F12); F13 = fma(d1, p3, F13);
                F20 = fma(d2, p0, F20); F21 = fma(d2, p1, F21); F22 = fma(d2, p2, F22); F23 = fma(d2, p3, F23);
                F30 = fma(d3, p0, F30); F31 = fma(d3, p1, F31); F32 = fma(d3, p2, F32); F33 = fma(d3, p3, F33);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f);
        float4 acc2 = (float4)(0.0f), acc3 = (float4)(0.0f);
        int mu0 = l_i_mu[ly     ];
        if (mu0 >= 0) {
            int4 m = cart_meta[mu0]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(eval_ao_deriv_species((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F00), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(eval_ao_deriv_species((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F01), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(eval_ao_deriv_species((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F02), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(eval_ao_deriv_species((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F03), acc3);
        }
        int mu1 = l_i_mu[ly + 16];
        if (mu1 >= 0) {
            int4 m = cart_meta[mu1]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(eval_ao_deriv_species((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F10), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(eval_ao_deriv_species((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F11), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(eval_ao_deriv_species((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F12), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(eval_ao_deriv_species((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F13), acc3);
        }
        int mu2 = l_i_mu[ly + 32];
        if (mu2 >= 0) {
            int4 m = cart_meta[mu2]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(eval_ao_deriv_species((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F20), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(eval_ao_deriv_species((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F21), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(eval_ao_deriv_species((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F22), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(eval_ao_deriv_species((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F23), acc3);
        }
        int mu3 = l_i_mu[ly + 48];
        if (mu3 >= 0) {
            int4 m = cart_meta[mu3]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(eval_ao_deriv_species((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F30), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(eval_ao_deriv_species((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F31), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(eval_ao_deriv_species((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F32), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(eval_ao_deriv_species((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_rad_node, r0, inv_r0, inv_du, nrad), (float4)(F33), acc3);
        }
        sm.red[ly][lx] = acc0; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; l_rho[lx] += s; }
        barrier(CLK_LOCAL_MEM_FENCE);
        sm.red[ly][lx] = acc1; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; l_rho[lx + 16] += s; }
        barrier(CLK_LOCAL_MEM_FENCE);
        sm.red[ly][lx] = acc2; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; l_rho[lx + 32] += s; }
        barrier(CLK_LOCAL_MEM_FENCE);
        sm.red[ly][lx] = acc3; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; l_rho[lx + 48] += s; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid < 64) {
        int g = g0 + lid;
        if (g < ngrids) {
            float4 s = l_rho[lid];
            rho[g] = s.x;
            rho[ngrids + g] = 2.0f * s.y;
            rho[2 * ngrids + g] = 2.0f * s.z;
            rho[3 * ngrids + g] = 2.0f * s.w;
        }
    }
}

// ============================================================
// Kernel 1b: rho_gga_box_gemm_gto (Direct contracted GTO OTF)
// ============================================================
__kernel void rho_gga_box_gemm_gto(
    __global const float4 *coords,
    __global const float4 *atom_coords,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim,
    __global const int4   *cart_meta,
    __global const float  *dm_cart,
    __global const int    *box_ao_off,
    __global const int    *box_ao_list,
    __global float        *rho,
    int ncart, int ngrids,
    __global const float *phi)  // phi[k*64+p]: cached AO value of box_ao_list[k] at box point p (read iff PHI_CACHE)
{
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int lid = ly * 16 + lx;
    const int gTile = get_group_id(0);
    const int g0 = gTile * 64;

    __local float4 l_cg[64];
    __local float4 l_cl[64];
    __local float4 l_rho[64];
#ifdef MGGA
    __local float  l_tau[64];
#endif
    __local union {
        float  D_sub[64][17];
        float4 red[16][17];
    } sm;
    __local float  P_sub[16][65];
    __local int    l_i_mu[64];

    if (lid < 64) {
        int g = g0 + lid;
        l_cg[lid] = (g < ngrids) ? coords[g] : (float4)(0.0f);
        l_cl[lid] = (g < ngrids) ? coords[ngrids + g] : (float4)(0.0f);
        l_rho[lid] = (float4)(0.0f);
#ifdef MGGA
        l_tau[lid] = 0.0f;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int ao0 = box_ao_off[gTile];
    const int ao1 = box_ao_off[gTile + 1];
    const int n_act = ao1 - ao0;

    for (int ic = 0; ic < NPASS; ic++)
    for (int i0 = 0; i0 < n_act; i0 += 64) {
        if (lid < 64) {
            int ii = i0 + lid;
            l_i_mu[lid] = (ii < n_act) ? box_ao_list[ao0 + ii] : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float F00=0.f, F01=0.f, F02=0.f, F03=0.f;
        float F10=0.f, F11=0.f, F12=0.f, F13=0.f;
        float F20=0.f, F21=0.f, F22=0.f, F23=0.f;
        float F30=0.f, F31=0.f, F32=0.f, F33=0.f;

        for (int j0 = 0; j0 < n_act; j0 += 16) {
            int jx = j0 + lx;
            int mu_jx = (jx < n_act) ? box_ao_list[ao0 + jx] : -1;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int row = ly + r * 16;
                int mu_i = l_i_mu[row];
                sm.D_sub[row][lx] = (mu_i >= 0 && mu_jx >= 0) ? dm_cart[mu_i * ncart + mu_jx] : 0.0f;
            }

            int jy = j0 + ly;
            if (jy < n_act) {
                int mu_jy = box_ao_list[ao0 + jy];
                int4 meta = cart_meta[mu_jy];
                float4 ac = atom_coords[2 * meta.x], al = atom_coords[2 * meta.x + 1];
                int sp = meta.y, ang = meta.z;
                for (int c = 0; c < 4; c++) {
                    int col = lx + c * 16;
                    P_sub[ly][col] = (g0 + col >= ngrids) ? 0.0f : ic == 0
                        ? BOX_PHI(eval_ao_val_gto((l_cg[col] - ac) + (l_cl[col] - al), sp, ang, sp_gto_range, sp_gto_prim))
                        : COMP(eval_ao_deriv_gto((l_cg[col] - ac) + (l_cl[col] - al), sp, ang, sp_gto_range, sp_gto_prim), ic);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; c++) P_sub[ly][lx + c * 16] = 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float d0 = sm.D_sub[ly     ][k], d1 = sm.D_sub[ly + 16][k];
                float d2 = sm.D_sub[ly + 32][k], d3 = sm.D_sub[ly + 48][k];
                float p0 = P_sub[k][lx     ], p1 = P_sub[k][lx + 16];
                float p2 = P_sub[k][lx + 32], p3 = P_sub[k][lx + 48];
                F00 = fma(d0, p0, F00); F01 = fma(d0, p1, F01); F02 = fma(d0, p2, F02); F03 = fma(d0, p3, F03);
                F10 = fma(d1, p0, F10); F11 = fma(d1, p1, F11); F12 = fma(d1, p2, F12); F13 = fma(d1, p3, F13);
                F20 = fma(d2, p0, F20); F21 = fma(d2, p1, F21); F22 = fma(d2, p2, F22); F23 = fma(d2, p3, F23);
                F30 = fma(d3, p0, F30); F31 = fma(d3, p1, F31); F32 = fma(d3, p2, F32); F33 = fma(d3, p3, F33);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f);
        float4 acc2 = (float4)(0.0f), acc3 = (float4)(0.0f);
        int mu0 = l_i_mu[ly     ];
        if (mu0 >= 0) {
            int4 m = cart_meta[mu0]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F00), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F01), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F02), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F03), acc3);
        }
        int mu1 = l_i_mu[ly + 16];
        if (mu1 >= 0) {
            int4 m = cart_meta[mu1]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F10), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F11), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F12), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F13), acc3);
        }
        int mu2 = l_i_mu[ly + 32];
        if (mu2 >= 0) {
            int4 m = cart_meta[mu2]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F20), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F21), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F22), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F23), acc3);
        }
        int mu3 = l_i_mu[ly + 48];
        if (mu3 >= 0) {
            int4 m = cart_meta[mu3]; float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
            if (g0 + lx      < ngrids) acc0 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F30), acc0);
            if (g0 + lx + 16 < ngrids) acc1 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F31), acc1);
            if (g0 + lx + 32 < ngrids) acc2 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F32), acc2);
            if (g0 + lx + 48 < ngrids) acc3 = fma(RHO_PASS(ic, eval_ao_deriv_gto((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, sp_gto_range, sp_gto_prim)), (float4)(F33), acc3);
        }
        sm.red[ly][lx] = acc0; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; RHO_ADD(lx, s) }
        barrier(CLK_LOCAL_MEM_FENCE);
        sm.red[ly][lx] = acc1; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; RHO_ADD(lx + 16, s) }
        barrier(CLK_LOCAL_MEM_FENCE);
        sm.red[ly][lx] = acc2; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; RHO_ADD(lx + 32, s) }
        barrier(CLK_LOCAL_MEM_FENCE);
        sm.red[ly][lx] = acc3; barrier(CLK_LOCAL_MEM_FENCE);
        if (ly == 0) {
            float4 s = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < 16; k++) s += sm.red[k][lx]; RHO_ADD(lx + 48, s) }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid < 64) {
        int g = g0 + lid;
        if (g < ngrids) {
            float4 s = l_rho[lid];
            rho[g] = s.x;
            rho[ngrids + g] = 2.0f * s.y;
            rho[2 * ngrids + g] = 2.0f * s.z;
            rho[3 * ngrids + g] = 2.0f * s.w;
#ifdef MGGA
            rho[4 * ngrids + g] = l_tau[lid];
#endif
        }
    }
}

// ============================================================
// Kernel 2a: vmat_gga_box_gemm (Species Hermite OTF + 64-pt micro-tile skip)
// tasks[tid] = (split_s, i_off, j_off, req_mask) where req_mask = (1<<ib)|(1<<jb).
// g_per_split is a multiple of 64 so every gt_base aligns with gtile_blk_mask[gt_base>>6].
// ============================================================
__kernel void vmat_gga_box_gemm(
    __global const float4 *coords,
    __global const float4 *atom_coords,
    __global const float2 *sp_rad_node,
    __global const int4   *cart_meta,
    __global const float  *wv,
    __global const int    *sbox_ao_off,
    __global const int    *sbox_ao_list,
    __global const uint   *gtile_blk_mask,  // [n_gtile64]: bit b set iff 64-AO block b active on micro-tile
    __global const int4   *tasks,           // [n_tasks] = (s, i_off, j_off, req_mask)
    __global float        *partial_vmat,    // [nsplit, ncart, ncart]
    float r0, float inv_r0, float inv_du,
    int nrad, int ncart, int ngrids, int g_per_split)
{
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int lid = ly * 16 + lx;
    const int tid = get_group_id(0);

    int4 task = tasks[tid];
    const int s = task.x;
    const int i_off = task.y;
    const int j_off = task.z;
    const uint req_mask = (uint)task.w;
    const int ao0 = sbox_ao_off[s];
    const int n_act = sbox_ao_off[s + 1] - ao0;
    const int g_start = s * g_per_split;
    const int g_end = min(ngrids, g_start + g_per_split);

    __local int   l_i_mu[64];
    __local int   l_j_mu[64];
    __local float AOW_sub[64][17];
    __local float PHI_sub[64][17];

    if (lid < 64) {
        int ii = i_off + lid;
        int jj = j_off + lid;
        l_i_mu[lid] = (ii < n_act) ? sbox_ao_list[ao0 + ii] : -1;
        l_j_mu[lid] = (jj < n_act) ? sbox_ao_list[ao0 + jj] : -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float C00=0.f, C01=0.f, C02=0.f, C03=0.f;
    float C10=0.f, C11=0.f, C12=0.f, C13=0.f;
    float C20=0.f, C21=0.f, C22=0.f, C23=0.f;
    float C30=0.f, C31=0.f, C32=0.f, C33=0.f;

    const int is_diag = (i_off == j_off);
    // Diagonal block: 16 points/step, C = AOW_i^T PHI_i (caller adds the transpose).
    // Off-diagonal (i_off < j_off only): 8 points/step, k = [AOW_i|PHI_i].[PHI_j|AOW_j], so
    // C = AOW_i^T PHI_j + PHI_i^T AOW_j covers both (i,j) and (j,i) with each AO evaluated once.
    const int npt = is_diag ? 16 : 8;
    const int ip = is_diag ? lx : (lx & 7);
    const int side_j = !is_diag && (lx >> 3);
    for (int gt_base = g_start; gt_base < g_end; gt_base += 64) {
        if ((gtile_blk_mask[gt_base >> 6] & req_mask) != req_mask) continue;
        int gt_end = min(g_end, gt_base + 64);
        for (int g0 = gt_base; g0 < gt_end; g0 += npt) {
            int g = g0 + ip;
            int valid = (g < gt_end);
            float4 cg = valid ? coords[g] : (float4)(0.0f);
            float4 cl = valid ? coords[ngrids + g] : (float4)(0.0f);
            float w0 = valid ? wv[g] : 0.0f;
            float wx = valid ? wv[ngrids + g] : 0.0f;
            float wy = valid ? wv[2 * ngrids + g] : 0.0f;
            float wz = valid ? wv[3 * ngrids + g] : 0.0f;

            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int row = ly + r * 16;
                int mu = side_j ? l_j_mu[row] : l_i_mu[row];
                float2 av = (float2)(0.0f);
                if (mu >= 0 && valid) {
                    int4 m = cart_meta[mu];
                    av = eval_aow_val_species((cg - atom_coords[2 * m.x]) + (cl - atom_coords[2 * m.x + 1]), m.y, m.z, w0, wx, wy, wz, sp_rad_node, r0, inv_r0, inv_du, nrad);
                }
                if (is_diag)     { AOW_sub[row][lx] = av.x; PHI_sub[row][lx]     = av.y; }
                else if (side_j) { PHI_sub[row][ip] = av.y; PHI_sub[row][ip + 8] = av.x; }
                else             { AOW_sub[row][ip] = av.x; AOW_sub[row][ip + 8] = av.y; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float a0 = AOW_sub[ly     ][k], a1 = AOW_sub[ly + 16][k];
                float a2 = AOW_sub[ly + 32][k], a3 = AOW_sub[ly + 48][k];
                float b0 = PHI_sub[lx     ][k], b1 = PHI_sub[lx + 16][k];
                float b2 = PHI_sub[lx + 32][k], b3 = PHI_sub[lx + 48][k];
                C00 = fma(a0, b0, C00); C01 = fma(a0, b1, C01); C02 = fma(a0, b2, C02); C03 = fma(a0, b3, C03);
                C10 = fma(a1, b0, C10); C11 = fma(a1, b1, C11); C12 = fma(a1, b2, C12); C13 = fma(a1, b3, C13);
                C20 = fma(a2, b0, C20); C21 = fma(a2, b1, C21); C22 = fma(a2, b2, C22); C23 = fma(a2, b3, C23);
                C30 = fma(a3, b0, C30); C31 = fma(a3, b1, C31); C32 = fma(a3, b2, C32); C33 = fma(a3, b3, C33);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    const int split_off = s * ncart * ncart;
    int mj0 = l_j_mu[lx     ], mj1 = l_j_mu[lx + 16], mj2 = l_j_mu[lx + 32], mj3 = l_j_mu[lx + 48];
    int mi0 = l_i_mu[ly     ];
    if (mi0 >= 0) {
        int base = split_off + mi0 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C00;
        if (mj1 >= 0) partial_vmat[base + mj1] = C01;
        if (mj2 >= 0) partial_vmat[base + mj2] = C02;
        if (mj3 >= 0) partial_vmat[base + mj3] = C03;
    }
    int mi1 = l_i_mu[ly + 16];
    if (mi1 >= 0) {
        int base = split_off + mi1 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C10;
        if (mj1 >= 0) partial_vmat[base + mj1] = C11;
        if (mj2 >= 0) partial_vmat[base + mj2] = C12;
        if (mj3 >= 0) partial_vmat[base + mj3] = C13;
    }
    int mi2 = l_i_mu[ly + 32];
    if (mi2 >= 0) {
        int base = split_off + mi2 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C20;
        if (mj1 >= 0) partial_vmat[base + mj1] = C21;
        if (mj2 >= 0) partial_vmat[base + mj2] = C22;
        if (mj3 >= 0) partial_vmat[base + mj3] = C23;
    }
    int mi3 = l_i_mu[ly + 48];
    if (mi3 >= 0) {
        int base = split_off + mi3 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C30;
        if (mj1 >= 0) partial_vmat[base + mj1] = C31;
        if (mj2 >= 0) partial_vmat[base + mj2] = C32;
        if (mj3 >= 0) partial_vmat[base + mj3] = C33;
    }
}

// ============================================================
// Kernel 2b: vmat_gga_box_gemm_gto (Direct contracted GTO OTF + 64-pt skip)
// ============================================================
__kernel void vmat_gga_box_gemm_gto(
    __global const float4 *coords,
    __global const float4 *atom_coords,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim,
    __global const int4   *cart_meta,
    __global const float  *wv,
    __global const int    *sbox_ao_off,
    __global const int    *sbox_ao_list,
    __global const uint   *gtile_blk_mask,
    __global const int4   *tasks,
    __global float        *partial_vmat,
    int ncart, int ngrids, int g_per_split)
{
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int lid = ly * 16 + lx;
    const int tid = get_group_id(0);

    int4 task = tasks[tid];
    const int s = task.x;
    const int i_off = task.y;
    const int j_off = task.z;
    const uint req_mask = (uint)task.w;
    const int ao0 = sbox_ao_off[s];
    const int n_act = sbox_ao_off[s + 1] - ao0;
    const int g_start = s * g_per_split;
    const int g_end = min(ngrids, g_start + g_per_split);

    __local int   l_i_mu[64];
    __local int   l_j_mu[64];
    __local float AOW_sub[64][17];
    __local float PHI_sub[64][17];

    if (lid < 64) {
        int ii = i_off + lid;
        int jj = j_off + lid;
        l_i_mu[lid] = (ii < n_act) ? sbox_ao_list[ao0 + ii] : -1;
        l_j_mu[lid] = (jj < n_act) ? sbox_ao_list[ao0 + jj] : -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float C00=0.f, C01=0.f, C02=0.f, C03=0.f;
    float C10=0.f, C11=0.f, C12=0.f, C13=0.f;
    float C20=0.f, C21=0.f, C22=0.f, C23=0.f;
    float C30=0.f, C31=0.f, C32=0.f, C33=0.f;

    const int is_diag = (i_off == j_off);
    // Diagonal block: 16 points/step, C = AOW_i^T PHI_i (caller adds the transpose).
    // Off-diagonal (i_off < j_off only): 8 points/step, k = [AOW_i|PHI_i].[PHI_j|AOW_j], so
    // C = AOW_i^T PHI_j + PHI_i^T AOW_j covers both (i,j) and (j,i) with each AO evaluated once.
    const int npt = is_diag ? 16 : 8;
    const int ip = is_diag ? lx : (lx & 7);
    const int side_j = !is_diag && (lx >> 3);
    for (int gt_base = g_start; gt_base < g_end; gt_base += 64) {
        if ((gtile_blk_mask[gt_base >> 6] & req_mask) != req_mask) continue;
        int gt_end = min(g_end, gt_base + 64);
        for (int g0 = gt_base; g0 < gt_end; g0 += npt) {
            int g = g0 + ip;
            int valid = (g < gt_end);
            float4 cg = valid ? coords[g] : (float4)(0.0f);
            float4 cl = valid ? coords[ngrids + g] : (float4)(0.0f);
            float w0 = valid ? wv[g] : 0.0f;
            float wx = valid ? wv[ngrids + g] : 0.0f;
            float wy = valid ? wv[2 * ngrids + g] : 0.0f;
            float wz = valid ? wv[3 * ngrids + g] : 0.0f;

#ifdef MGGA
            const float wt = valid ? wv[4 * ngrids + g] : 0.0f;
            float4 dv[4];  // AOs once per point, then one GEMM per pass
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int mu = side_j ? l_j_mu[ly + r * 16] : l_i_mu[ly + r * 16];
                dv[r] = (float4)(0.0f);
                if (mu >= 0 && valid) {
                    int4 m = cart_meta[mu];
                    dv[r] = eval_ao_deriv_gto((cg - atom_coords[2 * m.x]) + (cl - atom_coords[2 * m.x + 1]), m.y, m.z, sp_gto_range, sp_gto_prim);
                }
            }
#endif
            for (int ic = 0; ic < NPASS; ic++) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int row = ly + r * 16;
                int mu = side_j ? l_j_mu[row] : l_i_mu[row];
                float2 av = (float2)(0.0f);
#ifdef MGGA
                av = ic == 0 ? (float2)(dot((float4)(w0, wx, wy, wz), dv[r]), dv[r].x) : (float2)(0.5f * wt, 1.0f) * COMP(dv[r], ic);  // 0.5: the caller adds the transpose
#else
                if (mu >= 0 && valid) {
                    int4 m = cart_meta[mu];
                    av = eval_aow_val_gto((cg - atom_coords[2 * m.x]) + (cl - atom_coords[2 * m.x + 1]), m.y, m.z, w0, wx, wy, wz, sp_gto_range, sp_gto_prim);
                }
#endif
                if (is_diag)     { AOW_sub[row][lx] = av.x; PHI_sub[row][lx]     = av.y; }
                else if (side_j) { PHI_sub[row][ip] = av.y; PHI_sub[row][ip + 8] = av.x; }
                else             { AOW_sub[row][ip] = av.x; AOW_sub[row][ip + 8] = av.y; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float a0 = AOW_sub[ly     ][k], a1 = AOW_sub[ly + 16][k];
                float a2 = AOW_sub[ly + 32][k], a3 = AOW_sub[ly + 48][k];
                float b0 = PHI_sub[lx     ][k], b1 = PHI_sub[lx + 16][k];
                float b2 = PHI_sub[lx + 32][k], b3 = PHI_sub[lx + 48][k];
                C00 = fma(a0, b0, C00); C01 = fma(a0, b1, C01); C02 = fma(a0, b2, C02); C03 = fma(a0, b3, C03);
                C10 = fma(a1, b0, C10); C11 = fma(a1, b1, C11); C12 = fma(a1, b2, C12); C13 = fma(a1, b3, C13);
                C20 = fma(a2, b0, C20); C21 = fma(a2, b1, C21); C22 = fma(a2, b2, C22); C23 = fma(a2, b3, C23);
                C30 = fma(a3, b0, C30); C31 = fma(a3, b1, C31); C32 = fma(a3, b2, C32); C33 = fma(a3, b3, C33);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }

    const int split_off = s * ncart * ncart;
    int mj0 = l_j_mu[lx     ], mj1 = l_j_mu[lx + 16], mj2 = l_j_mu[lx + 32], mj3 = l_j_mu[lx + 48];
    int mi0 = l_i_mu[ly     ];
    if (mi0 >= 0) {
        int base = split_off + mi0 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C00;
        if (mj1 >= 0) partial_vmat[base + mj1] = C01;
        if (mj2 >= 0) partial_vmat[base + mj2] = C02;
        if (mj3 >= 0) partial_vmat[base + mj3] = C03;
    }
    int mi1 = l_i_mu[ly + 16];
    if (mi1 >= 0) {
        int base = split_off + mi1 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C10;
        if (mj1 >= 0) partial_vmat[base + mj1] = C11;
        if (mj2 >= 0) partial_vmat[base + mj2] = C12;
        if (mj3 >= 0) partial_vmat[base + mj3] = C13;
    }
    int mi2 = l_i_mu[ly + 32];
    if (mi2 >= 0) {
        int base = split_off + mi2 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C20;
        if (mj1 >= 0) partial_vmat[base + mj1] = C21;
        if (mj2 >= 0) partial_vmat[base + mj2] = C22;
        if (mj3 >= 0) partial_vmat[base + mj3] = C23;
    }
    int mi3 = l_i_mu[ly + 48];
    if (mi3 >= 0) {
        int base = split_off + mi3 * ncart;
        if (mj0 >= 0) partial_vmat[base + mj0] = C30;
        if (mj1 >= 0) partial_vmat[base + mj1] = C31;
        if (mj2 >= 0) partial_vmat[base + mj2] = C32;
        if (mj3 >= 0) partial_vmat[base + mj3] = C33;
    }
}

// ============================================================
// Kernel 3: Sparse block-diagonal c2s transforms (1-3 nnz/row for l<=3)
// Replaces 4 dense O(N^3) GEMMs for dm_cart = c2s @ dm @ c2s^T
// and vmat_sph = c2s^T @ vmat @ c2s.
// ============================================================

// Out[R, N] = M_csr[R, K] @ In[K, N]  (dim0=col coalesced, dim1=row)
__kernel void spmm_c2s_left(
    __global const int   *off,
    __global const int   *idx,
    __global const float *val,
    __global const float *In,
    __global float       *Out,
    int R, int N)
{
    int col = get_global_id(0);
    int row = get_global_id(1);
    if (col >= N || row >= R) return;
    int p0 = off[row], p1 = off[row + 1];
    float s = 0.0f;
    for (int p = p0; p < p1; p++)
        s = fma(val[p], In[idx[p] * N + col], s);
    Out[row * N + col] = s;
}

// Out[M_rows, R] = In[M_rows, K] @ M_csr[R, K]^T  (dim0=col, dim1=row)
__kernel void spmm_c2s_right(
    __global const int   *off,
    __global const int   *idx,
    __global const float *val,
    __global const float *In,
    __global float       *Out,
    int M_rows, int R, int K)
{
    int col = get_global_id(0);
    int row = get_global_id(1);
    if (col >= R || row >= M_rows) return;
    int p0 = off[col], p1 = off[col + 1];
    float s = 0.0f;
    int in_base = row * K;
    for (int p = p0; p < p1; p++)
        s = fma(val[p], In[in_base + idx[p]], s);
    Out[row * R + col] = s;
}

// ============================================================
// Kernel 4: GPU Becke molecular grid partition (FP32, cancellation-free)
// Computes dimensionless weight ratio p_owner / sum_i p_i per grid point;
// caller multiplies by FP64 quadrature volume on host.
// ============================================================
__kernel void becke_partition_f32(
    __global const float4 *coords,       // (x, y, z, 0)
    __global const int    *owner,        // owner atom index per grid point
    __global const float4 *atm_coords,   // (ax, ay, az, 0)
    __global const float  *inv_dist,     // natm * natm (0 on diagonal)
    __global const float  *radii_table,  // natm * natm (0 if no radii_adjust)
    __global float        *ratio_out,    // p_owner / sum_p
    __local  float        *l_d,          // natm * WG
    __local  float4       *l_atm,        // natm
    int natm, int ngrids, int has_radii)
{
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    const int ig  = get_global_id(0);

    for (int i = lid; i < natm; i += lsz) {
        l_atm[i] = atm_coords[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ig >= ngrids) return;

    float4 cg = coords[ig];
    int ia_own = owner[ig];

    for (int i = 0; i < natm; i++) {
        float4 a = l_atm[i];
        float dx = cg.x - a.x;
        float dy = cg.y - a.y;
        float dz = cg.z - a.z;
        l_d[i * lsz + lid] = sqrt(dx * dx + dy * dy + dz * dz);
    }

    float sum_p = 0.0f;
    float p_own = 0.0f;
    // Scale per factor: 1.0 (u in [0,2]) avoids both overflow and underflow up to ~100 atoms;
    // sqrt(0.5) extends safe dynamic range to ~240 atoms.
    const float fac_scale = (natm <= 100) ? 1.0f : 0.70710678f;

    for (int i = 0; i < natm; i++) {
        float di = l_d[i * lsz + lid];
        float pi = 1.0f;
        int row = i * natm;
        for (int j = 0; j < natm; j++) {
            if (j == i) continue;
            float dj = l_d[j * lsz + lid];
            float g = (di - dj) * inv_dist[row + j];
            g = fmax(-1.0f, fmin(1.0f, g));
            float u = 1.0f - g;
            if (has_radii) {
                float aij = radii_table[row + j];
                u = u * (1.0f - aij * (1.0f + g));
            }
            // Cancellation-free 3-fold Becke: u_next = u^2 * (1.5 - 0.5*u) = 1 - p(1 - u)
            u = u * u * (1.5f - 0.5f * u);
            u = u * u * (1.5f - 0.5f * u);
            u = u * u * (1.5f - 0.5f * u);
            pi *= (u * fac_scale);
        }
        sum_p += pi;
        if (i == ia_own) p_own = pi;
    }

    ratio_out[ig] = (sum_p > 0.0f) ? (p_own / sum_p) : 0.0f;
}

// ============================================================
// Kernel: force_gga_box_gemm_gto - XC nuclear forces without grid response
//   F_A = -2 sum_g sum_{i in A} [ Z_i grad(phi_i) + X_i grad(w.grad(phi_i)) ],  X = D phi,  Z = D (2 w0 phi + w.grad(phi))
// wv = (w0, wx, wy, wz) with w0 already halved (same buffer as vmat).
// Writes sum_g [...] per active AO of each box: ao_force[k] belongs to box_ao_list[k]; the host sums over atoms in FP64.
// ============================================================
__constant int ANG_LXYZ[20][3] = {
    {0,0,0}, {1,0,0},{0,1,0},{0,0,1}, {2,0,0},{1,1,0},{1,0,1},{0,2,0},{0,1,1},{0,0,2},
    {3,0,0},{2,1,0},{2,0,1},{1,2,0},{1,1,1},{1,0,2},{0,3,0},{0,2,1},{0,1,2},{0,0,3}};

// x^l and its 1st and 2nd derivative, l = 0..3
inline float3 pow_deriv2(float x, int l)
{
    switch (l) {
        case 0:  return (float3)(1.0f, 0.0f, 0.0f);
        case 1:  return (float3)(x, 1.0f, 0.0f);
        case 2:  return (float3)(x * x, 2.0f * x, 2.0f);
        default: return (float3)(x * x * x, 3.0f * x * x, 6.0f * x);
    }
}

inline float3 eval_force_gto(
    float4 d4, int sp, int ang, float4 wv, float X, float Z,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim)
{
    float3 d = d4.xyz, w = wv.yzw;
    float r2 = dot(d, d);
    int2 pr = sp_gto_range[sp];
    float R = 0.0f, R1 = 0.0f, R2 = 0.0f;  // R, R'/r, (R'/r)'/r
    for (int k = pr.x; k < pr.y; k++) {
        float4 p = sp_gto_prim[k];
        float arg = p.x * r2;
        if (arg > -126.0f) {
            float e = GTO_EXP2(arg);
            R  = fma(p.y, e, R);
            R1 = fma(p.z, e, R1);
            R2 = fma(p.w, e, R2);
        }
    }
    float3 a = pow_deriv2(d.x, ANG_LXYZ[ang][0]), b = pow_deriv2(d.y, ANG_LXYZ[ang][1]), c = pow_deriv2(d.z, ANG_LXYZ[ang][2]);
    float A = a.x * b.x * c.x;
    float3 g = (float3)(a.y * b.x * c.x, a.x * b.y * c.x, a.x * b.x * c.y);
    float hxy = a.y * b.y * c.x, hxz = a.y * b.x * c.y, hyz = a.x * b.y * c.y;
    float3 h = (float3)(a.z * b.x * c.x * w.x + hxy * w.y + hxz * w.z,
                        hxy * w.x + a.x * b.z * c.x * w.y + hyz * w.z,
                        hxz * w.x + hyz * w.y + a.x * b.x * c.z * w.z);
    float s = dot(w, d), B = dot(w, g);
    float3 dphi = R1 * A * d + R * g;
    float3 dW = (R2 * s * A + R1 * B) * d + R1 * A * w + R1 * s * g + R * h;
    return Z * dphi + X * dW;
}

// Weights of the pass: (w0, wx, wy, wz), or w_tau along direction ic, so that eval_force_gto(Z = 0) gives w_tau X grad(d_ic phi)
#ifdef MGGA
#define FORCE_WV(i) (ic == 0 ? l_wv[i] : (float4)(0.0f, ic == 1 ? l_wt[i] : 0.0f, ic == 2 ? l_wt[i] : 0.0f, ic == 3 ? l_wt[i] : 0.0f))
#else
#define FORCE_WV(i) l_wv[i]
#endif

__kernel void force_gga_box_gemm_gto(
    __global const float4 *coords,
    __global const float4 *atom_coords,
    __global const int2   *sp_gto_range,
    __global const float4 *sp_gto_prim,
    __global const int4   *cart_meta,
    __global const float  *dm_cart,
    __global const float  *wv,
    __global const int    *box_ao_off,
    __global const int    *box_ao_list,
    __global float4       *ao_force,
    int ncart, int ngrids)
{
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int lid = ly * 16 + lx;
    const int gTile = get_group_id(0);
    const int g0 = gTile * 64;

    __local float4 l_cg[64];
    __local float4 l_cl[64];
    __local float4 l_wv[64];
#ifdef MGGA
    __local float  l_wt[64];
#endif
    __local union {
        float  D_sub[64][17];
        float4 red[16][17];
    } sm;
    __local float  P_sub[16][65];
    __local float  W_sub[16][65];
    __local int    l_i_mu[64];

    if (lid < 64) {
        int g = g0 + lid;
        bool in = g < ngrids;
        l_cg[lid] = in ? coords[g] : (float4)(0.0f);
        l_cl[lid] = in ? coords[ngrids + g] : (float4)(0.0f);
        l_wv[lid] = in ? (float4)(wv[g], wv[ngrids + g], wv[2 * ngrids + g], wv[3 * ngrids + g]) : (float4)(0.0f);
#ifdef MGGA
        l_wt[lid] = in ? wv[4 * ngrids + g] : 0.0f;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int ao0 = box_ao_off[gTile];
    const int n_act = box_ao_off[gTile + 1] - ao0;

    for (int ic = 0; ic < NPASS; ic++)
    for (int i0 = 0; i0 < n_act; i0 += 64) {
        if (lid < 64) {
            int ii = i0 + lid;
            l_i_mu[lid] = (ii < n_act) ? box_ao_list[ao0 + ii] : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float4 X0 = 0.0f, X1 = 0.0f, X2 = 0.0f, X3 = 0.0f;  // [AO row ly+16r] . point lx+16c
        float4 Z0 = 0.0f, Z1 = 0.0f, Z2 = 0.0f, Z3 = 0.0f;

        for (int j0 = 0; j0 < n_act; j0 += 16) {
            int jx = j0 + lx;
            int mu_jx = (jx < n_act) ? box_ao_list[ao0 + jx] : -1;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int mu_i = l_i_mu[ly + r * 16];
                sm.D_sub[ly + r * 16][lx] = (mu_i >= 0 && mu_jx >= 0) ? dm_cart[mu_i * ncart + mu_jx] : 0.0f;
            }
            int jy = j0 + ly;
            int mu_jy = (jy < n_act) ? box_ao_list[ao0 + jy] : -1;
            for (int c = 0; c < 4; c++) {
                int col = lx + c * 16;
                float2 wp = (float2)(0.0f);
                if (mu_jy >= 0 && g0 + col < ngrids) {
                    int4 m = cart_meta[mu_jy];
                    float4 w = l_wv[col];
                    if (ic > 0) wp.y = COMP(eval_ao_deriv_gto((l_cg[col] - atom_coords[2 * m.x]) + (l_cl[col] - atom_coords[2 * m.x + 1]), m.y, m.z, sp_gto_range, sp_gto_prim), ic);
                    else wp = eval_aow_val_gto((l_cg[col] - atom_coords[2 * m.x]) + (l_cl[col] - atom_coords[2 * m.x + 1]), m.y, m.z, 2.0f * w.x, w.y, w.z, w.w, sp_gto_range, sp_gto_prim);
                }
                W_sub[ly][col] = wp.x;
                P_sub[ly][col] = wp.y;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                float4 p = (float4)(P_sub[k][lx], P_sub[k][lx + 16], P_sub[k][lx + 32], P_sub[k][lx + 48]);
                float4 q = (float4)(W_sub[k][lx], W_sub[k][lx + 16], W_sub[k][lx + 32], W_sub[k][lx + 48]);
                float d0 = sm.D_sub[ly     ][k], d1 = sm.D_sub[ly + 16][k];
                float d2 = sm.D_sub[ly + 32][k], d3 = sm.D_sub[ly + 48][k];
                X0 = fma((float4)(d0), p, X0); X1 = fma((float4)(d1), p, X1); X2 = fma((float4)(d2), p, X2); X3 = fma((float4)(d3), p, X3);
                Z0 = fma((float4)(d0), q, Z0); Z1 = fma((float4)(d1), q, Z1); Z2 = fma((float4)(d2), q, Z2); Z3 = fma((float4)(d3), q, Z3);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        for (int r = 0; r < 4; r++) {
            float4 X = r == 0 ? X0 : r == 1 ? X1 : r == 2 ? X2 : X3;
            float4 Z = r == 0 ? Z0 : r == 1 ? Z1 : r == 2 ? Z2 : Z3;
            int mu = l_i_mu[ly + r * 16];
            float3 f = (float3)(0.0f);
            if (mu >= 0) {
                int4 m = cart_meta[mu];
                float4 ac = atom_coords[2 * m.x], al = atom_coords[2 * m.x + 1];
                f += eval_force_gto((l_cg[lx     ] - ac) + (l_cl[lx     ] - al), m.y, m.z, FORCE_WV(lx     ), X.x, Z.x, sp_gto_range, sp_gto_prim);
                f += eval_force_gto((l_cg[lx + 16] - ac) + (l_cl[lx + 16] - al), m.y, m.z, FORCE_WV(lx + 16), X.y, Z.y, sp_gto_range, sp_gto_prim);
                f += eval_force_gto((l_cg[lx + 32] - ac) + (l_cl[lx + 32] - al), m.y, m.z, FORCE_WV(lx + 32), X.z, Z.z, sp_gto_range, sp_gto_prim);
                f += eval_force_gto((l_cg[lx + 48] - ac) + (l_cl[lx + 48] - al), m.y, m.z, FORCE_WV(lx + 48), X.w, Z.w, sp_gto_range, sp_gto_prim);
            }
            sm.red[ly][lx] = (float4)(f, 0.0f);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lx == 0 && mu >= 0) {
                float4 s = (float4)(0.0f);
                for (int k = 0; k < 16; k++) s += sm.red[ly][k];
                if (ic > 0) s += ao_force[ao0 + i0 + ly + r * 16];
                ao_force[ao0 + i0 + ly + r * 16] = s;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

// ============================================================
// Incremental vmat: V is linear in wv, so only 64-pt tiles whose wv changed are integrated again.
// Score = sum |wv - wv_ref| sqrt(rho): an occupied orbital is ~sqrt(rho), so this follows the orbital gradient.
// A skipped tile keeps its wv_ref, so its error stays below eps and does not add up over calls. eps < 0: all tiles.
// ============================================================
__kernel void wv_increment(
    __global const float *rho, __global const float *wv, __global float *wv_ref, __global float *dwv,
    __global const uint *mask, __global uint *mask_out, int ngrids, float eps)
{
    const int g = get_global_id(0), t = get_group_id(0);
    float s = 0.0f;
    if (g < ngrids) {
        for (int c = 0; c < 4; c++) s += fabs(wv[c * ngrids + g] - wv_ref[c * ngrids + g]);
        s *= sqrt(fabs(rho[g]));
#ifdef MGGA
        s += fabs(wv[4 * ngrids + g] - wv_ref[4 * ngrids + g]) * sqrt(2.0f * fabs(rho[4 * ngrids + g]));  // |grad orbital| ~ sqrt(2 tau)
#endif
    }
    __local float l_s[64];
    l_s[get_local_id(0)] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    s = 0.0f;
    for (int i = 0; i < 64; i++) s += l_s[i];
    const int act = s > eps;
    if (get_local_id(0) == 0) mask_out[t] = act ? mask[t] : 0u;
    if (act && g < ngrids) {
        for (int c = 0; c < NVAR; c++) { int k = c * ngrids + g; dwv[k] = wv[k] - wv_ref[k]; wv_ref[k] = wv[k]; }
    }
}
