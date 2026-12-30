// Uniform-grid 2-level GTO Block-GEMM kernels for GPW (scalar rho, scalar Vmat, 1st-deriv grid forces).
// Combines GPAW's block_gemm.cl architecture (8x8x8 blocks, Verlet skin, cached Phi_buf, per-tile dead-orbital
// pruning, 64-bit int deterministic Vmat, ATOM_TO_POINT split coordinates) with PySCF direct contracted GTOs
// (native_exp2, Cartesian l<=3, zero Hermite tables) + fine tight-shell residual kernels.
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable

#ifndef MAX_TASK_ATOMS
#define MAX_TASK_ATOMS 64
#endif
#ifndef MAX_BLOCK_ORBS
#define MAX_BLOCK_ORBS 512
#endif
#ifndef GTO_FAST_EXP
#define GTO_FAST_EXP 1
#endif

#if GTO_FAST_EXP
#define GTO_EXP2(x) native_exp2(x)
#else
#define GTO_EXP2(x) exp2(x)
#endif

#define NLIST 17
#define VMAT_SCALE 1099511627776.0f  // 2^40 (exact in FP32, resolution ~1e-12 Ha)

typedef struct {
    float4 origin;   // (ox, oy, oz, h)
    int4   ngrid;    // (nx, ny, nz, 0)
} GridSpec;

typedef struct {
    float4 pos_rcut; // (x, y, z, atom_rcut)
    float4 frac;     // (pos - origin)/h - rint((pos - origin)/h), from FP64
    int4   cell;     // rint((pos - origin)/h)
    int    sh0;      // first shell index in atom_sh[]
    int    nsh;      // number of shells on this atom
    int    i0orb;    // first Cartesian AO index in global basis
    int    norb;     // total Cartesian AOs on this atom (sum over its shells)
} AtomData;

typedef struct {
    int   p0;        // start in sp_prim[]
    int   p1;        // end in sp_prim[]
    int   l;         // angular momentum 0..3
    float rcut2;     // shell cutoff^2 (Bohr^2)
} ShellData;

typedef struct {
    int x, y, z, w;  // 8x8x8 block coordinates
    int na;          // number of overlapping atoms
    int orb_offset;  // row offset in batch Phi_buf (in rows of 512)
    int n_orbs;      // M_blk: total AOs in this block
    int gorb_offset; // offset in block_gorb[]
} BlockTask;

typedef struct {
    int block_idx;
    int m0;
    int n0;
    int pad;
} GemmTile;

#define ATOM_TO_POINT(gx, gy, gz, ad, h) ((float3)(((float)((gx) - (ad).cell.x) - (ad).frac.x) * (h), ((float)((gy) - (ad).cell.y) - (ad).frac.y) * (h), ((float)((gz) - (ad).cell.z) - (ad).frac.z) * (h)))

// ---------------------------------------------------------------------------
// 0. Gather-Based Block Task Builder with Verlet Skin (zero atomics)
// ---------------------------------------------------------------------------
__kernel void build_block_tasks_gather(
    __global const GridSpec* grid,
    const int natoms,
    __global const AtomData* atoms,
    const int nbx, const int nby, const int nbz,
    const int nMaxAtom,
    const float r_skin,
    __global int* block_counts,
    __global int* block_atoms
) {
    const int b_idx = get_global_id(0);
    if (b_idx >= nbx * nby * nbz) return;
    const int bz = b_idx % nbz;
    const int tmp = b_idx / nbz;
    const int by = tmp % nby;
    const int bx = tmp / nby;
    const float h = grid->origin.w;
    const float3 org = grid->origin.xyz;
    const int3 ng = grid->ngrid.xyz;
    const float3 bmin = org + (float3)(bx * 8 * h, by * 8 * h, bz * 8 * h);
    const float3 bmax = org + (float3)(min(bx * 8 + 7, ng.x - 1) * h, min(by * 8 + 7, ng.y - 1) * h, min(bz * 8 + 7, ng.z - 1) * h);
    int cnt = 0;
    __global int* out = block_atoms + b_idx * nMaxAtom;
    for (int ia = 0; ia < natoms; ++ia) {
        const float4 pr = atoms[ia].pos_rcut;
        const float r = pr.w + r_skin;
        if (pr.w <= 0.0f) continue;
        const float3 c = clamp(pr.xyz, bmin, bmax);
        const float3 d = pr.xyz - c;
        if (dot(d, d) <= r * r && cnt < nMaxAtom) out[cnt++] = ia;
    }
    block_counts[b_idx] = cnt;
}

// ---------------------------------------------------------------------------
// 1. Cartesian GTO radial + angular helpers (l = 0..3, PySCF libcint ordering)
//    sp_prim[k] = (-alpha * LOG2E, c_k, -2 * alpha * c_k, 0)
// ---------------------------------------------------------------------------
inline void eval_gto_rad_val(float r2, int p0, int p1, __global const float4* sp_prim, float* out_R) {
    float R = 0.0f;
    for (int k = p0; k < p1; ++k) {
        const float4 p = sp_prim[k];
        const float arg = p.x * r2;
        if (arg > -126.0f) R = fma(p.y, GTO_EXP2(arg), R);
    }
    *out_R = R;
}

inline void eval_gto_rad_deriv(float r2, int p0, int p1, __global const float4* sp_prim, float* out_R, float* out_G) {
    float R = 0.0f, G = 0.0f;
    for (int k = p0; k < p1; ++k) {
        const float4 p = sp_prim[k];
        const float arg = p.x * r2;
        if (arg > -126.0f) {
            const float e = GTO_EXP2(arg);
            R = fma(p.y, e, R);
            G = fma(p.z, e, G);
        }
    }
    *out_R = R;
    *out_G = G;
}

// Evaluate Phi[M_blk, 512] ONCE per geometry for all active 8x8x8 blocks (WGS=128)
__kernel void gpw_eval_ao(
    __global const GridSpec* grid,
    __global const AtomData* atoms,
    __global const ShellData* shells,
    __global const float4* sp_prim,
    __global const BlockTask* tasks,
    __global const int* task_atoms,
    const int nMaxAtom,
    const int batch_start,
    const int n_batch,
    __global float* phi_buf
) {
    const int ib = get_group_id(0), lid = get_local_id(0), lsz = get_local_size(0);
    if (ib >= n_batch) return;
    const int it = batch_start + ib;
    const BlockTask task = tasks[it];
    const int na = min(task.na, MAX_TASK_ATOMS);
    __local AtomData l_atoms[MAX_TASK_ATOMS];
    for (int i = lid; i < na; i += lsz) l_atoms[i] = atoms[task_atoms[it * nMaxAtom + i]];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int3 ng = grid->ngrid.xyz;
    const float h = grid->origin.w;
    const int bx8 = task.x * 8, by8 = task.y * 8, bz8 = task.z * 8;

    for (int v = lid; v < 512; v += lsz) {
        const int gx = bx8 + ((v >> 6) & 7), gy = by8 + ((v >> 3) & 7), gz = bz8 + (v & 7);
        const int inb = (gx < ng.x && gy < ng.y && gz < ng.z);
        int m_cur = task.orb_offset;
        for (int ia_loc = 0; ia_loc < na; ++ia_loc) {
            const AtomData ad = l_atoms[ia_loc];
            const float3 d = ATOM_TO_POINT(gx, gy, gz, ad, h);
            const float r2 = dot(d, d);
            const float rcut = ad.pos_rcut.w;
            if (!inb || r2 > rcut * rcut) {
                for (int k = 0; k < ad.norb; ++k) phi_buf[(m_cur + k) * 512 + v] = 0.0f;
                m_cur += ad.norb;
                continue;
            }
            const float x = d.x, y = d.y, z = d.z;
            for (int is = 0; is < ad.nsh; ++is) {
                const ShellData sh = shells[ad.sh0 + is];
                const int l = sh.l;
                const int nc = (l + 1) * (l + 2) / 2;
                if (r2 > sh.rcut2) {
                    for (int k = 0; k < nc; ++k) phi_buf[(m_cur + k) * 512 + v] = 0.0f;
                    m_cur += nc;
                    continue;
                }
                float R;
                eval_gto_rad_val(r2, sh.p0, sh.p1, sp_prim, &R);
                const int idx0 = m_cur * 512 + v;
                if (l == 0) {
                    phi_buf[idx0] = R;
                } else if (l == 1) {
                    phi_buf[idx0]        = R * x;
                    phi_buf[idx0 + 512]  = R * y;
                    phi_buf[idx0 + 1024] = R * z;
                } else if (l == 2) {
                    phi_buf[idx0]        = R * x * x;
                    phi_buf[idx0 + 512]  = R * x * y;
                    phi_buf[idx0 + 1024] = R * x * z;
                    phi_buf[idx0 + 1536] = R * y * y;
                    phi_buf[idx0 + 2048] = R * y * z;
                    phi_buf[idx0 + 2560] = R * z * z;
                } else {
                    const float xx = x * x, yy = y * y, zz = z * z;
                    phi_buf[idx0]        = R * xx * x;
                    phi_buf[idx0 + 512]  = R * xx * y;
                    phi_buf[idx0 + 1024] = R * xx * z;
                    phi_buf[idx0 + 1536] = R * x * yy;
                    phi_buf[idx0 + 2048] = R * x * y * z;
                    phi_buf[idx0 + 2560] = R * x * zz;
                    phi_buf[idx0 + 3072] = R * yy * y;
                    phi_buf[idx0 + 3584] = R * yy * z;
                    phi_buf[idx0 + 4096] = R * y * zz;
                    phi_buf[idx0 + 4608] = R * zz * z;
                }
                m_cur += nc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Per-tile dead-orbital pruning (exact port of GPAW bg_row_masks / bg_compact_rows)
// ---------------------------------------------------------------------------
__kernel void gpw_row_masks(
    __global const float* phi_buf,
    __global const int* block_gorb,
    __global const int* orb_shell, // [global_cart_ao]: offset_in_shell + 256 * shell_nc
    const int gorb_start,
    const int total_rows,
    __global int* row_mask
) {
    const int row = get_global_id(0);
    if (row >= total_rows) return;
    const int sh = orb_shell[block_gorb[gorb_start + row]], n = sh >> 8;
    if (sh & 255) return;
    int mask = 0;
    for (int t = 0; t < 16; ++t) {
        int found = 0;
        for (int i = 0; i < 2 * n && !found; ++i)
            found = any(vload16(0, phi_buf + (row + i / 2) * 512 + t * 32 + (i & 1) * 16) != 0.0f);
        mask |= found << t;
    }
    for (int i = 0; i < n; ++i) row_mask[row + i] = mask;
}

__kernel void gpw_compact_rows(
    __global const BlockTask* tasks,
    __global const int* block_gorb,
    __global const int* row_mask,
    const int batch_start,
    __global int2* rows,
    __global int* n_rows,
    __global int* chunk_mask
) {
    const int t = get_global_id(0), it = batch_start + get_global_id(1);
    const BlockTask task = tasks[it];
    __global int2* out = rows + task.orb_offset * NLIST + t * task.n_orbs;
    const int want = t < 16 ? (1 << t) : 0xFFFF;
    int n = 0, chunk = 0;
    for (int pass = 0; pass < (t < 16 ? 1 : 3); ++pass) {
        for (int m = 0; m < task.n_orbs; ++m) {
            const int mask = row_mask[task.orb_offset + m], count = popcount(mask);
            if (!(mask & want) || (t == 16 && pass != (count < 16) + (count < 8))) continue;
            out[n] = (int2)(task.orb_offset + m, block_gorb[task.gorb_offset + m]);
            chunk |= mask;
            n++;
            if (t == 16 && (n & 31) == 0) { chunk_mask[it * 16 + n / 32 - 1] = chunk; chunk = 0; }
        }
    }
    if (t == 16 && (n & 31)) chunk_mask[it * 16 + n / 32] = chunk;
    n_rows[it * NLIST + t] = n;
}

// ---------------------------------------------------------------------------
// 3. Coarse Density GEMM: 32 voxels/WG, 4x2 register-blocked (WGS=128, high occupancy)
// ---------------------------------------------------------------------------
__kernel void gpw_density_gemm(
    __global const GridSpec* grid,
    __global const BlockTask* tasks,
    __global const int2* rows,
    __global const int* n_rows,
    __global const float* dm,
    const int norb_total,
    __global const float* phi_buf,
    const int batch_start,
    const int n_batch,
    const int write_X,
    __global float* X_buf,
    __global float* out_rho
) {
    const int wg_id = get_group_id(0);
    const int ib = wg_id >> 4, v_tile = wg_id & 15;
    if (ib >= n_batch) return;
    const int it = batch_start + ib;
    const int lid = get_local_id(0), tx = lid & 15, ty = lid >> 4;
    const BlockTask task = tasks[it];
    const int M_lim = n_rows[it * NLIST + v_tile];
    if (M_lim == 0) return;
    __global const int2* list = rows + task.orb_offset * NLIST + v_tile * task.n_orbs;
    const int v0 = v_tile * 32;

    __local float Ds[32][33], Ps[32][33], l_rho[8][33];
    __local int2 l_row[MAX_BLOCK_ORBS];
    for (int i = lid; i < M_lim; i += 128) l_row[i] = list[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int k_loc = lid & 31, r_base = lid >> 5, r0 = ty * 4, c0 = tx * 2;
    float rp0 = 0.0f, rp1 = 0.0f;

    for (int m0 = 0; m0 < M_lim; m0 += 32) {
        const int rem_m = min(32, M_lim - m0);
        float x00=0, x01=0, x10=0, x11=0, x20=0, x21=0, x30=0, x31=0;
        const int k_start = write_X ? 0 : m0;
        for (int k0 = k_start; k0 < M_lim; k0 += 32) {
            const int rem_k = min(32, M_lim - k0);
            const float pairsym = (!write_X && k0 > m0) ? 2.0f : 1.0f;
            const int gk = (k_loc < rem_k) ? l_row[k0 + k_loc].y : 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int rm = r * 4 + r_base;
                Ds[rm][k_loc] = (rm < rem_m && k_loc < rem_k) ? (pairsym * dm[l_row[m0 + rm].y * norb_total + gk]) : 0.0f;
                Ps[rm][k_loc] = (rm < rem_k) ? phi_buf[l_row[k0 + rm].x * 512 + v0 + k_loc] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                float d0 = Ds[r0+0][k], d1 = Ds[r0+1][k], d2 = Ds[r0+2][k], d3 = Ds[r0+3][k];
                float p0 = Ps[k][c0], p1 = Ps[k][c0 + 1];
                x00 = fma(d0, p0, x00); x01 = fma(d0, p1, x01);
                x10 = fma(d1, p0, x10); x11 = fma(d1, p1, x11);
                x20 = fma(d2, p0, x20); x21 = fma(d2, p1, x21);
                x30 = fma(d3, p0, x30); x31 = fma(d3, p1, x31);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int rm = r * 4 + r_base;
            Ps[rm][k_loc] = (rm < rem_m) ? phi_buf[l_row[m0 + rm].x * 512 + v0 + k_loc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r0 + 0 < rem_m) {
            rp0 = fma(Ps[r0+0][c0], x00, rp0); rp1 = fma(Ps[r0+0][c0+1], x01, rp1);
            if (write_X) { int b = l_row[m0+r0+0].x * 512 + v0 + c0; X_buf[b] = x00; X_buf[b+1] = x01; }
        }
        if (r0 + 1 < rem_m) {
            rp0 = fma(Ps[r0+1][c0], x10, rp0); rp1 = fma(Ps[r0+1][c0+1], x11, rp1);
            if (write_X) { int b = l_row[m0+r0+1].x * 512 + v0 + c0; X_buf[b] = x10; X_buf[b+1] = x11; }
        }
        if (r0 + 2 < rem_m) {
            rp0 = fma(Ps[r0+2][c0], x20, rp0); rp1 = fma(Ps[r0+2][c0+1], x21, rp1);
            if (write_X) { int b = l_row[m0+r0+2].x * 512 + v0 + c0; X_buf[b] = x20; X_buf[b+1] = x21; }
        }
        if (r0 + 3 < rem_m) {
            rp0 = fma(Ps[r0+3][c0], x30, rp0); rp1 = fma(Ps[r0+3][c0+1], x31, rp1);
            if (write_X) { int b = l_row[m0+r0+3].x * 512 + v0 + c0; X_buf[b] = x30; X_buf[b+1] = x31; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    l_rho[ty][c0] = rp0; l_rho[ty][c0 + 1] = rp1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 32) {
        float sum = l_rho[0][lid] + l_rho[1][lid] + l_rho[2][lid] + l_rho[3][lid]
                  + l_rho[4][lid] + l_rho[5][lid] + l_rho[6][lid] + l_rho[7][lid];
        int v = v0 + lid;
        int gx = task.x * 8 + ((v >> 6) & 7), gy = task.y * 8 + ((v >> 3) & 7), gz = task.z * 8 + (v & 7);
        int3 ng = grid->ngrid.xyz;
        if (gx < ng.x && gy < ng.y && gz < ng.z) out_rho[(gx * ng.y + gy) * ng.z + gz] = sum;
    }
}

// ---------------------------------------------------------------------------
// 4. Coarse Scalar Vmat: V = (wv * Phi) @ Phi^T, 64-bit integer atomics (WGS=64)
// ---------------------------------------------------------------------------
__kernel void gpw_vmat_fused_wv(
    __global const GridSpec* grid,
    __global const BlockTask* tasks,
    __global const int2* rows,
    __global const int* n_rows,
    __global const int* chunk_mask,
    __global const GemmTile* tiles,
    const int n_tiles,
    __global const float* wv,
    __global const float* phi_buf,
    __global long* vmat,
    const int norb_total
) {
    const int itile = get_group_id(0);
    if (itile >= n_tiles) return;
    const int lid = get_local_id(0), tx = lid & 7, ty = lid >> 3;
    const GemmTile gt = tiles[itile];
    const BlockTask task = tasks[gt.block_idx];
    const int M = n_rows[gt.block_idx * NLIST + 16];
    if (gt.m0 >= M || gt.n0 >= M) return;
    const int mask = chunk_mask[gt.block_idx * 16 + gt.m0 / 32] & chunk_mask[gt.block_idx * 16 + gt.n0 / 32];
    if (!mask) return;
    __global const int2* list = rows + task.orb_offset * NLIST + 16 * task.n_orbs;
    const int rem_m = min(32, M - gt.m0), rem_n = min(32, M - gt.n0);
    __local int2 l_m[32], l_n[32];
    if (lid < rem_m) l_m[lid] = list[gt.m0 + lid];
    if (lid < rem_n) l_n[lid] = list[gt.n0 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);
    const int same_tile = (gt.m0 == gt.n0);

    const int3 ng = grid->ngrid.xyz;
    const int bx8 = task.x * 8, by8 = task.y * 8, bz8 = task.z * 8;
    __local float As[32][33], Bs[32][33], wv_s[32];
    float s[16] = {0.0f};
    const int k_loc = lid & 31, r_base = lid >> 5, r0 = ty * 4, n0 = tx * 4;

    for (int k0 = 0; k0 < 512; k0 += 32) {
        if (!((mask >> (k0 / 32)) & 1)) continue;
        if (lid < 32) {
            int v = k0 + lid;
            int gx = bx8 + ((v >> 6) & 7), gy = by8 + ((v >> 3) & 7), gz = bz8 + (v & 7);
            wv_s[lid] = (gx < ng.x && gy < ng.y && gz < ng.z) ? wv[(gx * ng.y + gy) * ng.z + gz] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float w = wv_s[k_loc];
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            int rm = r * 2 + r_base;
            float p_m = (rm < rem_m) ? phi_buf[l_m[rm].x * 512 + k0 + k_loc] : 0.0f;
            As[rm][k_loc] = w * p_m;
            Bs[rm][k_loc] = same_tile ? p_m : ((rm < rem_n) ? phi_buf[l_n[rm].x * 512 + k0 + k_loc] : 0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0=As[r0+0][k], a1=As[r0+1][k], a2=As[r0+2][k], a3=As[r0+3][k];
            float b0=Bs[n0+0][k], b1=Bs[n0+1][k], b2=Bs[n0+2][k], b3=Bs[n0+3][k];
            c00=fma(a0,b0,c00); c01=fma(a0,b1,c01); c02=fma(a0,b2,c02); c03=fma(a0,b3,c03);
            c10=fma(a1,b0,c10); c11=fma(a1,b1,c11); c12=fma(a1,b2,c12); c13=fma(a1,b3,c13);
            c20=fma(a2,b0,c20); c21=fma(a2,b1,c21); c22=fma(a2,b2,c22); c23=fma(a2,b3,c23);
            c30=fma(a3,b0,c30); c31=fma(a3,b1,c31); c32=fma(a3,b2,c32); c33=fma(a3,b3,c33);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        s[0]+=c00; s[1]+=c01; s[2]+=c02; s[3]+=c03; s[4]+=c10; s[5]+=c11; s[6]+=c12; s[7]+=c13;
        s[8]+=c20; s[9]+=c21; s[10]+=c22; s[11]+=c23; s[12]+=c30; s[13]+=c31; s[14]+=c32; s[15]+=c33;
    }
    for (int i = 0; i < 16; ++i) {
        const int rm = r0 + (i >> 2), rn = n0 + (i & 3);
        if (rm >= rem_m || rn >= rem_n || (same_tile && rm > rn) || s[i] == 0.0f) continue;
        const int gm = l_m[rm].y, gn = l_n[rn].y;
        atom_add(&vmat[min(gm, gn) * norb_total + max(gm, gn)], convert_long(s[i] * VMAT_SCALE));
    }
}

__kernel void gpw_mirror(__global long* v, __global float* out_f, const int n) {
    const int i = get_global_id(1), j = get_global_id(0);
    if (i >= n || j >= n) return;
    const int p = min(i, j), q = max(i, j);
    out_f[i * n + j] = (float)((double)v[p * n + q] * (1.0 / (double)VMAT_SCALE));
}

// ---------------------------------------------------------------------------
// 5. Fine Tight-Shell Residual: PRUNED + COALESCED SMEM-TILED GEMM kernels
//    - gpw_tight_density_add: 32 voxels/WG, WGS=128 (4x2 reg tile), per-tile dead-row pruned!
//    - gpw_tight_vmat_tiled:  32x32 tiles of (Mt_act x (Mt_act + Ms_act)), WGS=64, chunk-masked!
// ---------------------------------------------------------------------------
__kernel void gpw_tight_density_add(
    __global const GridSpec* grid,
    __global const BlockTask* tasks_t,
    __global const int2* rows_t,
    __global const int* n_rows_t,
    __global const BlockTask* tasks_s,
    __global const int2* rows_s,
    __global const int* n_rows_s,
    __global const float* dm,
    const int norb_total,
    __global const float* phi_t,
    __global const float* phi_s,
    const int n_blocks,
    const int write_X,
    __global float* X_t_buf,     // [orbs_t * 512]: pre-zeroed when write_X
    __global float* X_st_buf,    // [orbs_s * 512]: pre-zeroed when write_X
    __global double* rho_f       // IN-PLACE += drho_f on fine grid!
) {
    const int wg_id = get_group_id(0);
    const int ib = wg_id >> 4, v_tile = wg_id & 15;
    if (ib >= n_blocks) return;
    const int Mt = n_rows_t[ib * NLIST + v_tile];
    if (Mt == 0) return;
    const int Ms = n_rows_s[ib * NLIST + v_tile];

    const int lid = get_local_id(0), tx = lid & 15, ty = lid >> 4;
    const int k_loc = lid & 31, r_base = lid >> 5, r0 = ty * 4, c0 = tx * 2;
    const int v0 = v_tile * 32;
    const BlockTask tt = tasks_t[ib], ts = tasks_s[ib];
    __global const int2* list_t = rows_t + tt.orb_offset * NLIST + v_tile * tt.n_orbs;
    __global const int2* list_s = rows_s + ts.orb_offset * NLIST + v_tile * ts.n_orbs;

    __local float Ds[32][33], Ps[32][33], l_rho[8][33];
    __local int2 l_rt[128], l_rs[MAX_BLOCK_ORBS];
    for (int i = lid; i < Mt; i += 128) l_rt[i] = list_t[i];
    for (int i = lid; i < Ms; i += 128) l_rs[i] = list_s[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    float rp0 = 0.0f, rp1 = 0.0f;
    for (int m0 = 0; m0 < Mt; m0 += 32) {
        const int rem_m = min(32, Mt - m0);
        float tt00=0, tt01=0, tt10=0, tt11=0, tt20=0, tt21=0, tt30=0, tt31=0;
        float ts00=0, ts01=0, ts10=0, ts11=0, ts20=0, ts21=0, ts30=0, ts31=0;

        // 1. X_tt = D_tt @ Phi_t
        for (int k0 = 0; k0 < Mt; k0 += 32) {
            const int rem_k = min(32, Mt - k0);
            const int gk = (k_loc < rem_k) ? l_rt[k0 + k_loc].y : 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int rm = r * 4 + r_base;
                Ds[rm][k_loc] = (rm < rem_m && k_loc < rem_k) ? dm[l_rt[m0 + rm].y * norb_total + gk] : 0.0f;
                Ps[rm][k_loc] = (rm < rem_k) ? phi_t[l_rt[k0 + rm].x * 512 + v0 + k_loc] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                float d0=Ds[r0+0][k], d1=Ds[r0+1][k], d2=Ds[r0+2][k], d3=Ds[r0+3][k];
                float p0=Ps[k][c0], p1=Ps[k][c0+1];
                tt00=fma(d0,p0,tt00); tt01=fma(d0,p1,tt01);
                tt10=fma(d1,p0,tt10); tt11=fma(d1,p1,tt11);
                tt20=fma(d2,p0,tt20); tt21=fma(d2,p1,tt21);
                tt30=fma(d3,p0,tt30); tt31=fma(d3,p1,tt31);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // 2. X_ts = D_ts @ Phi_s (pruned Ms_act!)
        for (int k0 = 0; k0 < Ms; k0 += 32) {
            const int rem_k = min(32, Ms - k0);
            const int gk = (k_loc < rem_k) ? l_rs[k0 + k_loc].y : 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int rm = r * 4 + r_base;
                Ds[rm][k_loc] = (rm < rem_m && k_loc < rem_k) ? dm[l_rt[m0 + rm].y * norb_total + gk] : 0.0f;
                Ps[rm][k_loc] = (rm < rem_k) ? phi_s[l_rs[k0 + rm].x * 512 + v0 + k_loc] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                float d0=Ds[r0+0][k], d1=Ds[r0+1][k], d2=Ds[r0+2][k], d3=Ds[r0+3][k];
                float p0=Ps[k][c0], p1=Ps[k][c0+1];
                ts00=fma(d0,p0,ts00); ts01=fma(d0,p1,ts01);
                ts10=fma(d1,p0,ts10); ts11=fma(d1,p1,ts11);
                ts20=fma(d2,p0,ts20); ts21=fma(d2,p1,ts21);
                ts30=fma(d3,p0,ts30); ts31=fma(d3,p1,ts31);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int rm = r * 4 + r_base;
            Ps[rm][k_loc] = (rm < rem_m) ? phi_t[l_rt[m0 + rm].x * 512 + v0 + k_loc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (r0+0 < rem_m) {
            rp0=fma(Ps[r0+0][c0],fma(2.0f,ts00,tt00),rp0); rp1=fma(Ps[r0+0][c0+1],fma(2.0f,ts01,tt01),rp1);
            if (write_X) { int b=l_rt[m0+r0+0].x*512+v0+c0; X_t_buf[b]=tt00+ts00; X_t_buf[b+1]=tt01+ts01; }
        }
        if (r0+1 < rem_m) {
            rp0=fma(Ps[r0+1][c0],fma(2.0f,ts10,tt10),rp0); rp1=fma(Ps[r0+1][c0+1],fma(2.0f,ts11,tt11),rp1);
            if (write_X) { int b=l_rt[m0+r0+1].x*512+v0+c0; X_t_buf[b]=tt10+ts10; X_t_buf[b+1]=tt11+ts11; }
        }
        if (r0+2 < rem_m) {
            rp0=fma(Ps[r0+2][c0],fma(2.0f,ts20,tt20),rp0); rp1=fma(Ps[r0+2][c0+1],fma(2.0f,ts21,tt21),rp1);
            if (write_X) { int b=l_rt[m0+r0+2].x*512+v0+c0; X_t_buf[b]=tt20+ts20; X_t_buf[b+1]=tt21+ts21; }
        }
        if (r0+3 < rem_m) {
            rp0=fma(Ps[r0+3][c0],fma(2.0f,ts30,tt30),rp0); rp1=fma(Ps[r0+3][c0+1],fma(2.0f,ts31,tt31),rp1);
            if (write_X) { int b=l_rt[m0+r0+3].x*512+v0+c0; X_t_buf[b]=tt30+ts30; X_t_buf[b+1]=tt31+ts31; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 3. If write_X (forces only): X_st = D_st @ Phi_t (pruned Ms_act x Mt_act!)
    if (write_X) {
        for (int m0 = 0; m0 < Ms; m0 += 32) {
            const int rem_m = min(32, Ms - m0);
            float x00=0, x01=0, x10=0, x11=0, x20=0, x21=0, x30=0, x31=0;
            for (int k0 = 0; k0 < Mt; k0 += 32) {
                const int rem_k = min(32, Mt - k0);
                const int gk = (k_loc < rem_k) ? l_rt[k0 + k_loc].y : 0;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int rm = r * 4 + r_base;
                    Ds[rm][k_loc] = (rm < rem_m && k_loc < rem_k) ? dm[l_rs[m0 + rm].y * norb_total + gk] : 0.0f;
                    Ps[rm][k_loc] = (rm < rem_k) ? phi_t[l_rt[k0 + rm].x * 512 + v0 + k_loc] : 0.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    float d0=Ds[r0+0][k], d1=Ds[r0+1][k], d2=Ds[r0+2][k], d3=Ds[r0+3][k];
                    float p0=Ps[k][c0], p1=Ps[k][c0+1];
                    x00=fma(d0,p0,x00); x01=fma(d0,p1,x01);
                    x10=fma(d1,p0,x10); x11=fma(d1,p1,x11);
                    x20=fma(d2,p0,x20); x21=fma(d2,p1,x21);
                    x30=fma(d3,p0,x30); x31=fma(d3,p1,x31);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (r0+0 < rem_m) { int b=l_rs[m0+r0+0].x*512+v0+c0; X_st_buf[b]=x00; X_st_buf[b+1]=x01; }
            if (r0+1 < rem_m) { int b=l_rs[m0+r0+1].x*512+v0+c0; X_st_buf[b]=x10; X_st_buf[b+1]=x11; }
            if (r0+2 < rem_m) { int b=l_rs[m0+r0+2].x*512+v0+c0; X_st_buf[b]=x20; X_st_buf[b+1]=x21; }
            if (r0+3 < rem_m) { int b=l_rs[m0+r0+3].x*512+v0+c0; X_st_buf[b]=x30; X_st_buf[b+1]=x31; }
        }
    }

    l_rho[ty][c0]=rp0; l_rho[ty][c0+1]=rp1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 32) {
        float sum = l_rho[0][lid]+l_rho[1][lid]+l_rho[2][lid]+l_rho[3][lid]+l_rho[4][lid]+l_rho[5][lid]+l_rho[6][lid]+l_rho[7][lid];
        int v = v0 + lid;
        int gx = tt.x * 8 + ((v >> 6) & 7), gy = tt.y * 8 + ((v >> 3) & 7), gz = tt.z * 8 + (v & 7);
        int3 ng = grid->ngrid.xyz;
        if (gx < ng.x && gy < ng.y && gz < ng.z && sum != 0.0f) rho_f[(gx * ng.y + gy) * ng.z + gz] += (double)sum;
    }
}

// Coalesced SMEM-tiled 32x32 Vmat GEMM for tight blocks with chunk-mask skipping (WGS=64, 4x4 reg tile)
__kernel void gpw_tight_vmat_tiled(
    __global const GridSpec* grid,
    __global const BlockTask* tasks_t,
    __global const int2* rows_t,
    __global const int* n_rows_t,
    __global const int* chunk_mask_t,
    __global const BlockTask* tasks_s,
    __global const int2* rows_s,
    __global const int* n_rows_s,
    __global const int* chunk_mask_s,
    __global const GemmTile* tiles,
    const int n_tiles,
    __global const float* wv_f,
    __global const float* phi_t,
    __global const float* phi_s,
    __global long* vmat,
    const int norb_total
) {
    const int itile = get_group_id(0);
    if (itile >= n_tiles) return;
    const int lid = get_local_id(0), tx = lid & 7, ty = lid >> 3;
    const int k_loc = lid & 31, r_base = lid >> 5, r0 = ty * 4, n0 = tx * 4;
    const GemmTile gt = tiles[itile];
    const int ib = gt.block_idx, is_cross = gt.pad;
    const int Mt = n_rows_t[ib * NLIST + 16];
    const int Nn = is_cross ? n_rows_s[ib * NLIST + 16] : Mt;
    if (gt.m0 >= Mt || gt.n0 >= Nn) return;
    const int mask = chunk_mask_t[ib * 16 + gt.m0 / 32] & (is_cross ? chunk_mask_s[ib * 16 + gt.n0 / 32] : chunk_mask_t[ib * 16 + gt.n0 / 32]);
    if (!mask) return;

    const BlockTask tt = tasks_t[ib], ts = tasks_s[ib];
    __global const int2* list_m = rows_t + tt.orb_offset * NLIST + 16 * tt.n_orbs;
    __global const int2* list_n = is_cross ? (rows_s + ts.orb_offset * NLIST + 16 * ts.n_orbs) : list_m;
    const int rem_m = min(32, Mt - gt.m0), rem_n = min(32, Nn - gt.n0);
    const int same_tile = (!is_cross && gt.m0 == gt.n0);
    __local int2 l_m[32], l_n[32];
    if (lid < rem_m) l_m[lid] = list_m[gt.m0 + lid];
    if (lid < rem_n) l_n[lid] = list_n[gt.n0 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int3 ng = grid->ngrid.xyz;
    const int bx8 = tt.x * 8, by8 = tt.y * 8, bz8 = tt.z * 8;
    __local float As[32][33], Bs[32][33], wv_s[32];
    float s[16] = {0.0f};
    __global const float* phi_b = is_cross ? phi_s : phi_t;

    for (int k0 = 0; k0 < 512; k0 += 32) {
        if (!((mask >> (k0 / 32)) & 1)) continue;
        if (lid < 32) {
            int v = k0 + lid;
            int gx = bx8 + ((v >> 6) & 7), gy = by8 + ((v >> 3) & 7), gz = bz8 + (v & 7);
            wv_s[lid] = (gx < ng.x && gy < ng.y && gz < ng.z) ? wv_f[(gx * ng.y + gy) * ng.z + gz] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float w = wv_s[k_loc];
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            int rm = r * 2 + r_base;
            float p_m = (rm < rem_m) ? phi_t[l_m[rm].x * 512 + k0 + k_loc] : 0.0f;
            As[rm][k_loc] = w * p_m;
            Bs[rm][k_loc] = same_tile ? p_m : ((rm < rem_n) ? phi_b[l_n[rm].x * 512 + k0 + k_loc] : 0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float c00=0,c01=0,c02=0,c03=0, c10=0,c11=0,c12=0,c13=0, c20=0,c21=0,c22=0,c23=0, c30=0,c31=0,c32=0,c33=0;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0=As[r0+0][k], a1=As[r0+1][k], a2=As[r0+2][k], a3=As[r0+3][k];
            float b0=Bs[n0+0][k], b1=Bs[n0+1][k], b2=Bs[n0+2][k], b3=Bs[n0+3][k];
            c00=fma(a0,b0,c00); c01=fma(a0,b1,c01); c02=fma(a0,b2,c02); c03=fma(a0,b3,c03);
            c10=fma(a1,b0,c10); c11=fma(a1,b1,c11); c12=fma(a1,b2,c12); c13=fma(a1,b3,c13);
            c20=fma(a2,b0,c20); c21=fma(a2,b1,c21); c22=fma(a2,b2,c22); c23=fma(a2,b3,c23);
            c30=fma(a3,b0,c30); c31=fma(a3,b1,c31); c32=fma(a3,b2,c32); c33=fma(a3,b3,c33);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        s[0]+=c00; s[1]+=c01; s[2]+=c02; s[3]+=c03; s[4]+=c10; s[5]+=c11; s[6]+=c12; s[7]+=c13;
        s[8]+=c20; s[9]+=c21; s[10]+=c22; s[11]+=c23; s[12]+=c30; s[13]+=c31; s[14]+=c32; s[15]+=c33;
    }
    for (int i = 0; i < 16; ++i) {
        const int rm = r0 + (i >> 2), rn = n0 + (i & 3);
        if (rm >= rem_m || rn >= rem_n || (same_tile && rm > rn) || s[i] == 0.0f) continue;
        const int gm = l_m[rm].y, gn = l_n[rn].y;
        const float fac = (is_cross && gm == gn) ? 2.0f : 1.0f;
        atom_add(&vmat[min(gm, gn) * norb_total + max(gm, gn)], convert_long(fac * s[i] * VMAT_SCALE));
    }
}

// ---------------------------------------------------------------------------
// 6. 1st-Derivative Grid Potential Force: F_a = -2 * sum_{mu in a} int wv * dPhi_mu * X_mu
//    (Reused identically for coarse smooth, fine tight, and fine smooth-cross!)
//    WGS = 128; writes per-(block, atom) force to out_F for FP64 host sum.
// ---------------------------------------------------------------------------
__kernel void gpw_pot_force(
    __global const GridSpec* grid,
    __global const AtomData* atoms,
    __global const ShellData* shells,
    __global const float4* sp_prim,
    __global const BlockTask* tasks,
    __global const int* task_atoms,
    const int nMaxAtom,
    __global const float* wv,
    const int batch_start,
    const int n_batch,
    __global const float* X_buf,
    __global float* out_F,
    const int nF
) {
    const int ib = get_group_id(0), lid = get_local_id(0);
    if (ib >= n_batch) return;
    const int it = batch_start + ib;
    const BlockTask task = tasks[it];
    const int na = min(task.na, MAX_TASK_ATOMS);
    __local AtomData l_atoms[MAX_TASK_ATOMS];
    __local float l_wv[512];
    __local float l_red[3][128];

    for (int i = lid; i < na; i += 128) l_atoms[i] = atoms[task_atoms[it * nMaxAtom + i]];
    const int3 ng = grid->ngrid.xyz;
    const float h = grid->origin.w;
    const int bx8 = task.x * 8, by8 = task.y * 8, bz8 = task.z * 8;
    for (int v = lid; v < 512; v += 128) {
        int gx = bx8 + ((v >> 6) & 7), gy = by8 + ((v >> 3) & 7), gz = bz8 + (v & 7);
        l_wv[v] = (gx < ng.x && gy < ng.y && gz < ng.z) ? wv[(gx * ng.y + gy) * ng.z + gz] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int m_cur = task.orb_offset;
    for (int ia_loc = 0; ia_loc < na; ++ia_loc) {
        const AtomData ad = l_atoms[ia_loc];
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        for (int v = lid; v < 512; v += 128) {
            const float w = l_wv[v];
            if (w == 0.0f) continue;
            const int gx = bx8 + ((v >> 6) & 7), gy = by8 + ((v >> 3) & 7), gz = bz8 + (v & 7);
            const float3 d = ATOM_TO_POINT(gx, gy, gz, ad, h);
            const float r2 = dot(d, d);
            if (r2 > ad.pos_rcut.w * ad.pos_rcut.w) continue;
            const float x = d.x, y = d.y, z = d.z;
            float gx_v = 0.0f, gy_v = 0.0f, gz_v = 0.0f;
            int sh_off = 0;
            for (int is = 0; is < ad.nsh; ++is) {
                const ShellData sh = shells[ad.sh0 + is];
                const int l = sh.l;
                const int nc = (l + 1) * (l + 2) / 2;
                if (r2 > sh.rcut2) { sh_off += nc; continue; }
                float R, G;
                eval_gto_rad_deriv(r2, sh.p0, sh.p1, sp_prim, &R, &G);
                const int idx0 = (m_cur + sh_off) * 512 + v;
                if (l == 0) {
                    const float c = X_buf[idx0] * G;
                    gx_v = fma(c, x, gx_v); gy_v = fma(c, y, gy_v); gz_v = fma(c, z, gz_v);
                } else if (l == 1) {
                    const float x0 = X_buf[idx0], x1 = X_buf[idx0+512], x2 = X_buf[idx0+1024];
                    const float gd = G * (x0 * x + x1 * y + x2 * z);
                    gx_v = fma(gd, x, fma(R, x0, gx_v));
                    gy_v = fma(gd, y, fma(R, x1, gy_v));
                    gz_v = fma(gd, z, fma(R, x2, gz_v));
                } else if (l == 2) {
                    const float c0=X_buf[idx0], c1=X_buf[idx0+512], c2=X_buf[idx0+1024], c3=X_buf[idx0+1536], c4=X_buf[idx0+2048], c5=X_buf[idx0+2560];
                    const float gval = G * (c0*x*x + c1*x*y + c2*x*z + c3*y*y + c4*y*z + c5*z*z);
                    gx_v = fma(gval, x, fma(R, 2.0f*c0*x + c1*y + c2*z, gx_v));
                    gy_v = fma(gval, y, fma(R, c1*x + 2.0f*c3*y + c4*z, gy_v));
                    gz_v = fma(gval, z, fma(R, c2*x + c4*y + 2.0f*c5*z, gz_v));
                } else {
                    const float xx=x*x, yy=y*y, zz=z*z;
                    const float c0=X_buf[idx0], c1=X_buf[idx0+512], c2=X_buf[idx0+1024], c3=X_buf[idx0+1536], c4=X_buf[idx0+2048],
                                c5=X_buf[idx0+2560], c6=X_buf[idx0+3072], c7=X_buf[idx0+3584], c8=X_buf[idx0+4096], c9=X_buf[idx0+4608];
                    const float gval = G * (c0*xx*x + c1*xx*y + c2*xx*z + c3*x*yy + c4*x*y*z + c5*x*zz + c6*yy*y + c7*yy*z + c8*y*zz + c9*zz*z);
                    gx_v = fma(gval, x, fma(R, 3.0f*c0*xx + 2.0f*c1*x*y + 2.0f*c2*x*z + c3*yy + c4*y*z + c5*zz, gx_v));
                    gy_v = fma(gval, y, fma(R, c1*xx + 2.0f*c3*x*y + c4*x*z + 3.0f*c6*yy + 2.0f*c7*y*z + c8*zz, gy_v));
                    gz_v = fma(gval, z, fma(R, c2*xx + c4*x*y + 2.0f*c5*x*z + c7*yy + 2.0f*c8*y*z + 3.0f*c9*zz, gz_v));
                }
                sh_off += nc;
            }
            fx = fma(w, gx_v, fx); fy = fma(w, gy_v, fy); fz = fma(w, gz_v, fz);
        }
        l_red[0][lid] = fx; l_red[1][lid] = fy; l_red[2][lid] = fz;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 64; s > 0; s >>= 1) {
            if (lid < s) { l_red[0][lid] += l_red[0][lid+s]; l_red[1][lid] += l_red[1][lid+s]; l_red[2][lid] += l_red[2][lid+s]; }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        // PySCF gradient convention: dE/dR_a = -2 * sum int wv * (nabla_r Phi) * X
        if (lid < 3) out_F[(it * nF + ia_loc) * 3 + lid] = -2.0f * l_red[lid][0];
        barrier(CLK_LOCAL_MEM_FENCE);
        m_cur += ad.norb;
    }
}
