// gto_grid.cl — tiled GTO ρ on FDBM Cartesian lattices (not XC Becke grids).
//
// Hermite contracted radial + Cartesian angular; host supplies dm_cart.
// Multi-ζ: shell list per atom (l, ir, iorb) — not DFTB ish=l.
// Task build: count_atoms_per_block → fill_task_atoms → compact_tasks (GPU).
// project_density_gto_cross: ρ_cross = 2 Σ_{μ∈Ar,ν∈As} D_μν φ_μ φ_ν for split-ζ.
//
// Caveat: MAX_AO_ATOM / MAX_AO_SPLIT are compile-time φ buffer sizes (32 / 16).

#ifndef MAX_AO_ATOM
#define MAX_AO_ATOM 32
#endif
#ifndef MAX_AO_SPLIT
#define MAX_AO_SPLIT 16
#endif
#ifndef BLOCK
#define BLOCK 8
#endif

typedef struct {
    float4 origin;
    float4 dA;
    float4 dB;
    float4 dC;
    int4   ngrid;
} GridSpec;

typedef struct {
    float4 pos_rcut;
    int i0orb;
    int norb;
    int i0sh;
    int nsh;
} AtomData;

typedef struct {
    int x, y, z, w;
    int na, nj, pad1, pad2;
} TaskData;

typedef struct {
    int l;
    int ir;
    int iorb;
    int pad;
} ShellData;

typedef struct {
    float4 pos_rcut;
    int i0orb_r, norb_r, i0sh_r, nsh_r;
    int i0orb_s, norb_s, i0sh_s, nsh_s;
} AtomData2;

inline float hermite_eval_node(float t, float t1m, float h, float4 n0, float4 n1)
{
    float t2 = t * t, t3 = t2 * t;
    float h00 = 2.f * t3 - 3.f * t2 + 1.f;
    float h10 = t3 - 2.f * t2 + t;
    float h01 = -2.f * t3 + 3.f * t2;
    float h11 = t3 - t2;
    (void)t1m;
    return h00 * n0.x + h10 * h * n0.y + h01 * n1.x + h11 * h * n1.y;
}

inline float hermite_eval_ir(float t, float t1m, float h, int ik, int ir, int nrad,
                            __global const float4 *rad_node)
{
    float4 n0 = rad_node[ir * nrad + ik];
    float4 n1 = rad_node[ir * nrad + ik + 1];
    return hermite_eval_node(t, t1m, h, n0, n1);
}

inline void eval_radial_cart_local(float x, float y, float z, int l, int out, float R, float *ao)
{
    if (l == 0) {
        ao[out] = R;
    } else if (l == 1) {
        ao[out    ] = R * x;
        ao[out + 1] = R * y;
        ao[out + 2] = R * z;
    } else if (l == 2) {
        ao[out    ] = R * x * x;
        ao[out + 1] = R * x * y;
        ao[out + 2] = R * x * z;
        ao[out + 3] = R * y * y;
        ao[out + 4] = R * y * z;
        ao[out + 5] = R * z * z;
    }
}

inline int eval_atom_aos(
    float3 r_vox, AtomData ad,
    __global const ShellData *shells,
    __global const float4 *rad_node,
    int nrad, float r0, float du, float *phi)
{
    float3 d = r_vox - ad.pos_rcut.xyz;
    float r2 = dot(d, d);
    if (r2 > ad.pos_rcut.w * ad.pos_rcut.w) return 0;
    float r = sqrt(r2);
    float u = log1p(r / r0);
    float uf = u / du;
    int ik = (int)floor(uf);
    if (ik < 0) ik = 0;
    if (ik > nrad - 2) ik = nrad - 2;
    float t = uf - (float)ik;
    float t1m = t - 1.f;
    int norb = ad.norb;
    for (int k = 0; k < norb; ++k) phi[k] = 0.f;
    for (int s = 0; s < ad.nsh; ++s) {
        ShellData sh = shells[ad.i0sh + s];
        float R = hermite_eval_ir(t, t1m, du, ik, sh.ir, nrad, rad_node);
        eval_radial_cart_local(d.x, d.y, d.z, sh.l, sh.iorb, R, phi);
    }
    return norb;
}

inline int eval_atom_aos_sh(
    float3 r_vox, float4 pos_rcut,
    int i0sh, int nsh, int norb,
    __global const ShellData *shells,
    __global const float4 *rad_node,
    int nrad, float r0, float du, float *phi)
{
    float3 d = r_vox - pos_rcut.xyz;
    float r2 = dot(d, d);
    if (r2 > pos_rcut.w * pos_rcut.w) return 0;
    if (nsh <= 0 || norb <= 0) return 0;
    float r = sqrt(r2);
    float u = log1p(r / r0);
    float uf = u / du;
    int ik = (int)floor(uf);
    if (ik < 0) ik = 0;
    if (ik > nrad - 2) ik = nrad - 2;
    float t = uf - (float)ik;
    float t1m = t - 1.f;
    for (int k = 0; k < norb; ++k) phi[k] = 0.f;
    for (int s = 0; s < nsh; ++s) {
        ShellData sh = shells[i0sh + s];
        float R = hermite_eval_ir(t, t1m, du, ik, sh.ir, nrad, rad_node);
        eval_radial_cart_local(d.x, d.y, d.z, sh.l, sh.iorb, R, phi);
    }
    return norb;
}

__kernel void project_density_gto(
    __global const GridSpec *grid,
    const int n_tasks,
    __global const TaskData *tasks,
    __global const AtomData *atoms,
    __global const int *task_atoms,
    __global const ShellData *shells,
    __global const float *dm,
    const int norb_total,
    __global const float4 *rad_node,
    const int nrad,
    const float r0,
    const float du,
    const int nMaxAtom,
    __global float *out_grid,
    const int accumulate)
{
    const int i_task = get_group_id(0);
    const int t_idx = get_local_id(0);
    const int ls = get_local_size(0);
    if (i_task >= n_tasks) return;

    TaskData task = tasks[i_task];
    int na = task.na;
    int3 nd = grid->ngrid.xyz;

    for (int v = t_idx; v < BLOCK * BLOCK * BLOCK; v += ls) {
        int lx = v & 7;
        int ly = (v >> 3) & 7;
        int lz = (v >> 6) & 7;
        int gx = task.x * BLOCK + lx;
        int gy = task.y * BLOCK + ly;
        int gz = task.z * BLOCK + lz;
        if (gx >= nd.x || gy >= nd.y || gz >= nd.z) continue;
        int g_idx = (gx * nd.y + gy) * nd.z + gz;
        float3 r_vox = grid->origin.xyz
            + (float)gx * grid->dA.xyz
            + (float)gy * grid->dB.xyz
            + (float)gz * grid->dC.xyz;

        float phi_i[MAX_AO_ATOM];
        float phi_j[MAX_AO_ATOM];
        float density = 0.f;

        for (int i = 0; i < na; ++i) {
            int i_atom = task_atoms[i_task * nMaxAtom + i];
            AtomData ad_i = atoms[i_atom];
            int norb_i = eval_atom_aos(r_vox, ad_i, shells, rad_node, nrad, r0, du, phi_i);
            if (norb_i == 0) continue;
            int i0_i = ad_i.i0orb;

            for (int j = i; j < na; ++j) {
                int j_atom = task_atoms[i_task * nMaxAtom + j];
                AtomData ad_j = atoms[j_atom];
                int norb_j = eval_atom_aos(r_vox, ad_j, shells, rad_node, nrad, r0, du, phi_j);
                if (norb_j == 0) continue;
                int i0_j = ad_j.i0orb;
                float pairsym = (i_atom == j_atom) ? 1.f : 2.f;
                for (int mu = 0; mu < norb_i; ++mu)
                    for (int nu = 0; nu < norb_j; ++nu)
                        density += pairsym * dm[(i0_i + mu) * norb_total + (i0_j + nu)]
                                   * phi_i[mu] * phi_j[nu];
            }
        }
        if (accumulate)
            out_grid[g_idx] += density;
        else
            out_grid[g_idx] = density;
    }
}

// ρ_cross = 2 Σ_{μ∈Ar,ν∈As} D_μν φ_μ φ_ν
__kernel void project_density_gto_cross(
    __global const GridSpec *grid,
    const int n_tasks,
    __global const TaskData *tasks,
    __global const AtomData2 *atoms,
    __global const int *task_atoms,
    __global const ShellData *shells,
    __global const float *dm_rs,
    const int norb_r_tot,
    const int norb_s_tot,
    __global const float4 *rad_node,
    const int nrad,
    const float r0,
    const float du,
    const int nMaxAtom,
    __global float *out_grid)
{
    const int i_task = get_group_id(0);
    const int t_idx = get_local_id(0);
    const int ls = get_local_size(0);
    if (i_task >= n_tasks) return;

    TaskData task = tasks[i_task];
    int na = task.na;
    int3 nd = grid->ngrid.xyz;

    for (int v = t_idx; v < BLOCK * BLOCK * BLOCK; v += ls) {
        int lx = v & 7;
        int ly = (v >> 3) & 7;
        int lz = (v >> 6) & 7;
        int gx = task.x * BLOCK + lx;
        int gy = task.y * BLOCK + ly;
        int gz = task.z * BLOCK + lz;
        if (gx >= nd.x || gy >= nd.y || gz >= nd.z) continue;
        int g_idx = (gx * nd.y + gy) * nd.z + gz;
        float3 r_vox = grid->origin.xyz
            + (float)gx * grid->dA.xyz
            + (float)gy * grid->dB.xyz
            + (float)gz * grid->dC.xyz;

        float phi_ir[MAX_AO_SPLIT], phi_js[MAX_AO_SPLIT];
        float density = 0.f;

        for (int i = 0; i < na; ++i) {
            int i_atom = task_atoms[i_task * nMaxAtom + i];
            AtomData2 adi = atoms[i_atom];
            int nir = eval_atom_aos_sh(r_vox, adi.pos_rcut, adi.i0sh_r, adi.nsh_r, adi.norb_r,
                                      shells, rad_node, nrad, r0, du, phi_ir);
            if (nir == 0) continue;
            for (int j = 0; j < na; ++j) {
                int j_atom = task_atoms[i_task * nMaxAtom + j];
                AtomData2 adj = atoms[j_atom];
                int njs = eval_atom_aos_sh(r_vox, adj.pos_rcut, adj.i0sh_s, adj.nsh_s, adj.norb_s,
                                          shells, rad_node, nrad, r0, du, phi_js);
                if (njs == 0) continue;
                for (int mu = 0; mu < nir; ++mu)
                    for (int nu = 0; nu < njs; ++nu)
                        density += dm_rs[(adi.i0orb_r + mu) * norb_s_tot + (adj.i0orb_s + nu)]
                                   * phi_ir[mu] * phi_js[nu];
            }
        }
        out_grid[g_idx] += 2.f * density;
    }
}

// ----- GPU task build (same algorithm as LCAO_grid.cl) -----

__kernel void count_atoms_per_block(
    __global const GridSpec* grid,
    const int natoms,
    __global const AtomData* atoms,
    const int block_res,
    const int n_blocks_x,
    const int n_blocks_y,
    const int n_blocks_z,
    __global int* block_counts)
{
    const int ia = get_global_id(0);
    if (ia >= natoms) return;
    AtomData ad = atoms[ia];
    float3 pos = ad.pos_rcut.xyz;
    float rcut = ad.pos_rcut.w;
    float3 r_min = (pos - rcut - grid->origin.xyz);
    float3 r_max = (pos + rcut - grid->origin.xyz);
    float3 block_size = (float)block_res * (float3)(grid->dA.x, grid->dB.y, grid->dC.z);
    int3 b0 = convert_int3(floor(r_min / block_size));
    int3 b1 = convert_int3(floor(r_max / block_size));
    b0 = clamp(b0, (int3)0, (int3)(n_blocks_x-1, n_blocks_y-1, n_blocks_z-1));
    b1 = clamp(b1, (int3)0, (int3)(n_blocks_x-1, n_blocks_y-1, n_blocks_z-1));
    for (int ix = b0.x; ix <= b1.x; ix++)
    for (int iy = b0.y; iy <= b1.y; iy++)
    for (int iz = b0.z; iz <= b1.z; iz++) {
        float3 b_min = grid->origin.xyz
            + (float)ix * block_res * grid->dA.xyz
            + (float)iy * block_res * grid->dB.xyz
            + (float)iz * block_res * grid->dC.xyz;
        float3 b_max = b_min + (float)block_res * (grid->dA.xyz + grid->dB.xyz + grid->dC.xyz);
        float3 closest_p = clamp(pos, b_min, b_max);
        float3 diff = pos - closest_p;
        if (dot(diff, diff) < rcut * rcut) {
            int b_idx = (ix * n_blocks_y + iy) * n_blocks_z + iz;
            atomic_inc(&block_counts[b_idx]);
        }
    }
}

__kernel void fill_task_atoms(
    __global const GridSpec* grid,
    const int natoms,
    __global const AtomData* atoms,
    const int block_res,
    const int n_blocks_x,
    const int n_blocks_y,
    const int n_blocks_z,
    __global int* block_offsets,
    __global int* task_atoms,
    const int nMaxAtom)
{
    const int ia = get_global_id(0);
    if (ia >= natoms) return;
    AtomData ad = atoms[ia];
    float3 pos = ad.pos_rcut.xyz;
    float rcut = ad.pos_rcut.w;
    float3 r_min = (pos - rcut - grid->origin.xyz);
    float3 r_max = (pos + rcut - grid->origin.xyz);
    float3 block_size = (float)block_res * (float3)(grid->dA.x, grid->dB.y, grid->dC.z);
    int3 b0 = convert_int3(floor(r_min / block_size));
    int3 b1 = convert_int3(floor(r_max / block_size));
    b0 = clamp(b0, (int3)0, (int3)(n_blocks_x-1, n_blocks_y-1, n_blocks_z-1));
    b1 = clamp(b1, (int3)0, (int3)(n_blocks_x-1, n_blocks_y-1, n_blocks_z-1));
    for (int ix = b0.x; ix <= b1.x; ix++)
    for (int iy = b0.y; iy <= b1.y; iy++)
    for (int iz = b0.z; iz <= b1.z; iz++) {
        float3 b_min = grid->origin.xyz
            + (float)ix * block_res * grid->dA.xyz
            + (float)iy * block_res * grid->dB.xyz
            + (float)iz * block_res * grid->dC.xyz;
        float3 b_max = b_min + (float)block_res * (grid->dA.xyz + grid->dB.xyz + grid->dC.xyz);
        float3 closest_p = clamp(pos, b_min, b_max);
        float3 diff = pos - closest_p;
        if (dot(diff, diff) < rcut * rcut) {
            int b_idx = (ix * n_blocks_y + iy) * n_blocks_z + iz;
            int slot = atomic_inc(&block_offsets[b_idx]);
            if (slot < nMaxAtom)
                task_atoms[b_idx * nMaxAtom + slot] = ia;
        }
    }
}

__kernel void compact_tasks(
    const int n_blocks_x,
    const int n_blocks_y,
    const int n_blocks_z,
    __global const int* block_counts,
    __global const int* task_offsets,
    __global const int* task_atoms_raw,
    __global TaskData* tasks_out,
    __global int* task_atoms_out,
    const int nMaxAtom)
{
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    const int iz = get_global_id(2);
    if (ix >= n_blocks_x || iy >= n_blocks_y || iz >= n_blocks_z) return;
    int b_idx = (ix * n_blocks_y + iy) * n_blocks_z + iz;
    int na = block_counts[b_idx];
    if (na > 0) {
        int t_idx = task_offsets[b_idx];
        TaskData task;
        task.x = ix; task.y = iy; task.z = iz; task.w = 0;
        task.na = na; task.nj = -1; task.pad1 = 0; task.pad2 = 0;
        tasks_out[t_idx] = task;
        for (int k = 0; k < nMaxAtom; k++)
            task_atoms_out[t_idx * nMaxAtom + k] = task_atoms_raw[b_idx * nMaxAtom + k];
    }
}
