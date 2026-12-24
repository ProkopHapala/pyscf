"""Spatial-Box Compact-AO GEMM XC path (Species-Hermite OTF + Direct GTO OTF)
and Sparse Block-Diagonal c2s transforms.

Additive high-throughput GPU XC path:
- Species-deduplicated cubic Hermite float2(y, du*dy_du) (~22-45 KB, L1 resident)
  OR direct contracted GTO evaluation via native_exp2 / exp2 (~0.5 KB, zero sqrt/log1p/1/r)
- Per-shell spatial box screening -> compact active Cartesian AO lists (zero MAX_AO_ATOM padding)
- Activity-sorted super-boxes + 64-pt micro-tile uint32 bitmask skip inside vmat_gga_box_gemm*
- 64x64x16 4x4 register-tiled GEMM for both rho and vmat (zero atomics, zero 500MB radial buffers)
- Sparse CSR c2s transform (1-3 nnz/row for l<=3) replacing 4 dense O(N^3) GEMMs
"""
import os
import numpy as np

from .grid_screen import shell_rcut_bohr

_BOX_GEMM_CL = os.path.join(os.path.dirname(__file__), 'box_gemm.cl')
_box_prg_cache = {}
_box_krn_cache = {}

ANG_OFFSETS = (0, 1, 4, 10, 20)
SP_CART_FACTOR = {0: 0.282094791773878143, 1: 0.488602511902919921}
LOG2E = 1.0 / np.log(2.0)


def get_box_gemm_prg(ctx=None, gto_fast_exp=True, phi_cache=False, mgga=False):
    import pyopencl as cl
    from . import get_ctx
    if ctx is None:
        ctx = get_ctx()
    key = (id(ctx), bool(gto_fast_exp), bool(phi_cache), bool(mgga))
    prg = _box_prg_cache.get(key)
    if prg is not None:
        return prg
    with open(_BOX_GEMM_CL, 'r') as f:
        src = f.read()
    opts = '-DGTO_FAST_EXP=1' if gto_fast_exp else ''
    if phi_cache:
        opts += ' -DPHI_CACHE=1'
    if mgga:
        opts += ' -DMGGA=1'
    if 'NVIDIA' in ctx.devices[0].vendor.upper():
        opts = (opts + ' -cl-nv-maxrregcount=64').strip()
    prg = cl.Program(ctx, src).build(options=opts)
    _box_prg_cache[key] = prg
    return prg


def clear_box_gemm_cache():
    _box_prg_cache.clear()
    _box_krn_cache.clear()


def build_species_hermite(plan):
    """Deduplicate Hermite radial channels by exact (y, dy_du) profile.

    Returns:
      sp_rad_node:   (n_sp, nrad, 2) float32 = (y, du * dy_du)
      cart_meta:     (ncart, 4) int32 = (atom_id, sp_rad_id, ang_code, 0)
      sh_pos:        (nradial, 3) float64
      sh_cart_owner: (ncart,) int32
    """
    nradial = plan.nradial
    nrad = plan.nrad
    du = np.float32(plan.du)

    uniq = {}
    sp_nodes = []
    ir_to_sp = np.empty(nradial, dtype=np.int32)
    for ir in range(nradial):
        y = plan.radial_values[ir]
        dy = plan.radial_du_values[ir]
        key = (y.tobytes(), dy.tobytes())
        sp = uniq.get(key)
        if sp is None:
            sp = len(sp_nodes)
            uniq[key] = sp
            node = np.empty((nrad, 2), dtype=np.float32)
            node[:, 0] = y
            node[:, 1] = dy * du
            sp_nodes.append(node)
        ir_to_sp[ir] = sp

    sp_rad_node = np.ascontiguousarray(np.stack(sp_nodes, axis=0), dtype=np.float32)
    cart_meta = np.empty((plan.ncart, 4), dtype=np.int32)
    sh_cart_owner = np.empty(plan.ncart, dtype=np.int32)
    for ir in range(nradial):
        ia = int(plan.radial_atom[ir])
        sp = int(ir_to_sp[ir])
        l = int(plan.radial_l[ir])
        if l > 3:
            raise NotImplementedError(f'box_gemm supports l<=3; got l={l}')
        c0 = int(plan.radial_cart0[ir])
        nc = (l + 1) * (l + 2) // 2
        ang0 = ANG_OFFSETS[l]
        sh_cart_owner[c0:c0 + nc] = ir
        for k in range(nc):
            cart_meta[c0 + k, 0] = ia
            cart_meta[c0 + k, 1] = sp
            cart_meta[c0 + k, 2] = ang0 + k
            cart_meta[c0 + k, 3] = 0
    sh_pos = plan.atom_coords[plan.radial_atom].astype(np.float64)
    return sp_rad_node, cart_meta, sh_pos, sh_cart_owner


def compute_shell_rcut(plan, eps=1e-7, margin_bohr=0.5):
    """Per-radial-channel cutoff radius in Bohr from Hermite radial grid."""
    nradial = plan.nradial
    rcut = np.zeros(nradial, dtype=np.float64)
    r_bohr = plan.r
    for ir in range(nradial):
        l = int(plan.radial_l[ir])
        rs = shell_rcut_bohr(plan.radial_values[ir], r_bohr, eps=eps)
        rcut[ir] = rs + (margin_bohr * np.sqrt(float(l + 1)) if l > 0 else margin_bohr)
    return rcut


def build_species_gto(mol, eps=1e-7, margin_bohr=0.5):
    """Build species-deduplicated contracted GTO primitive table directly from mol.

    Zero Hermite table dependency (~1 ms setup, ~0.5 KB device buffer).
    Each primitive is packed as float4(-alpha * LOG2E, c_k, -2 * alpha * c_k, 4 * alpha^2 * c_k).

    Returns dict with:
      sp_gto_range  (n_sp, 2) int32 = (p0, p1)
      sp_gto_prim   (n_prim_tot, 4) float32
      cart_meta     (ncart, 4) int32 = (atom_id, sp_id, ang_code, 0)
      sh_rcut       (nradial,) float64
      sh_pos        (nradial, 3) float64
      sh_cart_owner (ncart,) int32
      ncart         int
    """
    atom_coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    # 1D probe grid for conservative per-shell rcut (fast, ~0.2 ms)
    r_probe = np.linspace(0.0, 25.0, 2501, dtype=np.float64)
    r2_probe = r_probe * r_probe

    uniq = {}
    sp_ranges = []
    prim_rows = []
    sp_rcut = []
    sh_rcut = []
    sh_pos = []
    cart_meta_rows = []
    sh_cart_owner_rows = []
    ir = 0
    for ib in range(mol.nbas):
        l = int(mol.bas_angular(ib))
        if l > 3:
            raise NotImplementedError(f'box_gemm_gto supports l<=3; got l={l}')
        ia = int(mol.bas_atom(ib))
        nctr = int(mol.bas_nctr(ib))
        expn = np.asarray(mol.bas_exp(ib), dtype=np.float64)
        coeff_mat = np.asarray(mol._libcint_ctr_coeff(ib), dtype=np.float64) * SP_CART_FACTOR.get(l, 1.0)
        nc = (l + 1) * (l + 2) // 2
        ang0 = ANG_OFFSETS[l]
        pos = atom_coords[ia]
        for ic in range(nctr):
            c_col = coeff_mat[:, ic]
            key = (l, expn.tobytes(), c_col.tobytes())
            sp = uniq.get(key)
            if sp is None:
                sp = len(sp_ranges)
                uniq[key] = sp
                p0 = len(prim_rows)
                for a, ck in zip(expn, c_col):
                    if ck == 0.0:
                        continue
                    prim_rows.append((
                        np.float32(-a * LOG2E),
                        np.float32(ck),
                        np.float32(-2.0 * a * ck),
                        np.float32(4.0 * a * a * ck),
                    ))
                p1 = len(prim_rows)
                sp_ranges.append((p0, p1))
                rs = shell_rcut_bohr(np.exp(-r2_probe[:, None] * expn[None, :]).dot(c_col), r_probe, eps=eps)
                sp_rcut.append(rs + (margin_bohr * np.sqrt(float(l + 1)) if l > 0 else margin_bohr))
            sh_rcut.append(sp_rcut[sp])
            sh_pos.append(pos)
            for k in range(nc):
                cart_meta_rows.append((ia, sp, ang0 + k, 0))
                sh_cart_owner_rows.append(ir)
            ir += 1

    return {
        'sp_gto_range': np.ascontiguousarray(sp_ranges, dtype=np.int32),
        'sp_gto_prim': np.ascontiguousarray(prim_rows, dtype=np.float32),
        'cart_meta': np.ascontiguousarray(cart_meta_rows, dtype=np.int32),
        'sh_rcut': np.asarray(sh_rcut, dtype=np.float64),
        'sh_pos': np.asarray(sh_pos, dtype=np.float64),
        'sh_cart_owner': np.asarray(sh_cart_owner_rows, dtype=np.int32),
        'ncart': len(cart_meta_rows),
    }


def build_box_ao_mask_64(coords, sh_pos, sh_rcut, sh_cart_owner):
    """Vectorized per-shell sphere-AABB screening for 64-pt grid boxes.

    Returns:
      ao_active_64: (n_gtile64, ncart) bool
      box_ao_off:   (n_gtile64 + 1,) int32
      box_ao_list:  (nnz,) int32
    """
    coords = np.asarray(coords, dtype=np.float64)
    ngrids = coords.shape[0]
    n_box = (ngrids + 63) // 64
    pad = n_box * 64 - ngrids
    if pad:
        coords_p = np.vstack([coords, np.repeat(coords[-1:], pad, axis=0)])
    else:
        coords_p = coords
    tiles = coords_p.reshape(n_box, 64, 3)
    bmin = tiles.min(axis=1)
    bmax = tiles.max(axis=1)

    c = sh_pos[None, :, :]
    closest = np.minimum(np.maximum(c, bmin[:, None, :]), bmax[:, None, :])
    d2 = ((c - closest) ** 2).sum(axis=-1)
    sh_active = d2 < (sh_rcut[None, :] ** 2)
    ao_active_64 = sh_active[:, sh_cart_owner]

    counts = ao_active_64.sum(axis=1).astype(np.int32)
    box_ao_off = np.zeros(n_box + 1, dtype=np.int32)
    np.cumsum(counts, out=box_ao_off[1:])
    box_ao_list = np.where(ao_active_64)[1].astype(np.int32)
    return ao_active_64, box_ao_off, box_ao_list


def build_vmat_superbox_plan(ao_active_64, ngrids, nsplit, tile_ao=64, sort_by_activity=True):
    """Build activity-sorted super-box active AO CSR, 64-pt micro-tile bitmask, and flat tasks.

    g_per_split is rounded up to a multiple of 64 so every super-box aligns cleanly with
    64-pt micro-tiles in `gtile_blk_mask`.

    Returns:
      sbox_ao_off:    (actual_nsplit + 1,) int32
      sbox_ao_list:   (nnz,) int32
      gtile_blk_mask: (n_gtile64,) uint32  (bit b set iff 64-AO block b active on micro-tile)
      tasks:          (n_tasks, 4) int32   (s, i_off, j_off, req_mask_as_int32)
      g_per_split:    int (multiple of 64)
      actual_nsplit:  int
    """
    n64 = ao_active_64.shape[0]
    nsplit = min(max(1, int(nsplit)), max(1, n64))
    gt_per_split = (n64 + nsplit - 1) // nsplit
    g_per_split = gt_per_split * 64
    actual_nsplit = (ngrids + g_per_split - 1) // g_per_split

    sbox_ao_off = np.zeros(actual_nsplit + 1, dtype=np.int32)
    sbox_lists = []
    gtile_blk_mask = np.zeros(n64, dtype=np.uint32)
    tasks = []

    for s in range(actual_nsplit):
        gt0 = s * gt_per_split
        gt1 = min(n64, gt0 + gt_per_split)
        sub = ao_active_64[gt0:gt1]
        act_aos = np.flatnonzero(sub.any(axis=0)).astype(np.int32)
        n_act = int(act_aos.size)
        if n_act == 0:
            sbox_ao_off[s + 1] = sbox_ao_off[s]
            continue
        if sort_by_activity:
            # Group high-activity valence AOs and low-activity core AOs into separate 64-AO blocks
            cnt = sub[:, act_aos].sum(axis=0)
            act_aos = act_aos[np.argsort(-cnt, kind='stable')]
        sbox_lists.append(act_aos)
        sbox_ao_off[s + 1] = sbox_ao_off[s] + n_act

        nb = (n_act + tile_ao - 1) // tile_ao
        if nb > 32:
            raise NotImplementedError(f'gtile_blk_mask supports <=32 AO blocks (<=2048 active AOs), got nb={nb}')
        masks_s = np.zeros(gt1 - gt0, dtype=np.uint32)
        for b in range(nb):
            blk_aos = act_aos[b * tile_ao:(b + 1) * tile_ao]
            has_any = sub[:, blk_aos].any(axis=1)
            masks_s |= has_any.astype(np.uint32) << np.uint32(b)
        gtile_blk_mask[gt0:gt1] = masks_s

        for ib in range(nb):
            for jb in range(ib, nb):  # upper blocks only: kernel folds (jb, ib) into (ib, jb); caller adds the transpose
                req_u = np.uint32((1 << ib) | (1 << jb))
                # Skip task completely if no micro-tile in this super-box has both ib & jb active
                if not np.any((masks_s & req_u) == req_u):
                    continue
                req_i = int(np.array([req_u], dtype=np.uint32).view(np.int32)[0])
                tasks.append((s, ib * tile_ao, jb * tile_ao, req_i))

    sbox_ao_list = (np.concatenate(sbox_lists).astype(np.int32)
                    if sbox_lists else np.zeros(1, dtype=np.int32))
    if not tasks:
        tasks_arr = np.array([[0, 0, 0, -1]], dtype=np.int32)
    else:
        tasks_arr = np.ascontiguousarray(tasks, dtype=np.int32)
    return sbox_ao_off, sbox_ao_list, gtile_blk_mask, tasks_arr, g_per_split, actual_nsplit


def split_coords4(xyz):
    '''FP64 (n,3) -> two FP32 (n,4) arrays with hi + lo = xyz to ~FP64 accuracy.'''
    xyz = np.asarray(xyz, dtype=np.float64)
    hi, lo = np.zeros((2, xyz.shape[0], 4), dtype=np.float32)
    hi[:, :3] = xyz
    lo[:, :3] = xyz - hi[:, :3].astype(np.float64)
    return hi, lo


def build_c2s_csr(c2s, tol=1e-12):
    """Convert block-diagonal c2s (ncart, nao) and c2s.T (nao, ncart) to tiny float32 CSR tables."""
    c2s = np.asarray(c2s, dtype=np.float32)

    def _to_csr(mat):
        R = mat.shape[0]
        rows, cols = np.nonzero(np.abs(mat) > tol)
        counts = np.bincount(rows, minlength=R).astype(np.int32)
        off = np.zeros(R + 1, dtype=np.int32)
        np.cumsum(counts, out=off[1:])
        idx = cols.astype(np.int32)
        val = mat[rows, cols].astype(np.float32)
        return off, np.ascontiguousarray(idx), np.ascontiguousarray(val)

    c2s_csr = _to_csr(c2s)
    c2s_t_csr = _to_csr(c2s.T)
    return c2s_csr, c2s_t_csr


def can_build_grids_gpu(grids):
    '''True if build_grids_gpu reproduces grids.build() for this Grids setup.'''
    from pyscf.dft import gen_grid, radi
    return (type(grids) is gen_grid.Grids and grids.becke_scheme is gen_grid.original_becke and grids.mol.natm <= 240
            and grids.radii_adjust in (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust))


def build_grids_gpu(grids, mol=None, with_non0tab=False, sort_grids=True, ctx=None, queue=None, **kwargs):
    """Build a PySCF dft.Grids object using the OpenCL FP32 Becke partition kernel.

    Matches Grids.build() layout (coords, weights, atm_idx, quadrature_weights,
    spatial arg_group_grids sort, alignment padding, optional non0tab).
    Supports original_becke with treutler_atomic_radii_adjust, becke_atomic_radii_adjust, or None.
    """
    import pyopencl as cl
    from pyscf.dft import gen_grid, radi
    from pyscf.OpenCL import init_device

    if mol is None:
        mol = grids.mol
    if grids.becke_scheme is not gen_grid.original_becke:
        raise NotImplementedError('build_grids_gpu only supports original_becke')
    if grids.radii_adjust not in (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust):
        raise NotImplementedError(f'build_grids_gpu does not support radii_adjust={grids.radii_adjust}')

    natm = mol.natm
    if natm <= 1:
        return grids.build(mol=mol, with_non0tab=with_non0tab, sort_grids=sort_grids, **kwargs)
    if natm > 240:
        raise NotImplementedError(f'build_grids_gpu supports <=240 atoms, got natm={natm}')

    if ctx is None or queue is None:
        ctx, queue = init_device(quiet=True)

    atom_grids_tab = grids.gen_atomic_grids(
        mol, grids.atom_grid, grids.radi_method, grids.level, grids.prune, **kwargs)
    atm_coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    ngrids = sum(atom_grids_tab[mol.atom_symbol(ia)][1].size for ia in range(natm))

    coords64 = np.empty((ngrids, 3), dtype=np.float64)
    vol64 = np.empty(ngrids, dtype=np.float64)
    owner = np.empty(ngrids, dtype=np.int32)
    p0 = 0
    for ia in range(natm):
        rc, vol = atom_grids_tab[mol.atom_symbol(ia)]
        p1 = p0 + vol.size
        coords64[p0:p1] = rc + atm_coords[ia]
        vol64[p0:p1] = vol
        owner[p0:p1] = ia
        p0 = p1

    coords4 = np.zeros((ngrids, 4), dtype=np.float32)
    coords4[:, :3] = coords64
    ac4 = np.zeros((natm, 4), dtype=np.float32)
    ac4[:, :3] = atm_coords

    diff = atm_coords[:, None, :] - atm_coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    with np.errstate(divide='ignore'):
        inv_dist = np.where(dist > 0.0, 1.0 / dist, 0.0).astype(np.float32)

    if callable(grids.radii_adjust) and grids.atomic_radii is not None:
        f_rad = grids.radii_adjust(mol, grids.atomic_radii)
        rad_tab = np.array([[f_rad(i, j, 0.0) for j in range(natm)] for i in range(natm)], dtype=np.float32)
        has_radii = 1
    else:
        rad_tab = np.zeros((natm, natm), dtype=np.float32)
        has_radii = 0

    prg = get_box_gemm_prg(ctx)
    krn_key = (id(prg), 'becke_partition_f32')
    krn = _box_krn_cache.get(krn_key)
    if krn is None:
        krn = cl.Kernel(prg, 'becke_partition_f32')
        _box_krn_cache[krn_key] = krn
    mf = cl.mem_flags
    d_c = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=coords4)
    d_o = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=owner)
    d_a = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ac4)
    d_id = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=inv_dist)
    d_rt = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rad_tab)
    d_r = cl.Buffer(ctx, mf.WRITE_ONLY, size=ngrids * 4)

    wg = 64 if natm <= 160 else 32
    gsz = ((ngrids + wg - 1) // wg) * wg
    krn(
        queue, (gsz,), (wg,),
        d_c, d_o, d_a, d_id, d_rt, d_r,
        cl.LocalMemory(natm * wg * 4), cl.LocalMemory(natm * 16),
        np.int32(natm), np.int32(ngrids), np.int32(has_radii))
    ratio = np.empty(ngrids, dtype=np.float32)
    cl.enqueue_copy(queue, ratio, d_r).wait()

    grids.coords = coords64
    grids.weights = vol64 * ratio.astype(np.float64)
    grids.atm_idx = owner
    grids.quadrature_weights = vol64

    if sort_grids:
        idx = gen_grid.arg_group_grids(mol, grids.coords)
        grids._select_grids(idx)

    grids._add_padding()

    if with_non0tab:
        grids.non0tab = grids.make_mask(mol, grids.coords)
        grids.screen_index = grids.non0tab
    else:
        grids.screen_index = grids.non0tab = None
    return grids
