'''Task lists of the box kernels in C (lib/smalldft/box_plan.c) against the numpy reference; grids of COSX on the GPU against the CPU.'''
import os
import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft import gen_grid
from pyscf.OpenCL import box_gemm as B

BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
MOLS = ((BENZENE, 'def2-svp'), ('O 0 0 0; H 0 .757 .587; H 0 -.757 .587', 'def2-tzvpd'), ('H 0 0 0; Cl 0 0 25', 'def2-svp'), ('Ne 0 0 0', 'sto-3g'))


def ref_mask(coords, sh_pos, sh_rcut, sh_cart_owner):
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


def ref_plan(ao_active_64, ngrids, nsplit, tile_ao=64, sort_by_activity=True):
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


def same(a, b):
    return all(np.array_equal(x, y) and np.asarray(x).dtype == np.asarray(y).dtype for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize('atom,basis', MOLS)
def test_lists(atom, basis):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    g = dft.Grids(mol)
    g.level = 1
    g.build(sort_grids=False)
    X = g.coords
    idx = gen_grid.arg_group_grids(mol, X)
    assert np.array_equal(B.group_sort(mol, X), idx)
    i = B.build_species_gto(mol)
    for X in (X[idx], X[idx][:-37], X[idx][:50]):  # last box not full
        a = B.build_box_ao_mask_64(X, i['sh_pos'], i['sh_rcut'], i['sh_cart_owner'])
        assert same(a, ref_mask(X, i['sh_pos'], i['sh_rcut'], i['sh_cart_owner']))
        for ns, tile in ((1, 64), (7, 64), (16, 8), (100000, 16)):
            assert same(B.build_vmat_superbox_plan(a[0], len(X), ns, tile), ref_plan(a[0], len(X), ns, tile))


def test_plan_empty_and_too_large():
    e = np.zeros((9, 40), dtype=bool)
    assert same(B.build_vmat_superbox_plan(e, 9 * 64, 4), ref_plan(e, 9 * 64, 4))
    e[3:5, 7] = True
    assert same(B.build_vmat_superbox_plan(e, 9 * 64, 4), ref_plan(e, 9 * 64, 4))
    with pytest.raises(NotImplementedError):
        B.build_vmat_superbox_plan(np.ones((4, 33 * 8), dtype=bool), 4 * 64, 2, 8)


@pytest.mark.parametrize('atom,basis', MOLS[:3])
@pytest.mark.parametrize('level', (0, 2))
def test_cosx_grid(atom, basis, level):
    pytest.importorskip('pyopencl')
    from pyscf.sgx.sgx_jk import init_gridss
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    ref, g = init_gridss(mol, level, True).build(), init_gridss(mol, level, True)
    assert B.can_build_grids_gpu(g)
    B.build_grids_gpu(g)
    assert np.array_equal(g.coords, ref.coords)
    assert (abs(g.weights - ref.weights) <= 1e-5 * g.quadrature_weights).all()
