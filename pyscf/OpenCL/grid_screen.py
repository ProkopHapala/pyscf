"""Grid-point tile atom screening for sparse OpenCL XC (DFTB-style).

DFTB reference: pyBall/DFTB/Grid_dftb.py `build_tasks_gpu`, Grid_dftb.cl `count_atoms_per_block`.
Each atom carries a cutoff radius Rcut; a grid tile (bbox) keeps only atoms whose
sphere overlaps the tile (sphere-AABB test). Here a tile is one NPTILE chunk of
DFT grid points (not an 8^3 voxel block).

Cutoff per atom: max over its radial splines of the last radius where |R(r)| > eps*peak.
Optional margin accounts for angular factors (x^l y^m z^n).

Backends for ``build_gtile_atom_lists``:
  - ``fast`` (default): vectorized NumPy — O(n_gtile·natoms) without Python tile loops
  - ``ref``: original pure-Python path (parity / rollback)

Override default via env ``PYSCF_GRID_SCREEN=ref|fast`` or kwarg ``backend=``.

Hermite ``rmax_ang`` helpers (``estimate_rmax_ang``):
  - ``bbox`` (default): O(G+N) triangle bound about grid AABB center (≥ exact)
  - ``corner``: O(8·N) max atom→AABB-corner distance (looser)
  - ``exact``: O(G·N) max atom–grid distance (legacy; slow)

Override via env ``PYSCF_RMAX_MODE=bbox|corner|exact`` or ``estimate_rmax_ang(..., mode=)``.
"""
import os
import numpy as np

from . import round_up

# Default backends (fast path on; keep ref for parity/rollback)
DEFAULT_SCREEN_BACKEND = os.environ.get('PYSCF_GRID_SCREEN', 'fast').lower()
DEFAULT_RMAX_MODE = os.environ.get('PYSCF_RMAX_MODE', 'bbox').lower()

_SCREEN_CSR_KEYS = (
    'gtile_atom_off', 'gtile_atom_list', 'gtile_pair_off', 'gtile_pair_ij',
    'pair_gtile_off', 'pair_gtile_list', 'n_pairs',
)


def shell_rcut_bohr(radial_values, r_bohr, eps=1e-7):
    '''Last radius (Bohr) where |R| >= eps * max|R| on the Hermite grid.'''
    rv = np.abs(np.asarray(radial_values, dtype=np.float64))
    r = np.asarray(r_bohr, dtype=np.float64)
    peak = float(rv.max()) if rv.size else 0.0
    if peak < 1e-30:
        return 0.0
    thresh = eps * peak
    above = np.nonzero(rv >= thresh)[0]
    if above.size == 0:
        return 0.0
    return float(r[above[-1]])


def compute_atom_rcut(plan, eps=1e-7, margin_bohr=0.5, l_angular_margin=True):
    '''Per-atom cutoff radius in Bohr (conservative for all shells on the atom).

    margin_bohr: added after radial tail (covers polynomial angular extent).
    l_angular_margin: scale margin by sqrt(l+1) per shell when taking max.
    '''
    natoms = plan.natoms
    rcut = np.zeros(natoms, dtype=np.float32)
    r_bohr = plan.r
    for ia in range(natoms):
        off = int(plan.atom_radial_offset[ia])
        ns = int(plan.atom_radial_offset[ia + 1] - off)
        rmax = 0.0
        for s in range(ns):
            ir = int(plan.atom_radial_list[off + s])
            l = int(plan.radial_l[ir])
            rs = shell_rcut_bohr(plan.radial_values[ir], r_bohr, eps=eps)
            if l_angular_margin and l > 0:
                rs += margin_bohr * np.sqrt(float(l + 1))
            else:
                rs += margin_bohr
            rmax = max(rmax, rs)
        rcut[ia] = rmax
    return rcut


def sphere_aabb_overlap(center, radius, bbox_min, bbox_max):
    '''True if sphere (center, radius) intersects axis-aligned box [min, max].'''
    closest = np.clip(center, bbox_min, bbox_max)
    diff = center - closest
    return float(np.dot(diff, diff)) < radius * radius


def estimate_rmax_ang(coords, atom_coords, mode=None, margin_ang=0.2, bohr_to_ang=None):
    '''Hermite radial table extent (Angstrom) covering all grid↔atom distances.

    mode:
      ``bbox``   — triangle inequality about grid AABB center: max|R−c|+max|r−c| (O(G+N); ≥ exact)
      ``corner`` — max distance from atoms to the 8 grid-AABB corners (O(8·N); looser)
      ``exact``  — max ||r_g − R_a|| over all grids×atoms (legacy; O(G·N), slow)

    Returns float Angstrom. ``bbox``/``corner`` are always ≥ ``exact`` (safe for table sizing).
    '''
    if mode is None:
        mode = DEFAULT_RMAX_MODE
    mode = str(mode).lower()
    if bohr_to_ang is None:
        from pyscf.data import nist
        bohr_to_ang = float(nist.BOHR)
    coords = np.asarray(coords, dtype=np.float64)
    atom_coords = np.asarray(atom_coords, dtype=np.float64)
    if mode == 'exact':
        rmax_bohr = float(np.max(np.linalg.norm(
            coords[:, None, :] - atom_coords[None, :, :], axis=2)))
    elif mode == 'bbox':
        cmin = coords.min(axis=0)
        cmax = coords.max(axis=0)
        c = 0.5 * (cmin + cmax)
        rmax_bohr = float(np.linalg.norm(atom_coords - c, axis=1).max()
                          + np.linalg.norm(coords - c, axis=1).max())
    elif mode == 'corner':
        cmin = coords.min(axis=0)
        cmax = coords.max(axis=0)
        corners = np.array([
            [cmin[0], cmin[1], cmin[2]], [cmin[0], cmin[1], cmax[2]],
            [cmin[0], cmax[1], cmin[2]], [cmin[0], cmax[1], cmax[2]],
            [cmax[0], cmin[1], cmin[2]], [cmax[0], cmin[1], cmax[2]],
            [cmax[0], cmax[1], cmin[2]], [cmax[0], cmax[1], cmax[2]],
        ], dtype=np.float64)
        rmax_bohr = float(np.linalg.norm(corners[:, None, :] - atom_coords[None, :, :], axis=2).max())
    else:
        raise ValueError(f"rmax mode must be 'bbox', 'corner', or 'exact'; got {mode!r}")
    return rmax_bohr * bohr_to_ang + float(margin_ang)


def _screen_stats(n_gtile, ngrids, natoms, natom_total, npair_total, na_max):
    return {
        'n_gtile': n_gtile,
        'ngrids': ngrids,
        'natoms': natoms,
        'na_max': na_max,
        'na_mean': natom_total / max(n_gtile, 1),
        'npair_mean': npair_total / max(n_gtile, 1),
        'dense_atom_loops_per_gtile': natoms,
        'sparse_atom_factor': natoms / max(natom_total / max(n_gtile, 1), 1e-9),
        'dense_pair_loops_per_gtile': natoms * natoms,
        'sparse_pair_factor': (natoms * natoms) / max(npair_total / max(n_gtile, 1), 1e-9),
    }


def build_gtile_atom_lists_ref(coords, atom_coords, atom_rcut, nptile, natoms, pair_screen=True):
    '''Original pure-Python gTile screen CSR (parity reference / rollback).'''
    coords = np.asarray(coords, dtype=np.float64)
    atom_coords = np.asarray(atom_coords, dtype=np.float64)
    atom_rcut = np.asarray(atom_rcut, dtype=np.float64)
    ngrids = coords.shape[0]
    n_gtile = round_up(ngrids, nptile) // nptile

    gtile_atom_off = np.zeros(n_gtile + 1, dtype=np.int32)
    gtile_atom_list = []
    gtile_pair_off = np.zeros(n_gtile + 1, dtype=np.int32)
    gtile_pair_ij = []
    natom_total = 0
    npair_total = 0
    na_max = 0

    for gtile in range(n_gtile):
        g0 = gtile * nptile
        g1 = min(g0 + nptile, ngrids)
        if g0 >= ngrids:
            gtile_atom_off[gtile + 1] = gtile_atom_off[gtile]
            gtile_pair_off[gtile + 1] = gtile_pair_off[gtile]
            continue
        pts = coords[g0:g1]
        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        active = []
        for ia in range(natoms):
            if sphere_aabb_overlap(atom_coords[ia], atom_rcut[ia], bbox_min, bbox_max):
                active.append(ia)
        na = len(active)
        na_max = max(na_max, na)
        gtile_atom_list.extend(active)
        gtile_atom_off[gtile + 1] = gtile_atom_off[gtile] + na
        natom_total += na

        if pair_screen:
            pairs = []
            for ii, ia in enumerate(active):
                for jj in range(ii, len(active)):
                    ja = active[jj]
                    rij = atom_coords[ja] - atom_coords[ia]
                    if np.dot(rij, rij) <= (atom_rcut[ia] + atom_rcut[ja]) ** 2:
                        pairs.extend((ia, ja))
            gtile_pair_ij.extend(pairs)
            gtile_pair_off[gtile + 1] = gtile_pair_off[gtile] + len(pairs) // 2
            npair_total += len(pairs) // 2
        else:
            gtile_pair_off[gtile + 1] = gtile_pair_off[gtile]

    out = {
        'gtile_atom_off': np.asarray(gtile_atom_off, dtype=np.int32),
        'gtile_atom_list': np.asarray(gtile_atom_list, dtype=np.int32),
        'gtile_pair_off': np.asarray(gtile_pair_off, dtype=np.int32),
        'gtile_pair_ij': np.asarray(gtile_pair_ij, dtype=np.int32),
        'atom_rcut': atom_rcut.astype(np.float32),
        'stats': _screen_stats(n_gtile, ngrids, natoms, natom_total, npair_total, na_max),
        'backend': 'ref',
    }
    if pair_screen:
        out.update(invert_gtile_pairs_to_pair_gtiles(
            out['gtile_pair_off'], out['gtile_pair_ij'], natoms, n_gtile))
    return out


def build_gtile_atom_lists_fast(coords, atom_coords, atom_rcut, nptile, natoms,
                                pair_screen=True, emit_gtile_pairs=False):
    '''Vectorized NumPy gTile screen CSR — bit-identical pair→gTile CSR to ``_ref``.

    Production XC uploads ``gtile_atom_*`` + ``pair_gtile_*`` only. Building the
    intermediate ``gtile_pair_ij`` (``emit_gtile_pairs=True``) is optional and slow
    (Python scatter); keep off by default. Parity vs ref checks ``pair_gtile_*``.
    '''
    coords = np.asarray(coords, dtype=np.float64)
    atom_coords = np.asarray(atom_coords, dtype=np.float64)
    atom_rcut = np.asarray(atom_rcut, dtype=np.float64)
    ngrids = coords.shape[0]
    n_gtile = round_up(ngrids, nptile) // nptile
    pad = n_gtile * nptile - ngrids
    # Pad with last point: does not change last-tile AABB (point already in tile).
    if pad:
        coords_p = np.vstack([coords, np.repeat(coords[-1:], pad, axis=0)])
    else:
        coords_p = coords
    tiles = coords_p.reshape(n_gtile, nptile, 3)
    bmin = tiles.min(axis=1)
    bmax = tiles.max(axis=1)
    c = atom_coords[None, :, :]
    closest = np.minimum(np.maximum(c, bmin[:, None, :]), bmax[:, None, :])
    d2 = ((c - closest) ** 2).sum(axis=-1)
    active_mask = d2 < (atom_rcut[None, :] ** 2)  # (n_gtile, natoms)

    counts = active_mask.sum(axis=1).astype(np.int32)
    gtile_atom_off = np.zeros(n_gtile + 1, dtype=np.int32)
    np.cumsum(counts, out=gtile_atom_off[1:])
    gtile_atom_list = np.where(active_mask)[1].astype(np.int32)
    natom_total = int(gtile_atom_list.size)
    na_max = int(counts.max()) if n_gtile else 0

    out = {
        'gtile_atom_off': gtile_atom_off,
        'gtile_atom_list': gtile_atom_list,
        'atom_rcut': atom_rcut.astype(np.float32),
        'backend': 'fast',
    }

    if not pair_screen:
        out['gtile_pair_off'] = np.zeros(n_gtile + 1, dtype=np.int32)
        out['gtile_pair_ij'] = np.empty(0, dtype=np.int32)
        out['stats'] = _screen_stats(n_gtile, ngrids, natoms, natom_total, 0, na_max)
        return out

    ia, ja = np.triu_indices(natoms)
    rij2 = ((atom_coords[ja] - atom_coords[ia]) ** 2).sum(axis=1)
    pair_ok = rij2 <= (atom_rcut[ia] + atom_rcut[ja]) ** 2
    n_pairs = natoms * (natoms + 1) // 2

    # Per pair: gTiles where both atoms active (ascending — matches ref invert order)
    pair_lists = [None] * n_pairs
    lengths = np.zeros(n_pairs, dtype=np.int32)
    npair_tile_total = 0
    for p in range(n_pairs):
        if not pair_ok[p]:
            pair_lists[p] = np.empty(0, dtype=np.int32)
            continue
        tiles_ij = np.flatnonzero(active_mask[:, ia[p]] & active_mask[:, ja[p]]).astype(np.int32)
        pair_lists[p] = tiles_ij
        lengths[p] = tiles_ij.size
        npair_tile_total += int(tiles_ij.size)

    pair_gtile_off = np.zeros(n_pairs + 1, dtype=np.int32)
    np.cumsum(lengths, out=pair_gtile_off[1:])
    pair_gtile_list = (np.concatenate(pair_lists) if npair_tile_total
                       else np.empty(0, dtype=np.int32))

    npair_total = int(lengths.sum())  # sum over pairs of (#tiles) == sum over tiles of (#pairs)
    if emit_gtile_pairs:
        gtile_pair_counts = np.zeros(n_gtile, dtype=np.int32)
        for p in range(n_pairs):
            if lengths[p]:
                gtile_pair_counts[pair_lists[p]] += 1
        gtile_pair_off = np.zeros(n_gtile + 1, dtype=np.int32)
        np.cumsum(gtile_pair_counts, out=gtile_pair_off[1:])
        gtile_pair_ij = np.empty(int(gtile_pair_off[-1]) * 2, dtype=np.int32)
        cursor = gtile_pair_off[:-1].copy()
        for p in range(n_pairs):
            if not lengths[p]:
                continue
            i, j = int(ia[p]), int(ja[p])
            for gt in pair_lists[p]:
                k = int(cursor[gt])
                gtile_pair_ij[2 * k] = i
                gtile_pair_ij[2 * k + 1] = j
                cursor[gt] = k + 1
        out['gtile_pair_off'] = gtile_pair_off
        out['gtile_pair_ij'] = gtile_pair_ij
    else:
        # Placeholders so keys exist; not used by XC upload path.
        out['gtile_pair_off'] = np.zeros(n_gtile + 1, dtype=np.int32)
        out['gtile_pair_ij'] = np.empty(0, dtype=np.int32)

    out.update({
        'pair_gtile_off': pair_gtile_off,
        'pair_gtile_list': pair_gtile_list,
        'n_pairs': n_pairs,
        'stats': _screen_stats(n_gtile, ngrids, natoms, natom_total, npair_total, na_max),
    })
    return out


def build_gtile_atom_lists(coords, atom_coords, atom_rcut, nptile, natoms,
                           pair_screen=True, backend=None, emit_gtile_pairs=False):
    '''Build per-gTile lists of active atoms (and optional active pairs).

    backend: ``fast`` (default) | ``ref``. See module docstring / ``PYSCF_GRID_SCREEN``.

    Returns dict with:
      gtile_atom_off  (n_gtile+1,) int32 CSR offsets into gtile_atom_list
      gtile_atom_list (n_active,) int32 atom indices
      gtile_pair_off / gtile_pair_ij  (ref always; fast only if emit_gtile_pairs)
      pair_gtile_off / pair_gtile_list  (if pair_screen) inverted CSR for screened vmat
      stats           dict of screening statistics
      backend         which path ran
    '''
    if backend is None:
        backend = DEFAULT_SCREEN_BACKEND
    backend = str(backend).lower()
    if backend == 'fast':
        return build_gtile_atom_lists_fast(
            coords, atom_coords, atom_rcut, nptile, natoms,
            pair_screen=pair_screen, emit_gtile_pairs=emit_gtile_pairs)
    if backend == 'ref':
        return build_gtile_atom_lists_ref(
            coords, atom_coords, atom_rcut, nptile, natoms, pair_screen=pair_screen)
    raise ValueError(f"screen backend must be 'fast' or 'ref'; got {backend!r}")


def compare_screen_csr(a, b, pair_screen=True, require_gtile_pairs=False):
    '''Exact integer CSR parity between two ``build_gtile_atom_lists`` results.

    Default compares production keys (atom CSR + pair→gTile). Set
    ``require_gtile_pairs=True`` to also demand ``gtile_pair_*`` (needs
    ``emit_gtile_pairs=True`` on fast).
    '''
    keys = ['gtile_atom_off', 'gtile_atom_list']
    if pair_screen:
        keys += ['pair_gtile_off', 'pair_gtile_list', 'n_pairs']
        if require_gtile_pairs:
            keys += ['gtile_pair_off', 'gtile_pair_ij']
    mismatches = []
    detail = {}
    for k in keys:
        if k not in a or k not in b:
            mismatches.append(k)
            detail[k] = False
            continue
        va, vb = a[k], b[k]
        if np.isscalar(va) or np.isscalar(vb):
            eq = (va == vb)
        else:
            eq = np.array_equal(va, vb)
        detail[k] = bool(eq)
        if not eq:
            mismatches.append(k)
    return {'ok': len(mismatches) == 0, 'mismatches': mismatches, 'detail': detail}


def assert_screen_parity(coords, atom_coords, atom_rcut, nptile, natoms,
                         pair_screen=True, require_gtile_pairs=False):
    '''Run ref vs fast and raise AssertionError on CSR mismatch. Returns (ref, fast, report).'''
    ref = build_gtile_atom_lists_ref(coords, atom_coords, atom_rcut, nptile, natoms, pair_screen)
    fast = build_gtile_atom_lists_fast(
        coords, atom_coords, atom_rcut, nptile, natoms, pair_screen,
        emit_gtile_pairs=require_gtile_pairs)
    report = compare_screen_csr(ref, fast, pair_screen=pair_screen,
                                require_gtile_pairs=require_gtile_pairs)
    if not report['ok']:
        raise AssertionError(f'screen CSR parity failed: {report["mismatches"]}')
    return ref, fast, report


def upper_pair_id(ia, ja, natoms):
    '''Packed index for ia <= ja in [0, natoms*(natoms+1)/2).'''
    if ia > ja:
        ia, ja = ja, ia
    return ia * natoms - ia * (ia + 1) // 2 + ja


def invert_gtile_pairs_to_pair_gtiles(gtile_pair_off, gtile_pair_ij, natoms, n_gtile):
    '''Invert gTile→(ia<=ja) lists into pair→gTile CSR for screened vmat.

    Returns:
      pair_gtile_off  (n_pairs+1,) int32
      pair_gtile_list (n_active_pair_tiles,) int32 gTile indices
      n_pairs         int = natoms*(natoms+1)//2
    '''
    n_pairs = natoms * (natoms + 1) // 2
    buckets = [[] for _ in range(n_pairs)]
    gtile_pair_off = np.asarray(gtile_pair_off, dtype=np.int32)
    gtile_pair_ij = np.asarray(gtile_pair_ij, dtype=np.int32)
    for gt in range(n_gtile):
        p0 = int(gtile_pair_off[gt])
        p1 = int(gtile_pair_off[gt + 1])
        for p in range(p0, p1):
            ia = int(gtile_pair_ij[2 * p])
            ja = int(gtile_pair_ij[2 * p + 1])
            buckets[upper_pair_id(ia, ja, natoms)].append(gt)
    pair_gtile_off = np.zeros(n_pairs + 1, dtype=np.int32)
    pair_gtile_list = []
    for pid in range(n_pairs):
        pair_gtile_list.extend(buckets[pid])
        pair_gtile_off[pid + 1] = len(pair_gtile_list)
    return {
        'pair_gtile_off': pair_gtile_off,
        'pair_gtile_list': np.asarray(pair_gtile_list, dtype=np.int32),
        'n_pairs': n_pairs,
    }
