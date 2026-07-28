'''grid_gto.py — FDBM uniform-grid GTO ρ from pySCF DM (tiled Hermite OpenCL).

Replaces CPU numint.eval_ao×eval_rho on Cartesian voxels for AFM/FDBM. Reuses
MappedHermiteRadialBasis (contracted R on mapped log-u) and DFTB-style 8³ task
graph; does **not** use XC Becke rho_gga kernels.

Design:
- dm_cart = c2s @ dm_sph @ c2s.T so the kernel stays Cartesian (XC Hermite convention).
- Shell list = PySCF basis shells (multi-ζ); never DFTB ish=l packing.
- multizeta = one pass; split_zeta = same-rank + mandatory cross-rank accumulates.
- Box build on GPU (count/fill/compact); CPU loop over blocks was ~1.4 s/pass on
  pentacene FDBM grids and dwarfed the ~60 ms density kernel.

Caveats:
- Not wired into AFM_utils yet; Grid_dftb.py here is spammm-import reference only.
- Atom rcut = max shell rcut → diffuse GTOs make large task sets.
- Compile + Hermite tables are startup; exclude from ρ_proj hot timing.
'''
from __future__ import annotations

import os
import time
import numpy as np
import pyopencl as cl

from pyscf.data import nist
from .radial_hermite import MappedHermiteRadialBasis
from . import init_device, get_ctx, get_queue

ANG = nist.BOHR
BLOCK = 8
_CL_PATH = os.path.join(os.path.dirname(__file__), 'gto_grid.cl')

ATOM_DTYPE = np.dtype([
    ('pos_rcut', 'f4', 4),
    ('i0orb', 'i4'), ('norb', 'i4'),
    ('i0sh', 'i4'), ('nsh', 'i4'),
], align=True)

ATOM2_DTYPE = np.dtype([
    ('pos_rcut', 'f4', 4),
    ('i0orb_r', 'i4'), ('norb_r', 'i4'), ('i0sh_r', 'i4'), ('nsh_r', 'i4'),
    ('i0orb_s', 'i4'), ('norb_s', 'i4'), ('i0sh_s', 'i4'), ('nsh_s', 'i4'),
], align=True)

SHELL_DTYPE = np.dtype([
    ('l', 'i4'), ('ir', 'i4'), ('iorb', 'i4'), ('pad', 'i4'),
], align=True)

TASK_DTYPE = np.dtype([
    ('x', 'i4'), ('y', 'i4'), ('z', 'i4'), ('w', 'i4'),
    ('na', 'i4'), ('nj', 'i4'), ('pad1', 'i4'), ('pad2', 'i4'),
])

GRID_DTYPE = np.dtype([
    ('origin', 'f4', 4), ('dA', 'f4', 4), ('dB', 'f4', 4), ('dC', 'f4', 4),
    ('ngrid', 'i4', 4),
])


def shell_zeta_ranks(mol):
    '''Rank of each basis shell within (atom, l): 0 = first ζ, 1 = second, …'''
    rank = np.zeros(mol.nbas, dtype=np.int32)
    for ia in range(mol.natm):
        count_l = {}
        for ib in range(mol.nbas):
            if mol.bas_atom(ib) != ia:
                continue
            l = mol.bas_angular(ib)
            rank[ib] = count_l.get(l, 0)
            count_l[l] = rank[ib] + 1
    return rank


def shell_rcut_bohr(mol, ib, eps=1e-8):
    alpha = float(np.min(mol.bas_exp(ib)))
    return float(np.sqrt(-np.log(eps) / alpha))


def dm_sph_to_cart(mol, dm_sph):
    c2s = mol.cart2sph_coeff(normalized='sp')
    return np.asarray(c2s @ dm_sph @ c2s.T, dtype=np.float64)


def _sphere_aabb(pos, rcut, bmin, bmax):
    nearest = np.minimum(np.maximum(pos, bmin), bmax)
    d = pos - nearest
    return float(np.dot(d, d)) <= rcut * rcut


def build_tasks_cpu(atom_pos, atom_rcut, grid_spec, nMaxAtom=64, block=BLOCK):
    '''Atom-centric CPU fallback. Prefer build_tasks_gpu for production grids.'''
    origin = np.asarray(grid_spec['origin'][:3], dtype=np.float64)
    dA = np.asarray(grid_spec['dA'][:3], dtype=np.float64)
    dB = np.asarray(grid_spec['dB'][:3], dtype=np.float64)
    dC = np.asarray(grid_spec['dC'][:3], dtype=np.float64)
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    dx, dy, dz = float(dA[0]), float(dB[1]), float(dC[2])
    nx, ny, nz = [int(x) for x in grid_spec['ngrid'][:3]]
    nbx = (nx + block - 1) // block
    nby = (ny + block - 1) // block
    nbz = (nz + block - 1) // block
    n_blocks_total = nbx * nby * nbz
    natoms = len(atom_pos)
    bx, by, bz = block * dx, block * dy, block * dz
    inv_bx, inv_by, inv_bz = 1.0 / bx, 1.0 / by, 1.0 / bz
    counts = np.zeros(n_blocks_total, dtype=np.int32)
    hits_ia, hits_bl = [], []
    for ia in range(natoms):
        px, py, pz = float(atom_pos[ia, 0]), float(atom_pos[ia, 1]), float(atom_pos[ia, 2])
        rc = float(atom_rcut[ia]); rc2 = rc * rc
        ix0 = max(int(np.floor((px - rc - ox) * inv_bx)), 0)
        iy0 = max(int(np.floor((py - rc - oy) * inv_by)), 0)
        iz0 = max(int(np.floor((pz - rc - oz) * inv_bz)), 0)
        ix1 = min(int(np.floor((px + rc - ox) * inv_bx)), nbx - 1)
        iy1 = min(int(np.floor((py + rc - oy) * inv_by)), nby - 1)
        iz1 = min(int(np.floor((pz + rc - oz) * inv_bz)), nbz - 1)
        for ix in range(ix0, ix1 + 1):
            bmin_x = ox + ix * bx; bmax_x = bmin_x + bx
            qx = px if bmin_x <= px <= bmax_x else (bmin_x if px < bmin_x else bmax_x)
            for iy in range(iy0, iy1 + 1):
                bmin_y = oy + iy * by; bmax_y = bmin_y + by
                qy = py if bmin_y <= py <= bmax_y else (bmin_y if py < bmin_y else bmax_y)
                for iz in range(iz0, iz1 + 1):
                    bmin_z = oz + iz * bz; bmax_z = bmin_z + bz
                    qz = pz if bmin_z <= pz <= bmax_z else (bmin_z if pz < bmin_z else bmax_z)
                    if (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2 <= rc2:
                        bl = (ix * nby + iy) * nbz + iz
                        counts[bl] += 1
                        hits_ia.append(ia); hits_bl.append(bl)
    max_count = int(counts.max()) if n_blocks_total else 0
    if max_count > nMaxAtom:
        raise RuntimeError(f'block atom count {max_count} > nMaxAtom={nMaxAtom}')
    active = np.nonzero(counts)[0]
    n_tasks = int(active.size)
    active = active[np.argsort(-counts[active])]
    task_of = np.full(n_blocks_total, -1, dtype=np.int32)
    task_of[active] = np.arange(n_tasks, dtype=np.int32)
    tasks_np = np.zeros(n_tasks, dtype=TASK_DTYPE)
    task_atoms = np.full((n_tasks, nMaxAtom), -1, dtype=np.int32)
    fill = np.zeros(n_tasks, dtype=np.int32)
    for it, bl in enumerate(active):
        ix = int(bl // (nby * nbz)); rem = int(bl % (nby * nbz))
        iy = rem // nbz; iz = rem % nbz
        tasks_np[it]['x'], tasks_np[it]['y'], tasks_np[it]['z'] = ix, iy, iz
        tasks_np[it]['na'] = int(counts[bl]); tasks_np[it]['nj'] = -1
    for ia, bl in zip(hits_ia, hits_bl):
        it = int(task_of[bl])
        if it < 0: continue
        slot = int(fill[it]); task_atoms[it, slot] = ia; fill[it] = slot + 1
    return tasks_np, task_atoms


def build_tasks_gpu(ctx, queue, prg, atoms_np, grid_spec, nMaxAtom=64, block=BLOCK, nloc=64):
    '''GPU task build (count → fill → compact), matching DFTB LCAO_grid.cl.'''
    mf = cl.mem_flags
    nx, ny, nz = [int(x) for x in grid_spec['ngrid'][:3]]
    nbx = (nx + block - 1) // block
    nby = (ny + block - 1) // block
    nbz = (nz + block - 1) // block
    n_blocks = nbx * nby * nbz
    natoms = len(atoms_np)
    # only pos_rcut needed; pack as AtomData if AtomData2 was passed
    if atoms_np.dtype != ATOM_DTYPE:
        atoms_task = np.zeros(natoms, dtype=ATOM_DTYPE)
        atoms_task['pos_rcut'] = atoms_np['pos_rcut']
    else:
        atoms_task = atoms_np
    grid_np = np.zeros(1, dtype=GRID_DTYPE)
    grid_np[0]['origin'][:3] = grid_spec['origin']
    grid_np[0]['dA'][:3] = grid_spec['dA']
    grid_np[0]['dB'][:3] = grid_spec['dB']
    grid_np[0]['dC'][:3] = grid_spec['dC']
    grid_np[0]['ngrid'][:3] = grid_spec['ngrid']

    buf_grid = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=grid_np)
    buf_atoms = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=atoms_task)
    buf_counts = cl.Buffer(ctx, mf.READ_WRITE, n_blocks * 4)
    buf_fill = cl.Buffer(ctx, mf.READ_WRITE, n_blocks * 4)
    buf_raw = cl.Buffer(ctx, mf.READ_WRITE, n_blocks * nMaxAtom * 4)
    cl.enqueue_fill_buffer(queue, buf_counts, np.int32(0), 0, n_blocks * 4)
    gs_atoms = ((natoms + nloc - 1) // nloc) * nloc
    prg.count_atoms_per_block(
        queue, (max(gs_atoms, nloc),), (nloc,),
        buf_grid, np.int32(natoms), buf_atoms, np.int32(block),
        np.int32(nbx), np.int32(nby), np.int32(nbz), buf_counts)
    counts = np.empty(n_blocks, dtype=np.int32)
    cl.enqueue_copy(queue, counts, buf_counts).wait()
    max_count = int(counts.max()) if n_blocks else 0
    if max_count > nMaxAtom:
        raise RuntimeError(f'GPU build_tasks: block has {max_count} atoms > nMaxAtom={nMaxAtom}')
    mask = counts > 0
    n_tasks = int(mask.sum())
    if n_tasks == 0:
        return np.zeros(0, dtype=TASK_DTYPE), np.zeros((0, nMaxAtom), dtype=np.int32)
    # prefix of nonempty → task_offsets[b] = compact index
    task_offsets = np.cumsum(mask.astype(np.int32), dtype=np.int32) - 1
    task_offsets = np.where(mask, task_offsets, 0).astype(np.int32)
    cl.enqueue_fill_buffer(queue, buf_fill, np.int32(0), 0, n_blocks * 4)
    cl.enqueue_fill_buffer(queue, buf_raw, np.int32(-1), 0, n_blocks * nMaxAtom * 4)
    prg.fill_task_atoms(
        queue, (max(gs_atoms, nloc),), (nloc,),
        buf_grid, np.int32(natoms), buf_atoms, np.int32(block),
        np.int32(nbx), np.int32(nby), np.int32(nbz),
        buf_fill, buf_raw, np.int32(nMaxAtom))
    buf_toff = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=task_offsets)
    buf_tasks = cl.Buffer(ctx, mf.WRITE_ONLY, max(n_tasks, 1) * TASK_DTYPE.itemsize)
    buf_ta = cl.Buffer(ctx, mf.WRITE_ONLY, max(n_tasks, 1) * nMaxAtom * 4)
    prg.compact_tasks(
        queue, (nbx, nby, nbz), None,
        np.int32(nbx), np.int32(nby), np.int32(nbz),
        buf_counts, buf_toff, buf_raw, buf_tasks, buf_ta, np.int32(nMaxAtom))
    tasks_np = np.empty(n_tasks, dtype=TASK_DTYPE)
    task_atoms = np.empty((n_tasks, nMaxAtom), dtype=np.int32)
    cl.enqueue_copy(queue, tasks_np, buf_tasks)
    cl.enqueue_copy(queue, task_atoms, buf_ta).wait()
    # sort by na desc (host; cheap)
    order = np.argsort(-tasks_np['na'])
    return tasks_np[order].copy(), task_atoms[order].copy()


def make_grid_spec(origin, step, ngrid):
    '''origin (3,), step scalar or (3,), ngrid (3,) — all in Bohr.'''
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    step = np.asarray(step, dtype=np.float64)
    if step.ndim == 0:
        step = np.array([step, step, step], dtype=np.float64)
    ngrid = np.asarray(ngrid, dtype=np.int32).reshape(3)
    return {
        'origin': origin,
        'dA': np.array([step[0], 0, 0], dtype=np.float64),
        'dB': np.array([0, step[1], 0], dtype=np.float64),
        'dC': np.array([0, 0, step[2]], dtype=np.float64),
        'ngrid': ngrid,
    }


def grid_coords(grid_spec):
    o = grid_spec['origin']
    nx, ny, nz = grid_spec['ngrid'][:3]
    dA, dB, dC = grid_spec['dA'], grid_spec['dB'], grid_spec['dC']
    xs = o[0] + np.arange(nx) * dA[0]
    ys = o[1] + np.arange(ny) * dB[1]
    zs = o[2] + np.arange(nz) * dC[2]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)


def rho_numint_ref(mol, dm_sph, coords, chunk=20000):
    from pyscf.dft import numint
    ni = numint.NumInt()
    rho = np.empty(coords.shape[0], dtype=np.float64)
    for i0 in range(0, coords.shape[0], chunk):
        i1 = min(i0 + chunk, coords.shape[0])
        ao = ni.eval_ao(mol, coords[i0:i1], deriv=0)
        rho[i0:i1] = ni.eval_rho(mol, ao, dm_sph, xctype='LDA')
    return rho


class GTOGridProjector:
    def __init__(self, mol, r0_ang=0.01, du=0.02, rmax_ang=8.0, nloc=64, verbosity=0):
        init_device(quiet=(verbosity <= 0))
        self.mol = mol
        self.verbosity = int(verbosity)
        self.ctx = get_ctx()
        self.queue = get_queue()
        self.nloc = int(nloc)
        self.plan = MappedHermiteRadialBasis(mol, r0_ang=r0_ang, du=du, rmax_ang=rmax_ang)
        self.zeta_rank = shell_zeta_ranks(mol)
        self.c2s = np.ascontiguousarray(mol.cart2sph_coeff(normalized='sp'), dtype=np.float64)
        self._prg_multi = None
        self._prg_split = None
        self._load_programs()
        nctr_max = max(int(self.plan.shell_nctr.max()), 1)
        self.shell_ir = np.array(
            [int(self.plan.shell_ctr_ir[ib * nctr_max]) for ib in range(mol.nbas)],
            dtype=np.int32)
        self.atom_coords = np.asarray(mol.atom_coords(), dtype=np.float64)  # Bohr
        self.rad_node = np.ascontiguousarray(self.plan.radial_nodes, dtype=np.float32)
        mf = cl.mem_flags
        self.buf_rad = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                                 hostbuf=self.rad_node)

    def _load_programs(self):
        with open(_CL_PATH) as f:
            src = f.read()
        self._prg_multi = cl.Program(self.ctx, src).build(options=['-DMAX_AO_ATOM=32', '-DMAX_AO_SPLIT=16'])
        self._prg_split = cl.Program(self.ctx, src).build(options=['-DMAX_AO_ATOM=16', '-DMAX_AO_SPLIT=16'])

    def _grid_np(self, grid_spec):
        g = np.zeros(1, dtype=GRID_DTYPE)
        g[0]['origin'][:3] = grid_spec['origin']
        g[0]['dA'][:3] = grid_spec['dA']
        g[0]['dB'][:3] = grid_spec['dB']
        g[0]['dC'][:3] = grid_spec['dC']
        g[0]['ngrid'][:3] = grid_spec['ngrid']
        return g

    def _pack_pass(self, shell_mask):
        '''Pack atoms/shells for shells where shell_mask[ib]. Returns atoms, shells, cart_index map, ncart.'''
        mol = self.mol
        plan = self.plan
        shells = []
        atom_recs = []
        # global cart index of each packed local ao (for dm extraction)
        cart_ids = []
        for ia in range(mol.natm):
            i0sh = len(shells)
            i0orb = len(cart_ids)
            iorb = 0
            rcut = 0.0
            for ib in range(mol.nbas):
                if mol.bas_atom(ib) != ia or not shell_mask[ib]:
                    continue
                l = int(mol.bas_angular(ib))
                ncart_l = (l + 1) * (l + 2) // 2
                ir = int(self.shell_ir[ib])
                shells.append((l, ir, iorb, 0))
                for k in range(ncart_l):
                    cart_ids.append(int(plan.radial_cart0[ir]) + k)
                iorb += ncart_l
                rcut = max(rcut, shell_rcut_bohr(mol, ib))
            nsh = len(shells) - i0sh
            norb = iorb
            pos = self.atom_coords[ia]
            atom_recs.append(((pos[0], pos[1], pos[2], rcut), i0orb, norb, i0sh, nsh))
        atoms_np = np.zeros(mol.natm, dtype=ATOM_DTYPE)
        for ia, rec in enumerate(atom_recs):
            atoms_np[ia]['pos_rcut'] = rec[0]
            atoms_np[ia]['i0orb'] = rec[1]
            atoms_np[ia]['norb'] = rec[2]
            atoms_np[ia]['i0sh'] = rec[3]
            atoms_np[ia]['nsh'] = rec[4]
        shells_np = np.zeros(max(len(shells), 1), dtype=SHELL_DTYPE)
        for i, s in enumerate(shells):
            shells_np[i]['l'], shells_np[i]['ir'], shells_np[i]['iorb'] = s[0], s[1], s[2]
        cart_ids = np.asarray(cart_ids, dtype=np.int32)
        return atoms_np, shells_np, cart_ids

    def _pack_cross(self, mask_r, mask_s):
        mol = self.mol
        plan = self.plan
        shells = []
        cart_r, cart_s = [], []
        atoms = np.zeros(mol.natm, dtype=ATOM2_DTYPE)
        for ia in range(mol.natm):
            pos = self.atom_coords[ia]
            rcut = 0.0
            # rank r
            i0sh_r = len(shells)
            i0orb_r = len(cart_r)
            iorb = 0
            for ib in range(mol.nbas):
                if mol.bas_atom(ib) != ia or not mask_r[ib]:
                    continue
                l = int(mol.bas_angular(ib))
                ncart_l = (l + 1) * (l + 2) // 2
                ir = int(self.shell_ir[ib])
                shells.append((l, ir, iorb, 0))
                for k in range(ncart_l):
                    cart_r.append(int(plan.radial_cart0[ir]) + k)
                iorb += ncart_l
                rcut = max(rcut, shell_rcut_bohr(mol, ib))
            nsh_r, norb_r = len(shells) - i0sh_r, iorb
            # rank s
            i0sh_s = len(shells)
            i0orb_s = len(cart_s)
            iorb = 0
            for ib in range(mol.nbas):
                if mol.bas_atom(ib) != ia or not mask_s[ib]:
                    continue
                l = int(mol.bas_angular(ib))
                ncart_l = (l + 1) * (l + 2) // 2
                ir = int(self.shell_ir[ib])
                shells.append((l, ir, iorb, 0))
                for k in range(ncart_l):
                    cart_s.append(int(plan.radial_cart0[ir]) + k)
                iorb += ncart_l
                rcut = max(rcut, shell_rcut_bohr(mol, ib))
            nsh_s, norb_s = len(shells) - i0sh_s, iorb
            atoms[ia]['pos_rcut'] = (pos[0], pos[1], pos[2], rcut)
            atoms[ia]['i0orb_r'], atoms[ia]['norb_r'] = i0orb_r, norb_r
            atoms[ia]['i0sh_r'], atoms[ia]['nsh_r'] = i0sh_r, nsh_r
            atoms[ia]['i0orb_s'], atoms[ia]['norb_s'] = i0orb_s, norb_s
            atoms[ia]['i0sh_s'], atoms[ia]['nsh_s'] = i0sh_s, nsh_s
        shells_np = np.zeros(max(len(shells), 1), dtype=SHELL_DTYPE)
        for i, s in enumerate(shells):
            shells_np[i]['l'], shells_np[i]['ir'], shells_np[i]['iorb'] = s[0], s[1], s[2]
        return atoms, shells_np, np.asarray(cart_r, dtype=np.int32), np.asarray(cart_s, dtype=np.int32)

    def _launch_same(self, prg, dm_cart, atoms_np, shells_np, cart_ids, grid_spec, accumulate, out_buf):
        mf = cl.mem_flags
        ncart = len(cart_ids)
        if ncart == 0:
            return {'tasks_s': 0.0, 'h2d_s': 0.0, 'kernel_s': 0.0, 'n_tasks': 0}
        dm_sub = np.ascontiguousarray(dm_cart[np.ix_(cart_ids, cart_ids)], dtype=np.float32)
        t0 = time.perf_counter()
        tasks_np, task_atoms = build_tasks_gpu(
            self.ctx, self.queue, prg, atoms_np, grid_spec, nloc=self.nloc)
        t_tasks = time.perf_counter() - t0
        if len(tasks_np) == 0:
            return {'tasks_s': t_tasks, 'h2d_s': 0.0, 'kernel_s': 0.0, 'n_tasks': 0}
        nMaxAtom = task_atoms.shape[1]
        t0 = time.perf_counter()
        buf_grid = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self._grid_np(grid_spec))
        buf_atoms = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=atoms_np)
        buf_tasks = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=tasks_np)
        buf_ta = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=task_atoms)
        buf_sh = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=shells_np)
        buf_dm = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dm_sub)
        t_h2d = time.perf_counter() - t0
        t0 = time.perf_counter()
        prg.project_density_gto(
            self.queue, (len(tasks_np) * self.nloc,), (self.nloc,),
            buf_grid, np.int32(len(tasks_np)), buf_tasks, buf_atoms, buf_ta, buf_sh,
            buf_dm, np.int32(ncart), self.buf_rad,
            np.int32(self.plan.nrad), np.float32(self.plan.r0), np.float32(self.plan.du),
            np.int32(nMaxAtom), out_buf, np.int32(1 if accumulate else 0))
        self.queue.finish()
        t_ker = time.perf_counter() - t0
        return {'tasks_s': t_tasks, 'h2d_s': t_h2d, 'kernel_s': t_ker, 'n_tasks': len(tasks_np)}

    def _launch_cross(self, dm_cart, atoms2, shells_np, cart_r, cart_s, grid_spec, out_buf):
        mf = cl.mem_flags
        nr, ns = len(cart_r), len(cart_s)
        if nr == 0 or ns == 0:
            return {'tasks_s': 0.0, 'h2d_s': 0.0, 'kernel_s': 0.0, 'n_tasks': 0}
        dm_rs = np.ascontiguousarray(dm_cart[np.ix_(cart_r, cart_s)], dtype=np.float32)
        t0 = time.perf_counter()
        tasks_np, task_atoms = build_tasks_gpu(
            self.ctx, self.queue, self._prg_split, atoms2, grid_spec, nloc=self.nloc)
        t_tasks = time.perf_counter() - t0
        if len(tasks_np) == 0:
            return {'tasks_s': t_tasks, 'h2d_s': 0.0, 'kernel_s': 0.0, 'n_tasks': 0}
        nMaxAtom = task_atoms.shape[1]
        t0 = time.perf_counter()
        buf_grid = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self._grid_np(grid_spec))
        buf_atoms = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=atoms2)
        buf_tasks = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=tasks_np)
        buf_ta = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=task_atoms)
        buf_sh = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=shells_np)
        buf_dm = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dm_rs)
        t_h2d = time.perf_counter() - t0
        t0 = time.perf_counter()
        self._prg_split.project_density_gto_cross(
            self.queue, (len(tasks_np) * self.nloc,), (self.nloc,),
            buf_grid, np.int32(len(tasks_np)), buf_tasks, buf_atoms, buf_ta, buf_sh,
            buf_dm, np.int32(nr), np.int32(ns), self.buf_rad,
            np.int32(self.plan.nrad), np.float32(self.plan.r0), np.float32(self.plan.du),
            np.int32(nMaxAtom), out_buf)
        self.queue.finish()
        t_ker = time.perf_counter() - t0
        return {'tasks_s': t_tasks, 'h2d_s': t_h2d, 'kernel_s': t_ker, 'n_tasks': len(tasks_np)}

    def project_multizeta(self, dm_sph, grid_spec):
        dm_cart = dm_sph_to_cart(self.mol, dm_sph)
        mask = np.ones(self.mol.nbas, dtype=bool)
        atoms_np, shells_np, cart_ids = self._pack_pass(mask)
        nx, ny, nz = [int(x) for x in grid_spec['ngrid'][:3]]
        out = np.zeros(nx * ny * nz, dtype=np.float32)
        mf = cl.mem_flags
        buf_out = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out)
        st = self._launch_same(self._prg_multi, dm_cart, atoms_np, shells_np, cart_ids, grid_spec, False, buf_out)
        cl.enqueue_copy(self.queue, out, buf_out).wait()
        max_ao = max(int(a['norb']) for a in atoms_np) if len(atoms_np) else 0
        info = {
            'mode': 'multizeta', 'max_ao_atom': max_ao, 'ncart': len(cart_ids),
            'tasks_s': st['tasks_s'], 'h2d_s': st['h2d_s'], 'kernel_s': st['kernel_s'],
            'time_s': st['tasks_s'] + st['h2d_s'] + st['kernel_s'], 'n_tasks': st['n_tasks'],
        }
        return out.reshape(nx, ny, nz), info

    def project_split_zeta(self, dm_sph, grid_spec, skip_empty_h=True):
        '''Same-rank passes (MAX_AO=16) + cross-rank passes; accumulate into ρ.'''
        dm_cart = dm_sph_to_cart(self.mol, dm_sph)
        ranks = sorted(set(int(r) for r in self.zeta_rank))
        nx, ny, nz = [int(x) for x in grid_spec['ngrid'][:3]]
        out = np.zeros(nx * ny * nz, dtype=np.float32)
        mf = cl.mem_flags
        buf_out = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out)
        t_tasks = t_h2d = t_ker = 0.0
        pass_info = []
        for r in ranks:
            mask = self.zeta_rank == r
            atoms_np, shells_np, cart_ids = self._pack_pass(mask)
            if len(cart_ids) == 0:
                continue
            max_ao = max(int(a['norb']) for a in atoms_np)
            st = self._launch_same(self._prg_split, dm_cart, atoms_np, shells_np, cart_ids,
                                   grid_spec, True, buf_out)
            t_tasks += st['tasks_s']; t_h2d += st['h2d_s']; t_ker += st['kernel_s']
            pass_info.append({'type': 'same', 'rank': r, 'ncart': len(cart_ids), 'max_ao': max_ao, **st})
        for i, r in enumerate(ranks):
            for s in ranks[i + 1:]:
                atoms2, shells_np, cart_r, cart_s = self._pack_cross(self.zeta_rank == r, self.zeta_rank == s)
                if len(cart_r) == 0 or len(cart_s) == 0:
                    continue
                st = self._launch_cross(dm_cart, atoms2, shells_np, cart_r, cart_s, grid_spec, buf_out)
                t_tasks += st['tasks_s']; t_h2d += st['h2d_s']; t_ker += st['kernel_s']
                pass_info.append({'type': 'cross', 'ranks': (r, s),
                                  'ncart_r': len(cart_r), 'ncart_s': len(cart_s), **st})
        cl.enqueue_copy(self.queue, out, buf_out).wait()
        return out.reshape(nx, ny, nz), {
            'mode': 'split_zeta', 'passes': pass_info,
            'tasks_s': t_tasks, 'h2d_s': t_h2d, 'kernel_s': t_ker,
            'time_s': t_tasks + t_h2d + t_ker,
        }
