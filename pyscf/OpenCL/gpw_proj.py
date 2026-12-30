'''OpenCL 2-level uniform-grid GTO Block-GEMM projector (coarse smooth + fine tight residual).

Matches gpw_ref.py equations:
- Coarse grid (h_c): smooth shells (alpha <= alpha_cut), cached Phi_s, Verlet skin (r_skin=0.2 Bohr),
  per-tile dead-orbital pruning, scalar symmetric density GEMM, 64-bit int deterministic Vmat, 1st-deriv force.
- Fine grid (h_f = h_c/2): tight shells (alpha > alpha_cut) ONLY on active tight 8^3 blocks (~1-5% of fine grid),
  in-place drho_f addition into grid_chain.b_rho_f, exact cross+diag Vmat into same 64-bit int vmat, 1st-deriv force.
'''
from pathlib import Path
import numpy as np
import pyopencl as cl
from scipy.sparse import csr_matrix

from pyscf import gto
from pyscf.gto.mole import cart2sph
from pyscf.OpenCL import get_ctx, get_queue, init_device, round_up
from pyscf.OpenCL.box_gemm import SP_CART_FACTOR, LOG2E
from pyscf.OpenCL.grid_screen import shell_rcut_bohr
from pyscf.OpenCL.gpw_ref import split_mol

GRID_SPEC_DTYPE = np.dtype([('origin', 'f4', 4), ('ngrid', 'i4', 4)])
ATOM_DATA_DTYPE = np.dtype([
    ('pos_rcut', 'f4', 4), ('frac', 'f4', 4), ('cell', 'i4', 4),
    ('sh0', 'i4'), ('nsh', 'i4'), ('i0orb', 'i4'), ('norb', 'i4'),
])
SHELL_DATA_DTYPE = np.dtype([('p0', 'i4'), ('p1', 'i4'), ('l', 'i4'), ('rcut2', 'f4')])
BLOCK_TASK_DTYPE = np.dtype([
    ('x', 'i4'), ('y', 'i4'), ('z', 'i4'), ('w', 'i4'),
    ('na', 'i4'), ('orb_offset', 'i4'), ('n_orbs', 'i4'), ('gorb_offset', 'i4'),
])
GEMM_TILE_DTYPE = np.dtype([('block_idx', 'i4'), ('m0', 'i4'), ('n0', 'i4'), ('pad', 'i4')])

_PROJ_PRG = {}


def _get_proj_prg(ctx, max_block_orbs=512, fast_exp=True):
    key = (ctx.int_ptr, int(max_block_orbs), bool(fast_exp))
    if key not in _PROJ_PRG:
        src = Path(__file__).with_name('gpw_proj.cl').read_text()
        opts = [f'-DMAX_BLOCK_ORBS={max_block_orbs}', '-DMAX_TASK_ATOMS=64', f'-DGTO_FAST_EXP={int(fast_exp)}']
        _PROJ_PRG[key] = cl.Program(ctx, src).build(options=opts)
    return _PROJ_PRG[key]


def _build_sparse_c2s(mol):
    '''Sparse CSR matrix c2s (ncart, nao): phi_sph = c2s^T phi_cart, dm_cart = c2s @ dm_sph @ c2s.T.'''
    rows, cols, vals = [], [], []
    c0, s0 = 0, 0
    for ib in range(mol.nbas):
        l = int(mol.bas_angular(ib))
        nctr = int(mol.bas_nctr(ib))
        nc = (l + 1) * (l + 2) // 2
        T = np.eye(nc) if mol.cart else cart2sph(l, normalized='sp')
        nf = T.shape[1]
        ri, ci = np.nonzero(T)
        for ic in range(nctr):
            rows.append(c0 + ri)
            cols.append(s0 + ci)
            vals.append(T[ri, ci])
            c0 += nc
            s0 += nf
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(c0, s0))


def _extract_gto_part(mol_part, eps=1e-7, margin_bohr=0.25):
    '''Extract per-atom shells, primitives, cutoffs, and global Cartesian AO offsets for mol_s or mol_t.
    Atoms/shells whose primitives are all zero in mol_part are skipped cleanly, while keeping exact global
    Cartesian AO indices (matching the full mol ordering!).'''
    r_probe = np.linspace(0.0, 25.0, 2501, dtype=np.float64)
    r2_probe = r_probe * r_probe

    # First map each (ib, ic) to its global Cartesian AO offset in mol
    cart_loc = []
    ao = 0
    for ib in range(mol_part.nbas):
        l = int(mol_part.bas_angular(ib))
        nc = (l + 1) * (l + 2) // 2
        for ic in range(mol_part.bas_nctr(ib)):
            cart_loc.append((ib, ic, ao, nc, l, int(mol_part.bas_atom(ib))))
            ao += nc
    ncart = ao

    # Group nonzero shells by atom
    atom_shells = [[] for _ in range(mol_part.natm)]
    prim_rows = []
    prim_map = {}
    orb_shell = np.zeros(ncart, dtype=np.int32)
    for ib, ic, ao0, nc, l, ia in cart_loc:
        if l > 3:
            raise NotImplementedError(f'GPW projector supports l<=3; got l={l}')
        for k in range(nc):
            orb_shell[ao0 + k] = k + 256 * nc
        expn = np.asarray(mol_part.bas_exp(ib), dtype=np.float64)
        c_col = np.asarray(mol_part._libcint_ctr_coeff(ib), dtype=np.float64)[:, ic] * SP_CART_FACTOR.get(l, 1.0)
        nz = np.abs(c_col) > 0.0
        if not np.any(nz):
            continue
        e_nz, c_nz = expn[nz], c_col[nz]
        key = (l, e_nz.tobytes(), c_nz.tobytes())
        if key not in prim_map:
            p0 = len(prim_rows)
            for a, ck in zip(e_nz, c_nz):
                prim_rows.append((np.float32(-a * LOG2E), np.float32(ck), np.float32(-2.0 * a * ck), np.float32(0.0)))
            p1 = len(prim_rows)
            rad = (r_probe**l) * (np.exp(-r2_probe[:, None] * e_nz[None, :]) @ c_nz)
            rs = shell_rcut_bohr(rad, r_probe, eps=eps)
            rc = rs + (margin_bohr * np.sqrt(float(l + 1)) if l > 0 else margin_bohr) if rs > 0 else 0.0
            prim_map[key] = (p0, p1, rc)
        p0, p1, rc = prim_map[key]
        if rc > 0.0:
            atom_shells[ia].append((p0, p1, l, rc, ao0, nc))

    shells_list = []
    atom_meta = []  # (sh0, nsh, rcut, gorb_list)
    for ia in range(mol_part.natm):
        sh0 = len(shells_list)
        gorbs = []
        rc_max = 0.0
        for p0, p1, l, rc, ao0, nc in atom_shells[ia]:
            shells_list.append((p0, p1, l, np.float32(rc * rc)))
            gorbs.extend(range(ao0, ao0 + nc))
            if rc > rc_max:
                rc_max = rc
        atom_meta.append((sh0, len(atom_shells[ia]), rc_max, np.asarray(gorbs, dtype=np.int32)))

    shells_np = np.array(shells_list, dtype=SHELL_DATA_DTYPE) if shells_list else np.zeros(1, dtype=SHELL_DATA_DTYPE)
    prims_np = np.array(prim_rows, dtype=np.float32).reshape(-1, 4) if prim_rows else np.zeros((1, 4), dtype=np.float32)
    return {
        'ncart': ncart,
        'shells': shells_np,
        'prims': prims_np,
        'atom_meta': atom_meta,
        'orb_shell': orb_shell,
    }


def _make_atom_data(coords, atom_meta, origin, h):
    natm = len(coords)
    out = np.zeros(natm, dtype=ATOM_DATA_DTYPE)
    g_av = (coords - origin[None, :]) / h
    cell = np.rint(g_av)
    frac = g_av - cell
    for ia, (sh0, nsh, rcut, gorbs) in enumerate(atom_meta):
        out['pos_rcut'][ia, :3] = coords[ia]
        out['pos_rcut'][ia, 3] = rcut
        out['cell'][ia, :3] = cell[ia]
        out['frac'][ia, :3] = frac[ia]
        out['sh0'][ia] = sh0
        out['nsh'][ia] = nsh
        out['i0orb'][ia] = int(gorbs[0]) if len(gorbs) else 0
        out['norb'][ia] = len(gorbs)
    return out


class GPWProjectorGPU:
    '''2-level uniform-grid GTO Block-GEMM projector (coarse smooth + fine tight residual).'''

    def __init__(self, mol, Nc, origin_c, hc, alpha_cut=1.3, r_skin=0.2, eps_smooth=1e-6, eps_tight=1e-6, max_workspace_mb=512.0, max_block_orbs=512):
        init_device(quiet=True)
        self.ctx = ctx = get_ctx()
        self.queue = q = get_queue()
        self.mol = mol
        self.Nc = tuple(int(n) for n in Nc)
        self.Nf = tuple(2 * n + 1 for n in self.Nc)
        self.hc = float(hc)
        self.hf = 0.5 * self.hc
        self.origin_c = np.asarray(origin_c, dtype=np.float64)
        self.origin_f = self.origin_c - self.hf
        self.alpha_cut = float(alpha_cut)
        self.r_skin = float(r_skin)
        self.max_workspace_mb = float(max_workspace_mb)
        self.max_block_orbs = int(max_block_orbs)

        self.c2s = _build_sparse_c2s(mol)
        self.nao = mol.nao
        self.ncart = self.c2s.shape[0]
        self.mol_s, self.mol_t = split_mol(mol, alpha_cut=alpha_cut)
        self.info_s = _extract_gto_part(self.mol_s, eps=eps_smooth, margin_bohr=0.25)
        self.info_t = _extract_gto_part(self.mol_t, eps=eps_tight, margin_bohr=0.25)

        self.prg = _get_proj_prg(ctx, max_block_orbs=max_block_orbs)
        self.knl = {name: cl.Kernel(self.prg, name) for name in (
            'build_block_tasks_gather', 'gpw_eval_ao', 'gpw_row_masks', 'gpw_compact_rows',
            'gpw_density_gemm', 'gpw_vmat_fused_wv', 'gpw_mirror',
            'gpw_tight_density_add', 'gpw_tight_vmat_tiled', 'gpw_pot_force',
        )}
        mf = cl.mem_flags
        ro = lambda a: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))
        self.b_sh_s = ro(self.info_s['shells'])
        self.b_pr_s = ro(self.info_s['prims'])
        self.b_sh_t = ro(self.info_t['shells'])
        self.b_pr_t = ro(self.info_t['prims'])
        self.b_orb_shell = ro(self.info_s['orb_shell'])

        gs_c = np.zeros(1, dtype=GRID_SPEC_DTYPE)
        gs_c['origin'][0, :3], gs_c['origin'][0, 3], gs_c['ngrid'][0, :3] = self.origin_c, self.hc, self.Nc
        gs_f = np.zeros(1, dtype=GRID_SPEC_DTYPE)
        gs_f['origin'][0, :3], gs_f['origin'][0, 3], gs_f['ngrid'][0, :3] = self.origin_f, self.hf, self.Nf
        self.b_gs_c, self.b_gs_f = ro(gs_c), ro(gs_f)

        self._bufs = {}
        self._bufs['dm'] = cl.Buffer(ctx, mf.READ_ONLY, max(self.ncart * self.ncart * 4, 16))
        self._bufs['vmat_i64'] = cl.Buffer(ctx, mf.READ_WRITE, max(self.ncart * self.ncart * 8, 16))
        self._bufs['vmat_f32'] = cl.Buffer(ctx, mf.WRITE_ONLY, max(self.ncart * self.ncart * 4, 16))
        self._bufs['rho_c'] = cl.Buffer(ctx, mf.READ_WRITE, max(int(np.prod(self.Nc)) * 4, 16))
        self.vmat_cart_host = np.empty((self.ncart, self.ncart), dtype=np.float32)

        self._build_pos = None
        self._cur_pos = None
        self._phi_cached = False
        self._X_dm = None
        self.stats = {'skin_hits': 0, 'skin_rebuilds': 0, 'phi_evals': 0}
        self.set_positions(mol.atom_coords(), force_rebuild=True)

    def _ensure_buf(self, name, nbytes, flags=cl.mem_flags.READ_WRITE):
        nbytes = max(int(nbytes), 16)
        b = self._bufs.get(name)
        if b is None or b.size < nbytes:
            if b is not None:
                b.release()
            b = cl.Buffer(self.ctx, flags, size=nbytes)
            self._bufs[name] = b
        return b

    def _gather_blocks(self, b_gs, b_atoms, N, natm, nMaxAtom=64):
        nbx, nby, nbz = (N[0] + 7) // 8, (N[1] + 7) // 8, (N[2] + 7) // 8
        ntot = nbx * nby * nbz
        b_cnt = self._ensure_buf('_tmp_cnt', ntot * 4)
        b_atm = self._ensure_buf('_tmp_atm', ntot * nMaxAtom * 4)
        self.knl['build_block_tasks_gather'](
            self.queue, (round_up(ntot, 64),), (64,),
            b_gs, np.int32(natm), b_atoms, np.int32(nbx), np.int32(nby), np.int32(nbz),
            np.int32(nMaxAtom), np.float32(self.r_skin), b_cnt, b_atm)
        cnt = np.empty(ntot, dtype=np.int32)
        atm = np.empty((ntot, nMaxAtom), dtype=np.int32)
        cl.enqueue_copy(self.queue, cnt, b_cnt, is_blocking=False)
        cl.enqueue_copy(self.queue, atm, b_atm)
        return nbx, nby, nbz, cnt, atm

    def set_positions(self, coords, force_rebuild=False):
        '''Update atom positions; reuse block task lists if within Verlet skin r_skin.'''
        coords = np.asarray(coords, dtype=np.float64)
        natm = len(coords)
        ad_c = _make_atom_data(coords, self.info_s['atom_meta'], self.origin_c, self.hc)
        ad_ft = _make_atom_data(coords, self.info_t['atom_meta'], self.origin_f, self.hf)
        ad_fs = _make_atom_data(coords, self.info_s['atom_meta'], self.origin_f, self.hf)

        b_ad_c = self._ensure_buf('atoms_c', ad_c.nbytes, cl.mem_flags.READ_ONLY)
        b_ad_ft = self._ensure_buf('atoms_ft', ad_ft.nbytes, cl.mem_flags.READ_ONLY)
        b_ad_fs = self._ensure_buf('atoms_fs', ad_fs.nbytes, cl.mem_flags.READ_ONLY)
        cl.enqueue_copy(self.queue, b_ad_c, ad_c, is_blocking=False)
        cl.enqueue_copy(self.queue, b_ad_ft, ad_ft, is_blocking=False)
        cl.enqueue_copy(self.queue, b_ad_fs, ad_fs)

        self._cur_pos = coords.copy()
        self._phi_cached = False
        self._X_dm = None

        if not force_rebuild and self._build_pos is not None and self.r_skin > 0.0:
            max_disp = float(np.max(np.linalg.norm(coords - self._build_pos, axis=1)))
            if max_disp <= self.r_skin:
                self.stats['skin_hits'] += 1
                return

        self.stats['skin_rebuilds'] += 1
        self._build_pos = coords.copy()
        nMaxAtom = 64

        # 1. Build coarse smooth block tasks + batches + Vmat tiles
        nbx, nby, nbz, cnt_c, atm_c = self._gather_blocks(self.b_gs_c, b_ad_c, self.Nc, natm, nMaxAtom)
        act = np.flatnonzero(cnt_c > 0)
        n_tasks = len(act)
        tasks_c = np.zeros(max(n_tasks, 1), dtype=BLOCK_TASK_DTYPE)
        ta_c = np.zeros((max(n_tasks, 1), nMaxAtom), dtype=np.int32)
        gorb_chunks = []
        g_off = 0
        max_orbs_budget = max(int(self.max_workspace_mb * 1e6) // (512 * 4), self.max_block_orbs)
        batches = []
        cur_start, cur_orbs, cur_gstart = 0, 0, 0
        for it, b_idx in enumerate(act):
            bz = b_idx % nbz; t = b_idx // nbz; by = t % nby; bx = t // nby
            na = int(cnt_c[b_idx])
            alist = atm_c[b_idx, :na]
            ta_c[it, :na] = alist
            gorbs = np.concatenate([self.info_s['atom_meta'][ia][3] for ia in alist])
            norb = len(gorbs)
            if norb > self.max_block_orbs:
                raise RuntimeError(f'Coarse block has {norb} > max_block_orbs={self.max_block_orbs}')
            if cur_orbs > 0 and cur_orbs + norb > max_orbs_budget:
                batches.append({'start': cur_start, 'n': it - cur_start, 'orbs': cur_orbs, 'gorb_start': cur_gstart})
                cur_start, cur_orbs, cur_gstart = it, 0, g_off
            tasks_c[it] = (bx, by, bz, 0, na, cur_orbs, norb, g_off)
            cur_orbs += norb
            gorb_chunks.append(gorbs)
            g_off += norb
        if n_tasks > cur_start:
            batches.append({'start': cur_start, 'n': n_tasks - cur_start, 'orbs': cur_orbs, 'gorb_start': cur_gstart})
        gorb_c = np.concatenate(gorb_chunks) if gorb_chunks else np.zeros(1, dtype=np.int32)
        max_batch_orbs = max((b['orbs'] for b in batches), default=1)
        max_na_c = max((int(t['na']) for t in tasks_c[:n_tasks]), default=1)

        # Build symmetric upper-triangle 32x32 GEMM tiles per batch
        for b in batches:
            tlist = []
            for it in range(b['start'], b['start'] + b['n']):
                M = int(tasks_c[it]['n_orbs'])
                for m0 in range(0, M, 32):
                    for n0 in range(m0, M, 32):
                        tlist.append((it, m0, n0, 0))
            b['tiles'] = np.array(tlist, dtype=GEMM_TILE_DTYPE) if tlist else np.zeros(1, dtype=GEMM_TILE_DTYPE)
            b['n_tiles'] = len(tlist)

        self._coarse = {
            'n_tasks': n_tasks, 'batches': batches, 'max_batch_orbs': max_batch_orbs,
            'nMaxAtom': nMaxAtom, 'nF': max_na_c, 'tasks_host': tasks_c[:n_tasks], 'ta_host': ta_c[:n_tasks, :max_na_c],
            'f_mask': np.arange(max_na_c)[None, :] < tasks_c[:n_tasks]['na'][:, None],
        }
        self._coarse['f_atoms'] = self._coarse['ta_host'][self._coarse['f_mask']]
        cl.enqueue_copy(self.queue, self._ensure_buf('tasks_c', tasks_c.nbytes, cl.mem_flags.READ_ONLY), tasks_c, is_blocking=False)
        cl.enqueue_copy(self.queue, self._ensure_buf('ta_c', ta_c.nbytes, cl.mem_flags.READ_ONLY), ta_c, is_blocking=False)
        cl.enqueue_copy(self.queue, self._ensure_buf('gorb_c', gorb_c.nbytes, cl.mem_flags.READ_ONLY), gorb_c, is_blocking=False)
        self._ensure_buf('phi_c', max_batch_orbs * 512 * 4)
        self._ensure_buf('X_c', max_batch_orbs * 512 * 4)
        self._ensure_buf('row_mask_c', max_batch_orbs * 4)
        self._ensure_buf('rows_c', max_batch_orbs * 17 * 8)
        self._ensure_buf('n_rows_c', max(n_tasks, 1) * 17 * 4)
        self._ensure_buf('chunk_mask_c', max(n_tasks, 1) * 16 * 4)
        self._ensure_buf('out_F_c', max(n_tasks, 1) * max_na_c * 3 * 4)
        for bi, b in enumerate(batches):
            cl.enqueue_copy(self.queue, self._ensure_buf(f'tiles_c_{bi}', b['tiles'].nbytes, cl.mem_flags.READ_ONLY), b['tiles'], is_blocking=False)

        # 2. Build fine tight-shell block tasks (ONLY fine 8^3 blocks overlapping >=1 tight shell!)
        nbxf, nbyf, nbzf, cnt_ft, atm_ft = self._gather_blocks(self.b_gs_f, b_ad_ft, self.Nf, natm, nMaxAtom)
        act_f = np.flatnonzero(cnt_ft > 0)
        n_ft = len(act_f)
        if n_ft > 0:
            # Find overlapping smooth atoms ONLY on those same active tight fine blocks
            _, _, _, cnt_fs_all, atm_fs_all = self._gather_blocks(self.b_gs_f, b_ad_fs, self.Nf, natm, nMaxAtom)
            tasks_ft = np.zeros(n_ft, dtype=BLOCK_TASK_DTYPE)
            tasks_fs = np.zeros(n_ft, dtype=BLOCK_TASK_DTYPE)
            ta_ft = np.zeros((n_ft, nMaxAtom), dtype=np.int32)
            ta_fs = np.zeros((n_ft, nMaxAtom), dtype=np.int32)
            gt_chunks, gs_chunks = [], []
            ot, os_ = 0, 0
            for it, b_idx in enumerate(act_f):
                bz = b_idx % nbzf; t = b_idx // nbzf; by = t % nbyf; bx = t // nbyf
                nat = int(cnt_ft[b_idx]); alist_t = atm_ft[b_idx, :nat]
                nas = int(cnt_fs_all[b_idx]); alist_s = atm_fs_all[b_idx, :nas]
                ta_ft[it, :nat] = alist_t
                ta_fs[it, :nas] = alist_s
                gt_i = np.concatenate([self.info_t['atom_meta'][ia][3] for ia in alist_t])
                gs_i = np.concatenate([self.info_s['atom_meta'][ia][3] for ia in alist_s]) if nas else np.zeros(0, dtype=np.int32)
                if len(gt_i) > 128 or len(gs_i) > self.max_block_orbs:
                    raise RuntimeError(f'Fine block has ({len(gt_i)}, {len(gs_i)}) > (128, {self.max_block_orbs})')
                tasks_ft[it] = (bx, by, bz, 0, nat, ot, len(gt_i), ot)
                tasks_fs[it] = (bx, by, bz, 0, nas, os_, len(gs_i), os_)
                gt_chunks.append(gt_i); gs_chunks.append(gs_i)
                ot += len(gt_i); os_ += len(gs_i)
            gorb_ft = np.concatenate(gt_chunks)
            gorb_fs = np.concatenate(gs_chunks) if os_ else np.zeros(1, dtype=np.int32)
            max_na_ft = int(tasks_ft['na'].max())
            max_na_fs = max(int(tasks_fs['na'].max()), 1)
            # Build 32x32 tiles for tight-tight (pad=0) and tight-smooth (pad=1)
            ft_tiles = []
            for it in range(n_ft):
                Mt, Ms = int(tasks_ft[it]['n_orbs']), int(tasks_fs[it]['n_orbs'])
                for m0 in range(0, Mt, 32):
                    for n0 in range(m0, Mt, 32):
                        ft_tiles.append((it, m0, n0, 0))
                    for n0 in range(0, Ms, 32):
                        ft_tiles.append((it, m0, n0, 1))
            ft_tiles_np = np.array(ft_tiles, dtype=GEMM_TILE_DTYPE) if ft_tiles else np.zeros(1, dtype=GEMM_TILE_DTYPE)
            f_mask_t = np.arange(max_na_ft)[None, :] < tasks_ft['na'][:, None]
            f_mask_s = np.arange(max_na_fs)[None, :] < tasks_fs['na'][:, None]
            self._fine = {
                'n_tasks': n_ft, 'orbs_t': ot, 'orbs_s': os_, 'nMaxAtom': nMaxAtom,
                'nF_t': max_na_ft, 'nF_s': max_na_fs, 'n_tiles': len(ft_tiles),
                'f_mask_t': f_mask_t, 'f_atoms_t': ta_ft[:, :max_na_ft][f_mask_t],
                'f_mask_s': f_mask_s, 'f_atoms_s': ta_fs[:, :max_na_fs][f_mask_s],
            }
            cl.enqueue_copy(self.queue, self._ensure_buf('tiles_ft', ft_tiles_np.nbytes, cl.mem_flags.READ_ONLY), ft_tiles_np, is_blocking=False)
            cl.enqueue_copy(self.queue, self._ensure_buf('tasks_ft', tasks_ft.nbytes, cl.mem_flags.READ_ONLY), tasks_ft, is_blocking=False)
            cl.enqueue_copy(self.queue, self._ensure_buf('ta_ft', ta_ft.nbytes, cl.mem_flags.READ_ONLY), ta_ft, is_blocking=False)
            cl.enqueue_copy(self.queue, self._ensure_buf('gorb_ft', gorb_ft.nbytes, cl.mem_flags.READ_ONLY), gorb_ft, is_blocking=False)
            cl.enqueue_copy(self.queue, self._ensure_buf('tasks_fs', tasks_fs.nbytes, cl.mem_flags.READ_ONLY), tasks_fs, is_blocking=False)
            cl.enqueue_copy(self.queue, self._ensure_buf('ta_fs', ta_fs.nbytes, cl.mem_flags.READ_ONLY), ta_fs, is_blocking=False)
            cl.enqueue_copy(self.queue, self._ensure_buf('gorb_fs', gorb_fs.nbytes, cl.mem_flags.READ_ONLY), gorb_fs, is_blocking=False)
            self._ensure_buf('phi_ft', ot * 512 * 4)
            self._ensure_buf('phi_fs', max(os_, 1) * 512 * 4)
            self._ensure_buf('row_mask_ft', ot * 4)
            self._ensure_buf('rows_ft', ot * 17 * 8)
            self._ensure_buf('n_rows_ft', n_ft * 17 * 4)
            self._ensure_buf('chunk_mask_ft', n_ft * 16 * 4)
            self._ensure_buf('row_mask_fs', max(os_, 1) * 4)
            self._ensure_buf('rows_fs', max(os_, 1) * 17 * 8)
            self._ensure_buf('n_rows_fs', n_ft * 17 * 4)
            self._ensure_buf('chunk_mask_fs', n_ft * 16 * 4)
            self._ensure_buf('X_ft', ot * 512 * 4)
            self._ensure_buf('X_fs', max(os_, 1) * 512 * 4)
            self._ensure_buf('out_F_ft', n_ft * max_na_ft * 3 * 4)
            self._ensure_buf('out_F_fs', n_ft * max_na_fs * 3 * 4)
        else:
            self._fine = {'n_tasks': 0, 'orbs_t': 0, 'orbs_s': 0}
        self.queue.finish()

    def _eval_coarse_batch(self, bi):
        b = self._coarse['batches'][bi]
        if len(self._coarse['batches']) == 1 and self._phi_cached:
            return
        self.stats['phi_evals'] += 1
        self.knl['gpw_eval_ao'](
            self.queue, (b['n'] * 128,), (128,),
            self.b_gs_c, self._bufs['atoms_c'], self.b_sh_s, self.b_pr_s,
            self._bufs['tasks_c'], self._bufs['ta_c'], np.int32(self._coarse['nMaxAtom']),
            np.int32(b['start']), np.int32(b['n']), self._bufs['phi_c'])
        self.knl['gpw_row_masks'](
            self.queue, (round_up(b['orbs'], 64),), (64,),
            self._bufs['phi_c'], self._bufs['gorb_c'], self.b_orb_shell,
            np.int32(b['gorb_start']), np.int32(b['orbs']), self._bufs['row_mask_c'])
        self.knl['gpw_compact_rows'](
            self.queue, (17, b['n']), None,
            self._bufs['tasks_c'], self._bufs['gorb_c'], self._bufs['row_mask_c'],
            np.int32(b['start']), self._bufs['rows_c'], self._bufs['n_rows_c'], self._bufs['chunk_mask_c'])

    def _eval_fine_phi(self):
        if self._fine['n_tasks'] == 0 or self._phi_cached:
            return
        nf = self._fine['n_tasks']
        ot, os_ = self._fine['orbs_t'], self._fine['orbs_s']
        self.knl['gpw_eval_ao'](
            self.queue, (nf * 128,), (128,),
            self.b_gs_f, self._bufs['atoms_ft'], self.b_sh_t, self.b_pr_t,
            self._bufs['tasks_ft'], self._bufs['ta_ft'], np.int32(self._fine['nMaxAtom']),
            np.int32(0), np.int32(nf), self._bufs['phi_ft'])
        self.knl['gpw_row_masks'](
            self.queue, (round_up(ot, 64),), (64,),
            self._bufs['phi_ft'], self._bufs['gorb_ft'], self.b_orb_shell,
            np.int32(0), np.int32(ot), self._bufs['row_mask_ft'])
        self.knl['gpw_compact_rows'](
            self.queue, (17, nf), None,
            self._bufs['tasks_ft'], self._bufs['gorb_ft'], self._bufs['row_mask_ft'],
            np.int32(0), self._bufs['rows_ft'], self._bufs['n_rows_ft'], self._bufs['chunk_mask_ft'])
        self.knl['gpw_eval_ao'](
            self.queue, (nf * 128,), (128,),
            self.b_gs_f, self._bufs['atoms_fs'], self.b_sh_s, self.b_pr_s,
            self._bufs['tasks_fs'], self._bufs['ta_fs'], np.int32(self._fine['nMaxAtom']),
            np.int32(0), np.int32(nf), self._bufs['phi_fs'])
        if os_ > 0:
            self.knl['gpw_row_masks'](
                self.queue, (round_up(os_, 64),), (64,),
                self._bufs['phi_fs'], self._bufs['gorb_fs'], self.b_orb_shell,
                np.int32(0), np.int32(os_), self._bufs['row_mask_fs'])
            self.knl['gpw_compact_rows'](
                self.queue, (17, nf), None,
                self._bufs['tasks_fs'], self._bufs['gorb_fs'], self._bufs['row_mask_fs'],
                np.int32(0), self._bufs['rows_fs'], self._bufs['n_rows_fs'], self._bufs['chunk_mask_fs'])
        else:
            cl.enqueue_fill_buffer(self.queue, self._bufs['n_rows_fs'], np.int32(0), 0, nf * 17 * 4)

    def _upload_dm(self, dm_sph):
        # dm_cart = c2s @ dm_sph @ c2s.T (sparse, <0.1 ms)
        dm_cart = (self.c2s @ (self.c2s @ dm_sph).T).T.astype(np.float32)
        cl.enqueue_copy(self.queue, self._bufs['dm'], np.ascontiguousarray(dm_cart))
        return dm_sph

    def project_density(self, dm_sph, grid_chain, write_X=False):
        '''Project dm_sph onto coarse grid -> interpolate -> add fine tight residual into grid_chain.b_rho_f.'''
        self._upload_dm(dm_sph)
        cl.enqueue_fill_buffer(self.queue, self._bufs['rho_c'], np.float32(0.0), 0, self._bufs['rho_c'].size)
        single = len(self._coarse['batches']) == 1
        for bi, b in enumerate(self._coarse['batches']):
            self._eval_coarse_batch(bi)
            if write_X:
                cl.enqueue_fill_buffer(self.queue, self._bufs['X_c'], np.float32(0.0), 0, b['orbs'] * 512 * 4)
            self.knl['gpw_density_gemm'](
                self.queue, (b['n'] * 16 * 128,), (128,),
                self.b_gs_c, self._bufs['tasks_c'], self._bufs['rows_c'], self._bufs['n_rows_c'],
                self._bufs['dm'], np.int32(self.ncart), self._bufs['phi_c'],
                np.int32(b['start']), np.int32(b['n']), np.int32(int(write_X)),
                self._bufs['X_c'], self._bufs['rho_c'])
        grid_chain.interpolate_coarse_f32(self._bufs['rho_c'])

        if self._fine['n_tasks'] > 0:
            self._eval_fine_phi()
            nf = self._fine['n_tasks']
            if write_X:
                cl.enqueue_fill_buffer(self.queue, self._bufs['X_ft'], np.float32(0.0), 0, self._fine['orbs_t'] * 512 * 4)
                if self._fine['orbs_s'] > 0:
                    cl.enqueue_fill_buffer(self.queue, self._bufs['X_fs'], np.float32(0.0), 0, self._fine['orbs_s'] * 512 * 4)
            self.knl['gpw_tight_density_add'](
                self.queue, (nf * 16 * 128,), (128,),
                self.b_gs_f, self._bufs['tasks_ft'], self._bufs['rows_ft'], self._bufs['n_rows_ft'],
                self._bufs['tasks_fs'], self._bufs['rows_fs'], self._bufs['n_rows_fs'],
                self._bufs['dm'], np.int32(self.ncart),
                self._bufs['phi_ft'], self._bufs['phi_fs'],
                np.int32(nf), np.int32(int(write_X)),
                self._bufs['X_ft'], self._bufs['X_fs'], grid_chain.b_rho_f)
        if single:
            self._phi_cached = True
        self._X_dm = dm_sph.copy() if (write_X and single) else None

    def assemble_vmat(self, grid_chain):
        '''Assemble V_grid (nao, nao) FP64 from grid_chain.b_wv_c and grid_chain.b_wv_f (reusing cached Phi!).'''
        cl.enqueue_fill_buffer(self.queue, self._bufs['vmat_i64'], np.int64(0), 0, self._bufs['vmat_i64'].size)
        for bi, b in enumerate(self._coarse['batches']):
            self._eval_coarse_batch(bi)
            if b['n_tiles'] > 0:
                self.knl['gpw_vmat_fused_wv'](
                    self.queue, (b['n_tiles'] * 64,), (64,),
                    self.b_gs_c, self._bufs['tasks_c'], self._bufs['rows_c'], self._bufs['n_rows_c'],
                    self._bufs['chunk_mask_c'], self._bufs[f'tiles_c_{bi}'], np.int32(b['n_tiles']),
                    grid_chain.b_wv_c, self._bufs['phi_c'], self._bufs['vmat_i64'], np.int32(self.ncart))
        if self._fine['n_tasks'] > 0 and self._fine['n_tiles'] > 0:
            self._eval_fine_phi()
            self.knl['gpw_tight_vmat_tiled'](
                self.queue, (self._fine['n_tiles'] * 64,), (64,),
                self.b_gs_f, self._bufs['tasks_ft'], self._bufs['rows_ft'], self._bufs['n_rows_ft'], self._bufs['chunk_mask_ft'],
                self._bufs['tasks_fs'], self._bufs['rows_fs'], self._bufs['n_rows_fs'], self._bufs['chunk_mask_fs'],
                self._bufs['tiles_ft'], np.int32(self._fine['n_tiles']),
                grid_chain.b_wv_f, self._bufs['phi_ft'], self._bufs['phi_fs'],
                self._bufs['vmat_i64'], np.int32(self.ncart))
        self.knl['gpw_mirror'](
            self.queue, (round_up(self.ncart, 16), round_up(self.ncart, 16)), (16, 16),
            self._bufs['vmat_i64'], self._bufs['vmat_f32'], np.int32(self.ncart))
        cl.enqueue_copy(self.queue, self.vmat_cart_host, self._bufs['vmat_f32'])
        V_cart = self.vmat_cart_host.astype(np.float64)
        V_sph = (self.c2s.T @ (self.c2s.T @ V_cart).T).T
        return 0.5 * (V_sph + V_sph.T)

    def _sum_block_forces(self, buf_name, n_tasks, nF, f_mask, f_atoms):
        out = np.empty((n_tasks, nF, 3), dtype=np.float32)
        cl.enqueue_copy(self.queue, out, self._bufs[buf_name])
        F = np.zeros((self.mol.natm, 3), dtype=np.float64)
        if len(f_atoms):
            np.add.at(F, f_atoms, out[f_mask])
        return F

    def compute_pot_force(self, dm_sph, grid_chain):
        '''1st-derivative-only grid potential force (natm, 3) FP64.'''
        F = np.zeros((self.mol.natm, 3), dtype=np.float64)
        single = len(self._coarse['batches']) == 1
        need_X = not (single and self._X_dm is not None and np.array_equal(dm_sph, self._X_dm))
        if need_X:
            self._upload_dm(dm_sph)
        # Coarse smooth force
        nF_c = self._coarse['nF']
        for bi, b in enumerate(self._coarse['batches']):
            if need_X or not single:
                self._eval_coarse_batch(bi)
                cl.enqueue_fill_buffer(self.queue, self._bufs['X_c'], np.float32(0.0), 0, b['orbs'] * 512 * 4)
                self.knl['gpw_density_gemm'](
                    self.queue, (b['n'] * 16 * 128,), (128,),
                    self.b_gs_c, self._bufs['tasks_c'], self._bufs['rows_c'], self._bufs['n_rows_c'],
                    self._bufs['dm'], np.int32(self.ncart), self._bufs['phi_c'],
                    np.int32(b['start']), np.int32(b['n']), np.int32(1),
                    self._bufs['X_c'], self._bufs['rho_c'])
            self.knl['gpw_pot_force'](
                self.queue, (b['n'] * 128,), (128,),
                self.b_gs_c, self._bufs['atoms_c'], self.b_sh_s, self.b_pr_s,
                self._bufs['tasks_c'], self._bufs['ta_c'], np.int32(self._coarse['nMaxAtom']),
                grid_chain.b_wv_c, np.int32(b['start']), np.int32(b['n']),
                self._bufs['X_c'], self._bufs['out_F_c'], np.int32(nF_c))
        if self._coarse['n_tasks'] > 0:
            F += self._sum_block_forces('out_F_c', self._coarse['n_tasks'], nF_c, self._coarse['f_mask'], self._coarse['f_atoms'])

        # Fine tight + smooth-cross force
        if self._fine['n_tasks'] > 0:
            nf = self._fine['n_tasks']
            if need_X:
                self._eval_fine_phi()
                cl.enqueue_fill_buffer(self.queue, self._bufs['X_ft'], np.float32(0.0), 0, self._fine['orbs_t'] * 512 * 4)
                if self._fine['orbs_s'] > 0:
                    cl.enqueue_fill_buffer(self.queue, self._bufs['X_fs'], np.float32(0.0), 0, self._fine['orbs_s'] * 512 * 4)
                # Recompute X_ft and X_fs without modifying grid_chain.b_rho_f (write to scratch b_tmp!)
                self.knl['gpw_tight_density_add'](
                    self.queue, (nf * 16 * 128,), (128,),
                    self.b_gs_f, self._bufs['tasks_ft'], self._bufs['rows_ft'], self._bufs['n_rows_ft'],
                    self._bufs['tasks_fs'], self._bufs['rows_fs'], self._bufs['n_rows_fs'],
                    self._bufs['dm'], np.int32(self.ncart),
                    self._bufs['phi_ft'], self._bufs['phi_fs'],
                    np.int32(nf), np.int32(1),
                    self._bufs['X_ft'], self._bufs['X_fs'], grid_chain.b_tmp)
            self.knl['gpw_pot_force'](
                self.queue, (nf * 128,), (128,),
                self.b_gs_f, self._bufs['atoms_ft'], self.b_sh_t, self.b_pr_t,
                self._bufs['tasks_ft'], self._bufs['ta_ft'], np.int32(self._fine['nMaxAtom']),
                grid_chain.b_wv_f, np.int32(0), np.int32(nf),
                self._bufs['X_ft'], self._bufs['out_F_ft'], np.int32(self._fine['nF_t']))
            self.knl['gpw_pot_force'](
                self.queue, (nf * 128,), (128,),
                self.b_gs_f, self._bufs['atoms_fs'], self.b_sh_s, self.b_pr_s,
                self._bufs['tasks_fs'], self._bufs['ta_fs'], np.int32(self._fine['nMaxAtom']),
                grid_chain.b_wv_f, np.int32(0), np.int32(nf),
                self._bufs['X_fs'], self._bufs['out_F_fs'], np.int32(self._fine['nF_s']))
            F += self._sum_block_forces('out_F_ft', nf, self._fine['nF_t'], self._fine['f_mask_t'], self._fine['f_atoms_t'])
            F += self._sum_block_forces('out_F_fs', nf, self._fine['nF_s'], self._fine['f_mask_s'], self._fine['f_atoms_s'])
        return F
