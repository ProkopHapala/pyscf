'''OpenCL fine-grid chain for GPW: 6th-order interp/restrict, smooth Gaussian rho_ion + force,
warm-started DST Poisson with remove_moment<=9, vacuum mask, FD6 GGA XC (PBE/PBE0, wB97 family, or libxc).'''
from math import pi
from pathlib import Path
import numpy as np
import pyopencl as cl

from pyscf import dft
from pyscf.OpenCL import get_ctx, get_queue, init_device, round_up
from pyscf.OpenCL.wb97 import PARAMS as WB97_PARAMS, func_id as wb97_func_id
from pyscf.OpenCL.gpw_ref import INTERP_C, LAPLACE3, _POLY_L, _Y, _G, _V, _L_OF

GROUP = (8, 8, 4)     # (z, y, x) work group for 3D stencils
GROUP_1D = (32, 8, 1) # work group for 1D interp/restrict
NSUM = 16384
NMOM = 256
TM, TK = 48, 12       # matches sine_transform.cl
XC_THRESHOLD = 1e-8

_SINE_PRG = {}
_GRID_PRG = {}


def _sine_tile(n):
    return min((64, 72, 80, 56, 48), key=lambda t: (-(-n // t) * t, -t))


def _make_sine_transform(ctx, A, B, sine_buf, n, ng):
    tj, M = _sine_tile(n), ng // n
    key = (ctx.int_ptr, tj)
    if key not in _SINE_PRG:
        src = Path(__file__).with_name('sine_transform.cl').read_text()
        _SINE_PRG[key] = cl.Program(ctx, src).build(options=[f'-DTJ={tj}'])
    k = cl.Kernel(_SINE_PRG[key], 'transform')
    args = (A, sine_buf, B, np.int32(M), np.int32(n), cl.LocalMemory(4 * TM * TK), cl.LocalMemory(4 * TM * TK), cl.LocalMemory(4 * tj * TK))
    k.set_args(*args)
    return k, (-(-n // tj) * tj // 4, -(-M // TM) * TM // 4), (tj // 4, TM // 4), args


def _xc_spec(xc_code):
    '''Return (xc_mode, build_opts, prefix_src) for gpw_grid.cl.
    xc_mode: 0 = PBE/PBE0 GPU, 1 = wB97 family FP64 GPU, 3 = B3LYP GPU, 2 = CPU libxc (arbitrary GGA).'''
    xc_u = xc_code.strip().upper().replace(' ', '')
    if xc_u in ('PBE', 'PBE,PBE'):
        return 0, ['-DXC_MODE=0', '-DEX_SCALE=1.0f'], ''
    if xc_u in ('PBE0', 'PBEH'):
        return 0, ['-DXC_MODE=0', '-DEX_SCALE=0.75f'], ''
    if xc_u in ('B3LYP', 'B3LYPG'):
        return 3, ['-DXC_MODE=3'], ''
    fid = wb97_func_id(xc_code)
    if fid is not None:
        cx, css, cab, om = WB97_PARAMS[fid]
        opts = ['-DXC_MODE=1', '-DSPIN=0', f'-DOMEGA={om!r}'] + [f'-D{n}=' + ','.join(repr(x) for x in c) for n, c in (('CX', cx), ('CSS', css), ('CAB', cab))]
        prefix = Path(__file__).with_name('wb97.cl').read_text() + '\n'
        return 1, opts, prefix
    return 2, ['-DXC_MODE=2'], ''


def _get_grid_prg(ctx, xc_code, fd_order=3):
    mode, opts, prefix = _xc_spec(xc_code)
    full_opts = tuple(opts + [f'-DFD_ORDER={fd_order}', '-DNN=3'])
    key = (ctx.int_ptr, mode, full_opts)
    if key not in _GRID_PRG:
        src = prefix + Path(__file__).with_name('gpw_grid.cl').read_text()
        _GRID_PRG[key] = cl.Program(ctx, src).build(options=list(full_opts))
    return _GRID_PRG[key], mode


class GPWGridChainGPU:
    '''GPU fine-grid chain: coarse rho_f32 -> interp -> (+tight) -> Poisson + FD6 GGA XC -> restrict -> wv_c/wv_f.'''

    def __init__(self, Nc, origin_c, hc, xc='PBE', r_ion=0.7, remove_moment=9, fd_order=3, charge=0.0):
        init_device(quiet=True)
        self.ctx = ctx = get_ctx()
        self.queue = q = get_queue()
        self.Nc = tuple(int(n) for n in Nc)
        self.Nf = tuple(2 * n + 1 for n in self.Nc)
        self.hc = float(hc)
        self.hf = 0.5 * self.hc
        self.dvc = self.hc**3
        self.dvf = self.hf**3
        self.origin_c = np.asarray(origin_c, dtype=np.float64)
        self.origin_f = self.origin_c - self.hf
        self.xc = xc
        self.r_ion = float(r_ion)
        self.remove_moment = int(remove_moment)
        self.fd_order = int(fd_order)
        self.charge = float(charge)

        self.ng_c = int(np.prod(self.Nc))
        self.ng_f = ng = int(np.prod(self.Nf))
        self.prg, self.xc_mode = _get_grid_prg(ctx, xc, fd_order=fd_order)
        mf = cl.mem_flags
        const = lambda x, t: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x, dtype=t))
        work = lambda n, size=8: cl.Buffer(ctx, mf.READ_WRITE, max(int(n) * size, 16))

        # Device buffers (all persistent across SCF & MD steps)
        self.b_rho_c = work(self.ng_c, 8)
        self.b_rho_f = work(ng, 8)
        self.b_rho_ion = work(ng, 8)
        self.b_rho_tot = work(ng, 8)
        self.b_phi = work(ng, 8)
        self.b_vbar = work(ng, 8)
        self.b_vt = work(ng, 8)
        self.b_vt_c = work(self.ng_c, 8)
        self.b_tmp = work(ng, 8)
        self.b_wv_c = work(self.ng_c, 4)
        self.b_wv_f = work(ng, 4)
        self.b_e = work(ng, 8)
        self.b_hv = work(ng, 16)
        self.b_f1 = work(ng, 4)
        self.b_f2 = work(ng, 4)
        self.b_esum = work(3 * NSUM, 8)
        self.esum_host = np.empty((NSUM, 3), dtype=np.float64)
        cl.enqueue_fill_buffer(q, self.b_phi, np.float64(0.0), 0, self.b_phi.size)
        cl.enqueue_fill_buffer(q, self.b_vbar, np.float64(0.0), 0, self.b_vbar.size)
        self._has_vbar = False
        self._phi_warm = False

        N4 = np.array([*self.Nf, 0], dtype=np.int32)
        ih4 = np.array([1.0 / self.hf, 1.0 / self.hf, 1.0 / self.hf, 0.0], dtype=np.float64)
        h4 = np.array([self.hf, self.hf, self.hf, 0.0], dtype=np.float64)
        orig4 = np.array([*self.origin_f, 0.0], dtype=np.float64)
        self.N4, self.ih4, self.h4, self.orig4 = N4, ih4, h4, orig4
        fine = tuple(self.Nf[::-1])
        i32, f64 = np.int32, np.float64

        def krn(name, size, *args, local=None):
            k = cl.Kernel(self.prg, name)
            k.set_args(*args)
            if local:
                size = tuple((n + m - 1) // m * m for n, m in zip(size, local))
            return k, size, local, args

        self._krn = krn
        line = lambda s, n: GROUP_1D if s > 1 else (1, n, 1) if n <= q.device.max_work_group_size else None
        c4 = np.array([INTERP_C[0], INTERP_C[1], INTERP_C[2], 0.0], dtype=np.float64)
        nc, nf = self.Nc, self.Nf
        P = lambda a, b, n, s, o: krn('interpolate1d', (s, 2 * n + 1, o), a, b, i32(n), i32(s), c4, local=line(s, 2 * n + 1))
        self.k_interp = [P(self.b_rho_c, self.b_tmp, nc[2], 1, nc[0] * nc[1]),
                         P(self.b_tmp, self.b_rho_tot, nc[1], nf[2], nc[0]),
                         P(self.b_rho_tot, self.b_rho_f, nc[0], nf[1] * nf[2], 1)]
        R = lambda b, a, n, s, o: krn('restrict1d', (s, n, o), b, a, i32(n), i32(s), c4, local=line(s, n))
        self.k_restrict = [R(self.b_vt, self.b_tmp, nc[0], nf[1] * nf[2], 1),
                           R(self.b_tmp, self.b_vt, nc[1], nf[2], nc[0]),
                           R(self.b_vt, self.b_vt_c, nc[2], 1, nc[0] * nc[1])]
        self.k_add_ion = krn('add_rho_ion', (round_up(ng, 64),), self.b_rho_f, self.b_rho_ion, self.b_rho_tot, i32(ng), local=(64,))
        self.k_wv_c = krn('f64_to_f32_scale', (round_up(self.ng_c, 64),), self.b_vt_c, self.b_wv_c, f64(self.dvc), i32(self.ng_c), local=(64,))
        self.k_wv_f = krn('f64_to_f32_scale', (round_up(ng, 64),), self.b_vt, self.b_wv_f, f64(self.dvf), i32(ng), local=(64,))
        self.k_c32_to_64 = cl.Kernel(self.prg, 'f32_to_f64')
        self.k_add32_to_64 = cl.Kernel(self.prg, 'add_f32_to_f64')

        # Vacuum block mask & XC kernels
        blocks = tuple((n + m - 1) // m for n, m in zip(fine, GROUP))
        self.mask_blocks = blocks
        self.b_mask = work(int(np.prod(blocks)), 1)
        self.b_margin = work(int(np.prod(blocks)), 1)
        self.k_mask = [krn('block_mask', blocks, self.b_rho_f, self.b_mask, N4, np.array([*GROUP[::-1], 0], i32), f64(XC_THRESHOLD)),
                       krn('block_margin', blocks, self.b_mask, self.b_margin)]
        self._mask_ok = False
        if self.xc_mode in (0, 1, 3):
            self.k_xc = krn('grid_xc', fine, self.b_rho_f, self.b_e, self.b_hv, N4, ih4, self.b_mask, local=GROUP)
        else:
            self.b_rho4 = work(ng, 16)
            self.rho4_host = np.empty((ng, 4), dtype=np.float32)
            self.hv_host = np.empty((ng, 4), dtype=np.float32)
            self.e_host = np.empty(ng, dtype=np.float64)
            self.k_grad = krn('grid_grad', fine, self.b_rho_f, self.b_rho4, N4, ih4, self.b_mask, local=GROUP)
        self.k_total = krn('total_potential', fine, self.b_hv, self.b_phi, self.b_vbar, self.b_vt, N4, ih4, self.b_margin, local=GROUP)
        self.k_energies = krn('energies', (NSUM,), self.b_e, self.b_phi, self.b_rho_f, self.b_rho_ion, self.b_vbar, self.b_esum, i32(ng))

        # Poisson stencil (nn=3), eigenvalues, and separable 1D sine transforms
        l_cs = -0.25 / pi * np.array(LAPLACE3) / self.hf**2
        stencil = const([3.0 * l_cs[0]] + [l_cs[k] for k in range(1, 4) for _ in range(3)], f64)
        lam_bufs, sine_bufs = [], []
        for n in self.Nf:
            j = np.arange(1, n + 1)
            t = pi * j / (n + 1)
            lam_bufs.append(const(l_cs[0] + sum(2.0 * l_cs[k] * np.cos(k * t) for k in range(1, 4)), np.float32))
            sine_bufs.append(const(np.sin(np.outer(t, j)), np.float32))
        self._sine_bufs = sine_bufs
        self.k_poisson = [
            krn('residual', fine, self.b_rho_tot, self.b_phi, self.b_f1, N4, stencil, local=GROUP),
            _make_sine_transform(ctx, self.b_f1, self.b_f2, sine_bufs[2], nf[2], ng),
            _make_sine_transform(ctx, self.b_f2, self.b_f1, sine_bufs[1], nf[1], ng),
            _make_sine_transform(ctx, self.b_f1, self.b_f2, sine_bufs[0], nf[0], ng),
            krn('divide', fine, self.b_f2, *lam_bufs, np.float32(8.0 / np.prod([n + 1.0 for n in nf]))),
            _make_sine_transform(ctx, self.b_f2, self.b_f1, sine_bufs[2], nf[2], ng),
            _make_sine_transform(ctx, self.b_f1, self.b_f2, sine_bufs[1], nf[1], ng),
            _make_sine_transform(ctx, self.b_f2, self.b_f1, sine_bufs[0], nf[0], ng),
            krn('add_float', (round_up(ng, 64),), self.b_f1, self.b_phi, i32(ng), local=(64,)),
        ]

        # Multipole removal (remove_moment <= 9) — FP32 radial arrays (~2x less memory, ~32x faster math)
        self.n_mom = max(self.remove_moment, 1) if (self.remove_moment > 0 or abs(self.charge) > 1e-6) else 0
        self.h4_f = np.array([self.hf, self.hf, self.hf, 0.0], dtype=np.float32)
        if self.n_mom > 0:
            lmax = int(_L_OF[self.n_mom - 1])
            L_min = min((n + 1) * self.hf for n in nf)
            a = 4.0 * 19.0 / (L_min * L_min)
            b_E, b_P0 = work(ng, 4), work(ng, 4)
            b_P1 = work(ng, 4) if lmax > 0 else b_P0
            b_P2 = work(ng, 4) if lmax > 1 else b_P0
            self._run(krn('fill_gauss', fine, b_E, b_P0, b_P1, b_P2, N4, h4, f64(a), i32(lmax), local=GROUP))
            self.gauss_L = (_G * a**(_L_OF + 1.5))[:, None] * _POLY_L
            self.pot_L = _V[:, None] * _POLY_L
            self.k_gauss_rho = krn('add_multipoles', fine, b_E, b_E, b_E, self.b_rho_tot, N4, self.h4_f, np.zeros(16, dtype=np.float32), i32(lmax), local=GROUP)
            self.k_gauss_phi = krn('add_multipoles', fine, b_P0, b_P1, b_P2, self.b_phi, N4, self.h4_f, np.zeros(16, dtype=np.float32), i32(lmax), local=GROUP)
            b_lines = work(3 * nf[0] * nf[1], 8)
            self.b_msum = work(10 * NMOM, 8)
            self.msum_host = np.empty((NMOM, 10), dtype=np.float64)
            self.k_moments = [krn('moment_lines', (round_up(nf[0] * nf[1], 64),), self.b_rho_tot, b_lines, N4, h4, local=(64,)),
                              krn('moment_sums', (NMOM,), b_lines, self.b_msum, N4, h4)]
            self.moment_LL = np.zeros((self.n_mom, self.n_mom))
            for L, unit in enumerate(np.eye(self.n_mom)):
                cl.enqueue_fill_buffer(q, self.b_rho_tot, f64(0.0), 0, self.b_rho_tot.size)
                self._add_multipoles(self.k_gauss_rho, self.gauss_L, unit)
                self.moment_LL[:, L] = self._moment_integrals()
        self.b_atoms = None
        self.b_vloc = None
        self.b_f_ion = None
        self._last_coords = None
        self._n_fsplit = 8

    def _run(self, *kernels):
        for k, size, local, _ in kernels:
            cl.enqueue_nd_range_kernel(self.queue, k, size, local)

    def _add_multipoles(self, krn_tuple, table, q_L):
        c = np.zeros(16, dtype=np.float32)
        c[:10] = (q_L @ table[:len(q_L)]).astype(np.float32)
        krn_tuple[0].set_arg(6, c)
        self._run(krn_tuple)

    def _moment_integrals(self):
        self._run(*self.k_moments)
        cl.enqueue_copy(self.queue, self.msum_host, self.b_msum)
        return (_Y[:, None] * _POLY_L)[:self.n_mom] @ self.msum_host.sum(axis=0) * self.dvf

    def set_atoms(self, coords, charges, vloc_params=None):
        '''Update smooth Gaussian rho_ion (and optional GTH short-range vbar) on fine grid (once per geometry).
        vloc_params: optional (natm, 8) float64 array of (rloc, C1, C2, C3, C4, 0, 0, 0).'''
        coords = np.asarray(coords, dtype=np.float64)
        natm = len(charges)
        atoms4 = np.empty((natm, 4), dtype=np.float64)
        atoms4[:, :3] = coords
        atoms4[:, 3] = charges
        mf = cl.mem_flags
        n_sp = self._n_fsplit
        if self.b_atoms is None or self.b_atoms.size < atoms4.nbytes:
            self.b_atoms = cl.Buffer(self.ctx, mf.READ_ONLY, max(atoms4.nbytes, 32))
            self.b_vloc = cl.Buffer(self.ctx, mf.READ_ONLY, max(natm * 8 * 8, 64))
            self.b_f_ion = cl.Buffer(self.ctx, mf.WRITE_ONLY, max(natm * n_sp * 3 * 8, 32))
        cl.enqueue_copy(self.queue, self.b_atoms, np.ascontiguousarray(atoms4))
        self.natm = natm
        alpha = 0.5 / self.r_ion**2
        pref = (alpha / pi)**1.5
        rcut = 6.5 * self.r_ion
        k_fill = self._krn('fill_rho_ion', tuple(self.Nf[::-1]), self.b_atoms, np.int32(natm), np.float64(alpha), np.float64(pref), np.float64(rcut), self.orig4, self.h4, self.N4, self.b_rho_ion, local=GROUP)
        self._run(k_fill)
        self._k_force_ion = self._krn('force_rho_ion', (natm * n_sp * 128,), self.b_phi, self.b_atoms, np.float64(alpha), np.float64(pref), np.float64(rcut), self.orig4, self.h4, np.float64(self.dvf), self.N4, np.int32(n_sp), self.b_f_ion, local=(128,))
        if vloc_params is not None:
            cl.enqueue_copy(self.queue, self.b_vloc, np.ascontiguousarray(vloc_params, dtype=np.float64))
            k_vb = self._krn('fill_vbar', tuple(self.Nf[::-1]), self.b_atoms, self.b_vloc, np.int32(natm), np.float64(self.r_ion), np.float64(rcut), self.orig4, self.h4, self.N4, self.b_vbar, local=GROUP)
            self._run(k_vb)
            self._k_force_vbar = self._krn('force_vbar', (natm * n_sp * 128,), self.b_rho_f, self.b_atoms, self.b_vloc, np.float64(self.r_ion), np.float64(rcut), self.orig4, self.h4, np.float64(self.dvf), self.N4, np.int32(n_sp), self.b_f_ion, local=(128,))
            self._has_vbar = True
        else:
            if self._has_vbar:
                cl.enqueue_fill_buffer(self.queue, self.b_vbar, np.float64(0.0), 0, self.b_vbar.size)
            self._has_vbar = False
        self._mask_ok = False
        # Keep b_phi warm across small MD steps (< 0.5 Bohr max displacement) so even cycle 1 needs only 1 Poisson pass
        if self._last_coords is None or self._last_coords.shape != coords.shape or float(np.max(np.linalg.norm(coords - self._last_coords, axis=1))) > 0.5:
            self._phi_warm = False
        self._last_coords = coords.copy()

    def interpolate_coarse_f32(self, b_rho_c_f32):
        '''Convert coarse FP32 density buffer on GPU -> FP64 -> 6th-order interpolate to fine b_rho_f.'''
        self.k_c32_to_64(self.queue, (round_up(self.ng_c, 64),), (64,), b_rho_c_f32, self.b_rho_c, np.int32(self.ng_c))
        self._run(*self.k_interp)

    def add_tight_f32(self, b_drho_f_f32):
        '''Add fine tight-shell FP32 residual onto b_rho_f (in-place on GPU).'''
        self.k_add32_to_64(self.queue, (round_up(self.ng_f, 64),), (64,), b_drho_f_f32, self.b_rho_f, np.int32(self.ng_f))

    def solve_from_rho_f(self, n_poisson_iter=None):
        '''Given electron density in b_rho_f, compute Poisson + XC + total potential + restrict + FP32 weighted potentials.
        Returns (E_es_int, E_xc) where E_es_int = 0.5 * int rho_tot * v_es dv_f.'''
        q = self.queue
        self._run(self.k_add_ion)
        # 1. Poisson (warm-started: 2 passes on first call of geometry, 1 pass on later SCF cycles)
        n_it = n_poisson_iter if n_poisson_iter is not None else (2 if not self._phi_warm else 1)
        if not self._phi_warm:
            cl.enqueue_fill_buffer(q, self.b_phi, np.float64(0.0), 0, self.b_phi.size)
        if self.n_mom > 0:
            m_L = self._moment_integrals()
            q_L = np.zeros(self.n_mom)
            for L in range(self.n_mom):
                x = m_L[L] - self.moment_LL[L, :L] @ q_L[:L]
                q_L[L] = x if abs(x) >= 1e-10 else 0.0
            self._add_multipoles(self.k_gauss_rho, self.gauss_L, -q_L)
            if self._phi_warm:
                self._add_multipoles(self.k_gauss_phi, self.pot_L, -self._last_q_L)
            for _ in range(n_it):
                self._run(*self.k_poisson)
            self._add_multipoles(self.k_gauss_phi, self.pot_L, q_L)
            self._last_q_L = q_L
        else:
            for _ in range(n_it):
                self._run(*self.k_poisson)
        self._phi_warm = True

        # 2. Vacuum mask (fixed per geometry)
        if not self._mask_ok:
            self._run(*self.k_mask)
            cl.enqueue_fill_buffer(q, self.b_e, np.float64(0.0), 0, self.b_e.size)
            cl.enqueue_fill_buffer(q, self.b_hv, np.float32(0.0), 0, self.b_hv.size)
            if self.xc_mode == 2:
                cl.enqueue_fill_buffer(q, self.b_rho4, np.float32(0.0), 0, self.b_rho4.size)
            self._mask_ok = True

        # 3. Semilocal XC on fine grid
        if self.xc_mode in (0, 1, 3):
            self._run(self.k_xc)
        else:
            self._run(self.k_grad)
            cl.enqueue_copy(q, self.rho4_host, self.b_rho4)
            nz = self.rho4_host[:, 0] > 1e-12
            self.e_host.fill(0.0)
            self.hv_host.fill(0.0)
            if np.any(nz):
                r4 = self.rho4_host[nz].T.astype(np.float64)
                exc, vxc, _, _ = dft.libxc.eval_xc(self.xc, r4, deriv=1)
                self.e_host[nz] = r4[0] * exc
                self.hv_host[nz, 3] = vxc[0].astype(np.float32)
                self.hv_host[nz, :3] = (vxc[1][:, None] * r4[1:4].T).astype(np.float32)
            cl.enqueue_copy(q, self.b_e, self.e_host)
            cl.enqueue_copy(q, self.b_hv, self.hv_host)

        # 4. Total potential + energies + restrict to coarse + FP32 weighted potentials
        self._run(self.k_total, self.k_energies)
        self._run(self.k_wv_f)  # b_wv_f = b_vt * dvf BEFORE k_restrict overwrites b_vt!
        self._run(*self.k_restrict, self.k_wv_c)
        cl.enqueue_copy(q, self.esum_host, self.b_esum)
        sums = self.esum_host.sum(axis=0)
        e_xc = float(sums[0]) * self.dvf
        e_es_int = 0.5 * float(sums[1]) * self.dvf
        self.last_e_vbar = float(sums[2]) * self.dvf
        return e_es_int, e_xc

    def force_rho_ion(self):
        '''Return (natm, 3) FP64 force from int v_es d(rho_ion_a)/dR_a dr (+ int rho_f d(vbar_a)/dR_a dr if vbar active).'''
        n_sp = self._n_fsplit
        self._run(self._k_force_ion)
        buf = np.empty((self.natm, n_sp, 3), dtype=np.float64)
        cl.enqueue_copy(self.queue, buf, self.b_f_ion)
        out = buf.sum(axis=1)
        if self._has_vbar:
            self._run(self._k_force_vbar)
            cl.enqueue_copy(self.queue, buf, self.b_f_ion)
            out += buf.sum(axis=1)
        return out
