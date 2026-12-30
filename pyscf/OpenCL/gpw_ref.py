'''CPU reference for 2-level exponent-split GPW (GTH pseudopotential + uniform rectangular grid).

SSOT for GPU parity (Phases 2-3). See doc/tasks/Uniform_grid_GPW_GPU.md for derivations:
- Split AO basis linearly into smooth (alpha <= alpha_cut) on coarse grid h_c and tight (alpha > alpha_cut) on fine grid h_f = h_c / 2.
- Neutralize with smooth Gaussian ionic charges of width r_ion (default 0.7 Bohr); put T + V_PP^GTH - V_ion into exact analytic H_core_short.
- Solve open-box Poisson on fine grid via DST-I with 7-pt FD Laplacian (nn=3) and multipole removal (remove_moment=9).
- Evaluate GGA semilocal XC via centered FD6 gradient and exact negative-transpose divergence -> single scalar v_eff = v_es + v_xc.
- Exact variational adjoint for V_grid and 1st-derivative-only analytical forces. Supports PBE, B3LYP, wB97X (and any GGA / hybrid).
'''
from math import pi
import numpy as np
from scipy.fft import dstn, idstn
from scipy.special import erf

from pyscf import dft, gto
from pyscf.dft import numint
from pyscf.gto import pp_int
from pyscf.data import nist

BOHR = nist.BOHR

# 6th-order (k=3) interpolation weights (matches GPAW grid_chain.py INTERPOLATION[3])
INTERP_C = (0.5859375, -0.09765625, 0.01171875)
# Centered 1st-derivative FD stencils (antisymmetric: D^T = -D)
FD1_C = {2: (2.0 / 3.0, -1.0 / 12.0), 3: (3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0)}
# 7-pt (nn=3) Laplacian stencil (matches GPAW FastPoissonSolver)
LAPLACE3 = (-49.0 / 18.0, 3.0 / 2.0, -3.0 / 20.0, 1.0 / 90.0)

# Multipole Gaussians L < 9 (exact match to GPAW grid_chain.py)
_POLY_L = np.zeros((9, 10))
for _L, _terms in enumerate([{0: 1}, {2: 1}, {3: 1}, {1: 1}, {7: 1}, {8: 1}, {6: 2, 4: -1, 5: -1}, {9: 1}, {4: 1, 5: -1}]):
    for _k, _c in _terms.items():
        _POLY_L[_L, _k] = _c
_Y = np.array([0.28209479177387814] + [0.48860251190291992] * 3 + [1.0925484305920792] * 2 + [0.31539156525252005, 1.0925484305920792, 0.54627421529603959])
_G = np.array([4.0] + [5.333333333333333] * 3 + [4.2666666666666666] * 2 + [0.35555555555555557, 4.2666666666666666, 1.0666666666666667])**0.5 / pi
_V = np.array([2 * 1.7724538509055159] + [1.1547005383792515] * 3 + [0.5163977794943222] * 2 + [0.14907119849998599, 0.51639777949998599, 0.2581988897471611])
_L_OF = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])


def split_mol(mol, alpha_cut=2.0):
    '''Split mol into (mol_smooth, mol_tight) with identical AO indexing by primitive exponent alpha_cut.'''
    def _make(keep_tight):
        m = mol.copy()
        env = m._env.copy()
        for ib in range(m.nbas):
            e = m.bas_exp(ib)
            nprim, nctr = m.bas_nprim(ib), m.bas_nctr(ib)
            ptr_c = m._bas[ib, gto.PTR_COEFF]
            c = env[ptr_c:ptr_c + nprim * nctr].reshape(nctr, nprim)
            mask = (e > alpha_cut) if keep_tight else (e <= alpha_cut)
            c[:, ~mask] = 0.0
            env[ptr_c:ptr_c + nprim * nctr] = c.ravel()
        m._env = env
        return m
    return _make(False), _make(True)


def interp1d(a, ax):
    '''6th-order 1D interpolation n -> 2n+1 (zero boundary), matching GPAW interpolate1d.'''
    a = np.moveaxis(a, ax, 0)
    n = a.shape[0]
    out = np.zeros((2 * n + 1,) + a.shape[1:], dtype=a.dtype)
    out[1::2] = a
    pad = np.pad(a, [(3, 3)] + [(0, 0)] * (a.ndim - 1))
    for m, cm in enumerate(INTERP_C):
        out[0::2] += cm * (pad[2 - m:2 - m + n + 1] + pad[3 + m:3 + m + n + 1])
    return np.moveaxis(out, 0, ax)


def restrict1d(b, ax):
    '''Exact scaled transpose of interp1d: 2n+1 -> n, such that sum(P(a)*b)*dv_f == sum(a*R(b))*dv_c.'''
    b = np.moveaxis(b, ax, 0)
    n = (b.shape[0] - 1) // 2
    pad = np.pad(b, [(6, 6)] + [(0, 0)] * (b.ndim - 1))
    # odd index j = 2*i + 1 in b -> index 2*i + 7 in pad
    j = 2 * np.arange(n) + 7
    out = pad[j].copy()
    for m, cm in enumerate(INTERP_C):
        s = 2 * m + 1
        out += cm * (pad[j - s] + pad[j + s])
    return np.moveaxis(0.5 * out, 0, ax)


def interp3d(a):
    return np.ascontiguousarray(interp1d(interp1d(interp1d(a, 0), 1), 2))


def restrict3d(b):
    return np.ascontiguousarray(restrict1d(restrict1d(restrict1d(b, 0), 1), 2))


def fd_grad(f, h, order=3):
    '''Centered FD gradient (zero boundary); h is scalar or 3-tuple.'''
    cs = FD1_C[order]
    hs = (h, h, h) if np.ndim(h) == 0 else h
    g = np.zeros((3,) + f.shape, dtype=f.dtype)
    k = len(cs)
    for ax in range(3):
        a = np.moveaxis(f, ax, 0)
        n = a.shape[0]
        p = np.pad(a, [(k, k)] + [(0, 0)] * (a.ndim - 1))
        d = np.zeros_like(a)
        for m, cm in enumerate(cs, 1):
            d += cm * (p[k + m:k + m + n] - p[k - m:k - m + n])
        g[ax] = np.moveaxis(d / hs[ax], 0, ax)
    return g


def fd_div(F, h, order=3):
    '''Centered FD divergence (exact negative transpose of fd_grad).'''
    cs = FD1_C[order]
    hs = (h, h, h) if np.ndim(h) == 0 else h
    div = np.zeros(F.shape[1:], dtype=F.dtype)
    k = len(cs)
    for ax in range(3):
        a = np.moveaxis(F[ax], ax, 0)
        n = a.shape[0]
        p = np.pad(a, [(k, k)] + [(0, 0)] * (a.ndim - 1))
        d = np.zeros_like(a)
        for m, cm in enumerate(cs, 1):
            d += cm * (p[k + m:k + m + n] - p[k - m:k - m + n])
        div += np.moveaxis(d / hs[ax], 0, ax)
    return div


class GPWRef:
    '''CPU reference 2-level uniform-grid GPW engine for a molecular GTH-PP calculation.'''

    def __init__(self, mol, xc='PBE', h=0.20, vacuum=4.0, r_ion=0.7, alpha_cut=1.3, remove_moment=9, fd_order=3, tight_eps=1e-8):
        if not mol._pseudo:
            raise ValueError('GPW requires a pseudopotential (e.g. pseudo="gth-pbe")')
        self.mol = mol
        self.xc = xc
        self.h_ang = float(h)
        self.vacuum_ang = float(vacuum)
        self.r_ion = float(r_ion)
        self.alpha_cut = float(alpha_cut)
        self.remove_moment = int(remove_moment)
        self.fd_order = int(fd_order)
        self.tight_eps = float(tight_eps)

        self.hc = self.h_ang / BOHR
        self.hf = 0.5 * self.hc
        self.dvc = self.hc**3
        self.dvf = self.hf**3
        vac = self.vacuum_ang / BOHR
        R = mol.atom_coords()
        cmin, cmax = R.min(0) - vac, R.max(0) + vac
        # Coarse grid dimensions (even/nice sizes)
        self.Nc = tuple(int(np.ceil((cmax[i] - cmin[i]) / self.hc)) for i in range(3))
        self.Nf = tuple(2 * n + 1 for n in self.Nc)
        self.origin_c = 0.5 * (cmin + cmax) - 0.5 * (np.array(self.Nc) - 1) * self.hc
        self.origin_f = self.origin_c - self.hf

        # 7-pt FD Laplacian eigenvalues for DST-I Poisson (-lap / (4 pi))
        l_cs = -0.25 / pi * np.array(LAPLACE3) / self.hf**2
        lam1 = [l_cs[0] + sum(2.0 * l_cs[k] * np.cos(k * pi * np.arange(1, n + 1) / (n + 1)) for k in range(1, 4)) for n in self.Nf]
        self.lam = lam1[0][:, None, None] + lam1[1][None, :, None] + lam1[2][None, None, :]

        # Multipole Gaussians for open-box Poisson (remove_moment <= 9)
        self._init_multipoles()
        # Geometry-dependent tables
        self.set_geometry(mol)

    def _init_multipoles(self):
        rm = self.remove_moment
        if rm == 0 and abs(self.mol.charge) <= 1e-6:
            self.n_mom = 0
            return
        self.n_mom = max(rm, 1)
        lmax = int(_L_OF[self.n_mom - 1])
        N, h = self.Nf, self.hf
        L_box = np.array([(n + 1) * h for n in N])
        a = 4.0 * 19.0 / float(np.min(L_box)**2)  # matches GPAW: 4 * 19 * max(icell^2)
        xs = [(np.arange(n) - 0.5 * (n - 1)) * h for n in N]
        X, Y, Z = np.meshgrid(*xs, indexing='ij')
        r2 = np.maximum(X * X + Y * Y + Z * Z, 1e-12)
        r = np.sqrt(r2)
        s = np.sqrt(a) * r
        E = np.exp(-a * r2)
        f = erf(s)
        P0 = f / r
        P1 = np.where(s < 1e-2, a * np.sqrt(a) * (4.0 / 3.0 - 0.8 * s * s), (np.sqrt(pi) * f - 2.0 * s * E) / (r * r2)) if lmax > 0 else None
        P2 = np.where(s < 3e-2, a * a * np.sqrt(a) * (1.6 - 8.0 / 7.0 * s * s), (3.0 * np.sqrt(pi) * f - (6.0 + 4.0 * s * s) * s * E) / (r * r2 * r2)) if lmax > 1 else None
        polys = [np.ones_like(X), X, Y, Z, X * X, Y * Y, Z * Z, X * Y, Y * Z, X * Z]
        self.mom_poly = np.stack([sum(_Y[L] * _POLY_L[L, k] * polys[k] for k in range(10) if _POLY_L[L, k]) for L in range(self.n_mom)], axis=0)
        self.gauss_L = np.zeros((self.n_mom,) + N)
        self.pot_L = np.zeros((self.n_mom,) + N)
        P_of = [P0, P1, P2]
        for L in range(self.n_mom):
            l = _L_OF[L]
            poly = sum(_POLY_L[L, k] * polys[k] for k in range(10) if _POLY_L[L, k])
            self.gauss_L[L] = (_G[L] * a**(l + 1.5)) * poly * E
            self.pot_L[L] = _V[L] * poly * P_of[l]
        self.moment_LL = np.einsum('Lxyz,Mxyz->LM', self.mom_poly, self.gauss_L) * self.dvf

    def set_geometry(self, mol):
        self.mol = mol
        self.mol_s, self.mol_t = split_mol(mol, self.alpha_cut)
        self.hcore_short = pp_int.get_hcore_short(mol, self.r_ion)
        self.e_self = pp_int.e_self_ion(mol, self.r_ion)
        self.e_ovlp, self.g_ovlp = pp_int.e_ovlp_and_grad(mol, self.r_ion)

        # Coarse coordinates & smooth AO values (deriv=1 cached for reference forces)
        xc = [self.origin_c[i] + np.arange(self.Nc[i]) * self.hc for i in range(3)]
        Xc, Yc, Zc = np.meshgrid(*xc, indexing='ij')
        self.coords_c = np.column_stack([Xc.ravel(), Yc.ravel(), Zc.ravel()])
        self.ao_sc = numint.eval_ao(self.mol_s, self.coords_c, deriv=1)  # (4, ng_c, nao)

        # Fine coordinates & smooth ionic charge rho_ion
        xf = [self.origin_f[i] + np.arange(self.Nf[i]) * self.hf for i in range(3)]
        Xf, Yf, Zf = np.meshgrid(*xf, indexing='ij')
        self.coords_f = np.column_stack([Xf.ravel(), Yf.ravel(), Zf.ravel()])

        R = mol.atom_coords()
        Z = mol.atom_charges()
        alpha = 0.5 / self.r_ion**2
        pref = (alpha / pi)**1.5
        rho_ion = np.zeros(self.Nf)
        for ia in range(mol.natm):
            if Z[ia] == 0:
                continue
            d2 = (Xf - R[ia, 0])**2 + (Yf - R[ia, 1])**2 + (Zf - R[ia, 2])**2
            rho_ion -= Z[ia] * pref * np.exp(-alpha * d2)
        self.rho_ion = rho_ion

        # Active fine voxels for tight shells (r <= rcut_tight)
        ao_tf_val = numint.eval_ao(self.mol_t, self.coords_f, deriv=0)
        self.tight_idx = np.flatnonzero(np.any(np.abs(ao_tf_val) > self.tight_eps, axis=1))
        if self.tight_idx.size > 0:
            cf_nz = self.coords_f[self.tight_idx]
            self.ao_tf = numint.eval_ao(self.mol_t, cf_nz, deriv=1)
            self.ao_sf = numint.eval_ao(self.mol_s, cf_nz, deriv=1)
        else:
            self.ao_tf = np.zeros((4, 0, mol.nao))
            self.ao_sf = np.zeros((4, 0, mol.nao))

    def solve_poisson(self, rho_tot):
        if self.n_mom == 0:
            return idstn(dstn(rho_tot, type=1) / self.lam, type=1)
        m_L = np.einsum('Lxyz,xyz->L', self.mom_poly, rho_tot) * self.dvf
        q_L = np.zeros(self.n_mom)
        for L in range(self.n_mom):
            x = m_L[L] - self.moment_LL[L, :L] @ q_L[:L]
            q_L[L] = x if abs(x) >= 1e-10 else 0.0
        rho_work = rho_tot - np.tensordot(q_L, self.gauss_L, axes=([0], [0]))
        phi = idstn(dstn(rho_work, type=1) / self.lam, type=1)
        phi += np.tensordot(q_L, self.pot_L, axes=([0], [0]))
        return phi

    def rho_from_dm(self, dm):
        # Coarse smooth density -> interpolate 2x to fine grid
        phi_sc = self.ao_sc[0]
        rho_sc = np.einsum('gi,ij,gj->g', phi_sc, dm, phi_sc).reshape(self.Nc)
        rho_f = interp3d(rho_sc)
        if self.tight_idx.size > 0:
            pt, ps = self.ao_tf[0], self.ao_sf[0]
            drho = np.einsum('gi,ij,gj->g', pt, dm, pt + 2.0 * ps)
            rho_f.reshape(-1)[self.tight_idx] += drho
        return rho_f

    def vmat_from_veff(self, v_eff_f, v_eff_c):
        phi_sc = self.ao_sc[0]
        V = (phi_sc.T * (v_eff_c.ravel() * self.dvc)) @ phi_sc
        if self.tight_idx.size > 0:
            w = v_eff_f.ravel()[self.tight_idx] * self.dvf
            pt, ps = self.ao_tf[0], self.ao_sf[0]
            V_tt = (pt.T * w) @ pt
            V_ts = (pt.T * w) @ ps
            V += V_tt + V_ts + V_ts.T
        return V

    def veff_and_energy(self, dm):
        rho_f = self.rho_from_dm(dm)
        rho_tot = rho_f + self.rho_ion
        v_es = self.solve_poisson(rho_tot)
        e_es = 0.5 * float(np.sum(rho_tot * v_es)) * self.dvf - self.e_self + self.e_ovlp

        # Semilocal XC on fine grid
        ni = numint.NumInt()
        xctype = ni._xc_type(self.xc)
        r_pos = np.maximum(rho_f, 0.0)
        if xctype == 'LDA':
            exc, vxc, _, _ = ni.eval_xc_eff(self.xc, r_pos.ravel(), deriv=1, xctype='LDA')
            e_xc = float(np.sum(r_pos.ravel() * exc)) * self.dvf
            v_xc = vxc[0].reshape(self.Nf)
        elif xctype == 'GGA':
            gr = fd_grad(rho_f, self.hf, order=self.fd_order)
            rho4 = np.vstack([r_pos.ravel()[None, :], gr.reshape(3, -1)])
            exc, vxc, _, _ = dft.libxc.eval_xc(self.xc, rho4, deriv=1)
            e_xc = float(np.sum(r_pos.ravel() * exc)) * self.dvf
            vrho = vxc[0].reshape(self.Nf)
            vsig = vxc[1].reshape(self.Nf)
            # Zero out where rho was clamped to 0 to match derivative
            mask = (rho_f > 1e-12)
            vrho = np.where(mask, vrho, 0.0)
            flux = np.where(mask[None], vsig[None] * gr, 0.0)
            v_xc = vrho - 2.0 * fd_div(flux, self.hf, order=self.fd_order)
        else:
            raise NotImplementedError(f'GPWRef supports LDA/GGA semilocal XC (incl. GGA hybrids); got {xctype}')

        v_eff_f = v_es + v_xc
        v_eff_c = restrict3d(v_eff_f)
        V_grid = self.vmat_from_veff(v_eff_f, v_eff_c)
        self._last = (rho_f, v_es, v_eff_f, v_eff_c, e_es, e_xc)
        return e_es, e_xc, V_grid

    def grad_grid(self, dm):
        '''Exact analytical gradient of E_es + E_xc + H_core_short (excluding Pulay and hybrid K).'''
        rho_f, v_es, v_eff_f, v_eff_c, _, _ = self._last
        mol = self.mol
        grad = self.g_ovlp + pp_int.hcore_short_grad(mol, dm, self.r_ion)

        # Smooth ionic charge gradient: int v_es(r) d(rho_ion_a)/dR_a dr
        # rho_ion_a(r) = -Z_a (alpha/pi)^1.5 exp(-alpha |r-R_a|^2)
        # d(rho_ion_a)/dR_a = +2 alpha (r - R_a) * rho_ion_a(r)
        R = mol.atom_coords()
        Z = mol.atom_charges()
        alpha = 0.5 / self.r_ion**2
        pref = (alpha / pi)**1.5
        cf = self.coords_f
        vf_flat = v_es.ravel() * self.dvf
        for ia in range(mol.natm):
            if Z[ia] == 0:
                continue
            d = cf - R[ia]
            d2 = np.einsum('gx,gx->g', d, d)
            g_a = -Z[ia] * pref * np.exp(-alpha * d2)
            grad[ia] += 2.0 * alpha * np.einsum('g,gx->x', vf_flat * g_a, d)

        # AO grid potential force (1st-deriv ONLY!):
        # Coarse smooth: -2 * dvc * sum_{mu in a, nu} D_{mu,nu} sum_g v_eff_c * dPhi_s[mu] * Phi_s[nu]
        X_sc = self.ao_sc[0] @ dm  # (ng_c, nao)
        wc = v_eff_c.ravel() * self.dvc
        f_ao = -2.0 * np.einsum('g,xgi,gi->ix', wc, self.ao_sc[1:4], X_sc)
        if self.tight_idx.size > 0:
            wf = v_eff_f.ravel()[self.tight_idx] * self.dvf
            pt, ps = self.ao_tf[0], self.ao_sf[0]
            X_tf = pt @ dm
            X_sf = ps @ dm
            f_ao += -2.0 * np.einsum('g,xgi,gi->ix', wf, self.ao_tf[1:4], X_tf + X_sf)
            f_ao += -2.0 * np.einsum('g,xgi,gi->ix', wf, self.ao_sf[1:4], X_tf)
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            grad[ia] += f_ao[p0:p1].sum(axis=0)
        return grad


def make_gpw_ref_rks(mol, xc='PBE', **gpw_kw):
    '''Return a PySCF RKS object wired to GPWRef (supports PBE, B3LYP, wB97X, etc.).'''
    gpw = GPWRef(mol, xc=xc, **gpw_kw)
    mf = dft.RKS(mol, xc=xc)
    mf._gpw = gpw
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(xc, spin=mol.spin)
    mf.get_hcore = lambda m=None: gpw.hcore_short
    mf.energy_nuc = lambda: 0.0  # E_ovlp - E_self is included inside E_es

    def get_veff(m=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        if m is None:
            m = mf.mol
        if dm is None:
            dm = mf.make_rdm1()
        e_es, e_xc, V = gpw.veff_and_energy(dm)
        ecoul = e_es
        exc = e_xc
        if abs(hyb) > 1e-10 or abs(alpha) > 1e-10:
            vk = mf.get_k(m, dm, hermi=hermi) * hyb
            if abs(omega) > 1e-10:
                vk += mf.get_k(m, dm, hermi=hermi, omega=omega) * (alpha - hyb)
            V = V - 0.5 * vk
            exc += -0.25 * float(np.einsum('ij,ji', dm, vk))
        return mf._numint._tag_veff(V, ecoul, exc) if hasattr(mf._numint, '_tag_veff') else _tag_veff(V, ecoul, exc)

    def _tag_veff(V, ecoul, exc):
        from pyscf import lib
        return lib.tag_array(V, ecoul=ecoul, exc=exc, vj=None, vk=None)

    mf.get_veff = get_veff
    return mf


def gpw_ref_grad(mf):
    '''Analytical nuclear gradient (natm, 3) for an RKS object created by make_gpw_ref_rks.'''
    mol, gpw = mf.mol, mf._gpw
    dm = mf.make_rdm1()
    gpw.veff_and_energy(dm)
    de = gpw.grad_grid(dm)
    # Pulay term: -2 tr(W dS/dR)
    g_obj = mf.nuc_grad_method()
    s1 = g_obj.get_ovlp(mol)
    dme0 = g_obj.make_rdm1e(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        de[ia] -= 2.0 * np.einsum('xij,ij->x', s1[:, p0:p1], dme0[p0:p1])
    # Exact exchange K force for hybrids
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    if abs(hyb) > 1e-10 or abs(alpha) > 1e-10:
        vk1 = g_obj.get_k(mol, dm) * hyb
        if abs(omega) > 1e-10:
            with mol.with_range_coulomb(omega):
                vk1 += g_obj.get_k(mol, dm) * (alpha - hyb)
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[ia] += -np.einsum('xij,ij->x', vk1[:, p0:p1], dm[p0:p1])
    return de
