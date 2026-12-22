import numpy as np
from pyscf.data import nist

from .hermite_spline import chain_rule_du, eval_radial_d2r, memory_equivalent_du


ANG = nist.BOHR
SP_CART_FACTOR = {0: 0.282094791773878143, 1: 0.488602511902919921}


def mol_c2s(mol):
    '''(ncart, nao) float32 transform from kernel Cartesian AOs to mol AOs; identity when mol.cart.'''
    if mol.cart:
        return np.eye(mol.nao_nr(), dtype=np.float32)
    return np.ascontiguousarray(mol.cart2sph_coeff(normalized='sp'), dtype=np.float32)


def cart_powers(lmax):
    rows = []
    offs = [0]
    for l in range(lmax + 1):
        for ix in range(l, -1, -1):
            for iy in range(l - ix, -1, -1):
                rows.append((ix, iy, l - ix - iy))
        offs.append(len(rows))
    return np.asarray(rows, dtype=np.int32), np.asarray(offs, dtype=np.int32)


def _eval_radial(r, expn, coeff):
    return np.exp(-np.outer(r * r, expn)).dot(coeff)


def _eval_radial_dr(r, expn, coeff):
    e = np.exp(-np.outer(r * r, expn))
    return ((-2.0 * r[:, None] * expn[None, :]) * e).dot(coeff)


def _eval_radial_d2r(r, expn, coeff):
    e = np.exp(-np.outer(r * r, expn))
    a = expn[None, :]
    return ((-2.0 * a + 4.0 * r[:, None] ** 2 * a * a) * e).dot(coeff)


def _midpoint_fit(y, d, h, ymid):
    b = 8.0 / h[:, None] * (ymid - 0.5 * (y[:-1] + y[1:]))
    out = d.copy()
    n = y.shape[0]
    if n < 2:
        return out
    a = np.zeros((n - 1, n), dtype=np.double)
    i = np.arange(n - 1)
    a[i, i] = 1.0
    a[i, i + 1] = -1.0
    m = a.dot(a.T)
    rhs = a.dot(d) - b
    return d - a.T.dot(np.linalg.solve(m, rhs))


class MappedHermiteRadialBasis:
    def __init__(self, mol, r0_ang=0.01, du=0.02, rmax_ang=8.0, midpoint_fit=True, spline_order='cubic'):
        self.mol = mol
        self.r0 = float(r0_ang) / ANG
        self.spline_order = str(spline_order).lower()
        if self.spline_order not in ('cubic', 'quintic'):
            raise ValueError(f'spline_order must be cubic or quintic, got {spline_order!r}')
        du_in = float(du)
        self.du = memory_equivalent_du(du_in) if self.spline_order == 'quintic' else du_in
        self.du_cubic_ref = du_in
        self.rmax = float(rmax_ang) / ANG
        self.midpoint_fit = bool(midpoint_fit) and self.spline_order == 'cubic'
        self._build()

    def _build(self):
        mol = self.mol
        umax = np.log1p(self.rmax / self.r0)
        self.u = np.arange(0.0, umax + 2.0 * self.du, self.du, dtype=np.double)
        self.r = self.r0 * np.expm1(self.u)
        self.nrad = self.u.size
        nshell = mol.nbas
        nctr_max = max(mol.bas_nctr(ib) for ib in range(nshell))
        self.values = np.zeros((nshell, nctr_max, self.nrad), dtype=np.float32)
        self.du_values = np.zeros_like(self.values)
        self.d2u_values = np.zeros_like(self.values)
        self.dy_values = np.zeros_like(self.values)
        self.shell_nctr = np.empty(nshell, dtype=np.int32)
        self.shell_l = np.empty(nshell, dtype=np.int32)
        self.shell_atom = np.empty(nshell, dtype=np.int32)
        self.shell_cart0 = np.empty(nshell, dtype=np.int32)
        self.shell_ctr_ir = np.full(nshell * nctr_max, -1, dtype=np.int32)
        cart0 = 0
        for ib in range(nshell):
            l = mol.bas_angular(ib)
            nctr = mol.bas_nctr(ib)
            expn = mol.bas_exp(ib)
            coeff = mol._libcint_ctr_coeff(ib) * SP_CART_FACTOR.get(l, 1.0)
            y = _eval_radial(self.r, expn, coeff)
            dy_dr = _eval_radial_dr(self.r, expn, coeff)
            dy_du = dy_dr * (self.r + self.r0)[:, None]
            if self.spline_order == 'quintic':
                d2y_dr2 = _eval_radial_d2r(self.r, expn, coeff)
                _, d2y_du2 = chain_rule_du(self.r, self.r0, dy_dr, d2y_dr2, map_b=1.0)
                self.d2u_values[ib, :nctr] = d2y_du2.T.astype(np.float32)
            if self.midpoint_fit:
                um = self.u[:-1] + 0.5 * self.du
                rm = self.r0 * np.expm1(um)
                ym = _eval_radial(rm, expn, coeff)
                dy_du = _midpoint_fit(y, dy_du, np.full(self.nrad - 1, self.du), ym)
            self.values[ib, :nctr] = y.T.astype(np.float32)
            self.du_values[ib, :nctr] = dy_du.T.astype(np.float32)
            dy = np.diff(y, axis=0)  # y[i+1]-y[i] in float64
            self.dy_values[ib, :nctr, :-1] = dy.T.astype(np.float32)
            self.dy_values[ib, :nctr, -1] = 0.0  # padding
            self.shell_nctr[ib] = nctr
            self.shell_l[ib] = l
            self.shell_atom[ib] = mol.bas_atom(ib)
            self.shell_cart0[ib] = cart0
            cart0 += nctr * ((l + 1) * (l + 2) // 2)
        self.ncart = cart0
        self.lmax = int(self.shell_l.max()) if nshell else 0
        self.nradial = int(self.shell_nctr.sum())
        self.radial_values = np.empty((self.nradial, self.nrad), dtype=np.float32)
        self.radial_du_values = np.empty_like(self.radial_values)
        self.radial_d2u_values = np.empty_like(self.radial_values)
        self.radial_dy_values = np.empty_like(self.radial_values)
        self.radial_l = np.empty(self.nradial, dtype=np.int32)
        self.radial_atom = np.empty(self.nradial, dtype=np.int32)
        self.radial_cart0 = np.empty(self.nradial, dtype=np.int32)
        ir = 0
        for ib in range(nshell):
            l = self.shell_l[ib]
            ncart_l = (l + 1) * (l + 2) // 2
            for ic in range(self.shell_nctr[ib]):
                self.shell_ctr_ir[ib * nctr_max + ic] = ir
                self.radial_values[ir] = self.values[ib, ic]
                self.radial_du_values[ir] = self.du_values[ib, ic]
                self.radial_d2u_values[ir] = self.d2u_values[ib, ic]
                self.radial_dy_values[ir] = self.dy_values[ib, ic]
                self.radial_l[ir] = l
                self.radial_atom[ir] = self.shell_atom[ib]
                self.radial_cart0[ir] = self.shell_cart0[ib] + ic * ncart_l
                ir += 1
        self.radial_nodes = np.zeros((self.nradial, self.nrad, 4), dtype=np.float32)
        self.radial_nodes[:, :, 0] = self.radial_values
        self.radial_nodes[:, :, 1] = self.radial_du_values
        if self.spline_order == 'quintic':
            self.radial_nodes[:, :, 2] = self.radial_d2u_values
        self.spline_order_code = 1 if self.spline_order == 'quintic' else 0
        atom_radial_offset = np.zeros(mol.natm + 1, dtype=np.int32)
        for ir in range(self.nradial):
            atom_radial_offset[self.radial_atom[ir] + 1] += 1
        for ia in range(mol.natm):
            atom_radial_offset[ia + 1] += atom_radial_offset[ia]
        atom_radial_list = np.empty(self.nradial, dtype=np.int32)
        count = np.zeros(mol.natm, dtype=np.int32)
        for ir in range(self.nradial):
            ia = self.radial_atom[ir]
            atom_radial_list[atom_radial_offset[ia] + count[ia]] = ir
            count[ia] += 1
        self.atom_radial_offset = atom_radial_offset
        self.atom_radial_list = atom_radial_list
        powers, power_offsets = cart_powers(self.lmax)
        self.cart_ixyz = np.empty((self.ncart, 3), dtype=np.int32)
        self.cart_shell = np.empty(self.ncart, dtype=np.int32)
        self.cart_ctr = np.empty(self.ncart, dtype=np.int32)
        iao = 0
        for ib in range(nshell):
            l = self.shell_l[ib]
            pows = powers[power_offsets[l]:power_offsets[l + 1]]
            for ic in range(self.shell_nctr[ib]):
                for p in pows:
                    self.cart_shell[iao] = ib
                    self.cart_ctr[iao] = ic
                    self.cart_ixyz[iao] = p
                    iao += 1
        self.atom_coords = np.asarray(mol.atom_coords(), dtype=np.float32)
        self.natoms = mol.natm
        atom_shell_offset = np.zeros(self.natoms + 1, dtype=np.int32)
        for ib in range(nshell):
            atom_shell_offset[mol.bas_atom(ib) + 1] += 1
        for ia in range(self.natoms):
            atom_shell_offset[ia + 1] += atom_shell_offset[ia]
        atom_shell_list = np.empty(nshell, dtype=np.int32)
        count = np.zeros(self.natoms, dtype=np.int32)
        for ib in range(nshell):
            ia = mol.bas_atom(ib)
            atom_shell_list[atom_shell_offset[ia] + count[ia]] = ib
            count[ia] += 1
        self.atom_shell_offset = atom_shell_offset
        self.atom_shell_list = atom_shell_list

    def eval_cart(self, coords):
        coords = np.asarray(coords, dtype=np.double)
        out = np.empty((coords.shape[0], self.ncart), dtype=np.float32)
        u = np.log1p(np.linalg.norm(coords[:, None, :] - self.mol.atom_coords()[None, :, :], axis=2) / self.r0)
        for iao in range(self.ncart):
            ib = self.cart_shell[iao]
            ia = self.shell_atom[ib]
            ic = self.cart_ctr[iao]
            ui = u[:, ia] / self.du
            i = np.floor(ui).astype(np.int64)
            i = np.clip(i, 0, self.nrad - 2)
            t = ui - i
            t = np.clip(t, 0.0, 1.0)
            t2 = t * t
            t3 = t2 * t
            y0 = self.values[ib, ic, i].astype(np.double)
            y1 = self.values[ib, ic, i + 1].astype(np.double)
            d0 = self.du_values[ib, ic, i].astype(np.double)
            d1 = self.du_values[ib, ic, i + 1].astype(np.double)
            radial = (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * self.du * d0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * self.du * d1
            dxyz = coords - self.mol.atom_coord(ia)
            ix, iy, iz = self.cart_ixyz[iao]
            out[:, iao] = radial * dxyz[:, 0]**ix * dxyz[:, 1]**iy * dxyz[:, 2]**iz
        return out

    def eval_sph(self, coords):
        return self.eval_cart(coords).dot(mol_c2s(self.mol))


def build_radial_on_grid(plan, coords):
    '''Precompute R(ir,g) and dR/dr(ir,g) on grid for rho_gga_radial_precomp_pair.

    Layout: rad_val[ir*ngrids + g], C-contiguous float32 [nradial, ngrids].
    Hermite interpolation matches hermite_eval_* in kernels.cl.
    GPU path: OpenCLAOHermiteEvaluator.build_radial_on_grid_gpu() / build_radial_on_grid_tiled.
    '''
    coords = np.asarray(coords, dtype=np.float64)
    ngrids = coords.shape[0]
    nradial = plan.nradial
    nrad = plan.nrad
    r0 = float(plan.r0)
    du = float(plan.du)
    atom_coords = plan.atom_coords.astype(np.float64)
    rv = plan.radial_values
    du_vals = plan.radial_du_values
    rad_val = np.empty((nradial, ngrids), dtype=np.float32)
    rad_dr = np.empty_like(rad_val)
    for ir in range(nradial):
        ia = int(plan.radial_atom[ir])
        r = np.linalg.norm(coords - atom_coords[ia], axis=1)
        ui = np.log1p(r / r0) / du
        ik = np.floor(ui).astype(np.int64)
        ik = np.clip(ik, 0, nrad - 2)
        t = np.clip(ui - ik, 0.0, 1.0)
        t1m = t - 1.0  # matches hermite_map_point() in kernels.cl
        y0 = rv[ir, ik].astype(np.float64)
        y1 = rv[ir, ik + 1].astype(np.float64)
        d0 = du_vals[ir, ik].astype(np.float64)
        d1 = du_vals[ir, ik + 1].astype(np.float64)
        if getattr(plan, 'spline_order', 'cubic') == 'quintic':
            from .hermite_spline import quintic_eval, quintic_eval_du
            c0 = plan.radial_d2u_values[ir, ik].astype(np.float64)
            c1 = plan.radial_d2u_values[ir, ik + 1].astype(np.float64)
            R = quintic_eval(t, du, y0, y1, d0, d1, c0, c1)
            dR_du = quintic_eval_du(t, du, y0, y1, d0, d1, c0, c1)
        else:
            dy = y1 - y0
            R = y0 + t * t * (3.0 - 2.0 * t) * dy + t * t1m * t1m * du * d0 + t * t * t1m * du * d1
            dR_du = (6.0 * t * (1.0 - t) * dy + (3.0 * t - 1.0) * t1m * du * d0 + t * (3.0 * t - 2.0) * du * d1) / du
        rad_val[ir] = R.astype(np.float32)
        rad_dr[ir] = (dR_du / (r + r0)).astype(np.float32)
    return rad_val, rad_dr
