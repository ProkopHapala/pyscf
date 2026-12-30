'''End-to-end GPU GPW (GTH pseudopotential + 2-level uniform rectangular grid) for PySCF RKS.

Usage:
    mol = gto.M(atom=..., basis='gth-dzvp', pseudo='gth-pbe')
    mf = dft.RKS(mol, xc='PBE')            # or 'B3LYP', 'WB97X', 'WB97X-V', 'PBE0'
    apply_gpw_gpu(mf)                      # or apply_gpu_profile(mf, 'gpw')
    e = mf.kernel()
    de = mf.nuc_grad_method().kernel()
    # Scanners, relaxation & MD:
    #   scan = mf.nuc_grad_method().as_scanner()
    #   scan = ShadowScanner(mf)   /   ShadowMD(mf)

Design: doc/tasks/Uniform_grid_GPW_GPU.md
'''
from types import MethodType, SimpleNamespace
import numpy as np

from pyscf import grad, lib
from pyscf.data import nist
from pyscf.gto import pp_int
from pyscf.OpenCL.gpw_grid import GPWGridChainGPU
from pyscf.OpenCL.gpw_proj import GPWProjectorGPU

BOHR = nist.BOHR


def _box_for_mol(coords, hc, vac_bohr, pad_bohr=0.0):
    cmin, cmax = coords.min(0) - (vac_bohr + pad_bohr), coords.max(0) + (vac_bohr + pad_bohr)
    Nc = tuple(int(np.ceil((cmax[i] - cmin[i]) / hc)) for i in range(3))
    origin_c = 0.5 * (cmin + cmax) - 0.5 * (np.array(Nc) - 1) * hc
    return Nc, origin_c


class GPWPlan:
    '''GPU 2-level uniform-grid GPW engine attached to a PySCF RKS object.'''

    def __init__(self, mf, h=0.18, vacuum=4.0, r_ion=0.7, alpha_cut=1.3, remove_moment=9, fd_order=3,
                 r_skin=0.2, eps_smooth=2e-5, eps_tight=2e-5, k_backend=3, cosx_carry=0.0, cosx_levels=None,
                 max_workspace_mb=512.0, vbar_on_grid=True):
        mol = mf.mol
        if not mol._pseudo:
            raise ValueError('GPW requires a pseudopotential (e.g. pseudo="gth-pbe")')
        if mol.spin != 0:
            raise NotImplementedError('GPW GPU currently supports closed-shell RKS (spin=0) only')
        self.mf = mf
        self.mol = mol
        self.xc = mf.xc
        self.h_ang = float(h)
        self.vacuum_ang = float(vacuum)
        self.r_ion = float(r_ion)
        self.alpha_cut = float(alpha_cut)
        self.remove_moment = int(remove_moment)
        self.fd_order = int(fd_order)
        self.r_skin = float(r_skin)
        self.eps_smooth = float(eps_smooth)
        self.eps_tight = float(eps_tight)
        self.k_backend = int(k_backend)
        self.cosx_carry = float(cosx_carry)
        self.cosx_levels = cosx_levels
        self.max_workspace_mb = float(max_workspace_mb)
        self.vbar_on_grid = bool(vbar_on_grid)

        self.hc = self.h_ang / BOHR
        self.vac_bohr = self.vacuum_ang / BOHR
        self.omega, self.alpha, self.hyb = mf._numint.rsh_and_hybrid_coeff(self.xc, spin=mol.spin)
        self.is_hybrid = abs(self.hyb) > 1e-10 or abs(self.alpha) > 1e-10
        self._cosx = None
        self._cosx_corr = {}
        self.cosx_force = 0.0
        self._last_dm = None
        self._geom_sig = None

        self._build_grid_and_proj(mol)
        self.set_geometry(mol, initial=True)

    def _mol_sig(self, mol):
        return (mol.nelec, mol.elements, mol.cart, mol._bas.tobytes(), mol._env[mol._bas[:, 5].min():].tobytes())

    def _build_grid_and_proj(self, mol):
        R = mol.atom_coords()
        # Extra 0.5 Bohr box margin so MD/relaxation keeps the same fixed uniform grid without recentering
        Nc, origin_c = _box_for_mol(R, self.hc, self.vac_bohr, pad_bohr=0.5)
        self.Nc, self.origin_c = Nc, origin_c
        self.box_lo = origin_c
        self.box_hi = origin_c + (np.array(Nc) - 1) * self.hc
        self.grid = GPWGridChainGPU(Nc, origin_c, self.hc, xc=self.xc, r_ion=self.r_ion,
                                    remove_moment=self.remove_moment, fd_order=self.fd_order, charge=mol.charge)
        self.proj = GPWProjectorGPU(mol, Nc, origin_c, self.hc, alpha_cut=self.alpha_cut, r_skin=self.r_skin,
                                    eps_smooth=self.eps_smooth, eps_tight=self.eps_tight,
                                    max_workspace_mb=self.max_workspace_mb)
        self._geom_sig = self._mol_sig(mol)

    def _get_cosx(self):
        if not self.is_hybrid or self.k_backend != 3:
            return None
        from pyscf.OpenCL.cosx import CosxPlan, CARRY_FORCE, LEVELS
        from pyscf.OpenCL.df_k import k_operators
        ops = k_operators(self.mf)
        levels = tuple(self.cosx_levels or LEVELS)
        if self._cosx is None or self._cosx.mol is not self.mol or self._cosx.ops != ops or self._cosx.levels != levels:
            p = CosxPlan(self.mol, ops, levels)
            if self.cosx_carry:
                m = self.mol
                p.carry = self._cosx_corr
                p.carry_max = max(self.cosx_carry, CARRY_FORCE * self.cosx_force)
                p.key = (ops, p.levels, m.nelec, m.cart, m._bas.tobytes(), m._env[m.nbas and m._bas[:, 5].min():].tobytes())
            self._cosx = p
        return self._cosx

    def set_geometry(self, mol, initial=False):
        self.mol = mol
        R = mol.atom_coords()
        # Rebuild grid only if basis/elements changed or an atom drifted closer than 0.85 * vac_bohr to box boundary
        min_margin = min(float((R - self.box_lo).min()), float((self.box_hi - R).max()))
        if not initial and (self._mol_sig(mol) != self._geom_sig or min_margin < 0.85 * self.vac_bohr):
            self._build_grid_and_proj(mol)
        elif not initial:
            self.proj.mol = mol
            self.proj.set_positions(R)
        vloc_params = None
        if self.vbar_on_grid:
            vloc_params = np.zeros((mol.natm, 8), dtype=np.float64)
            for ia in range(mol.natm):
                symb = mol.atom_symbol(ia)
                if symb in mol._pseudo and mol.atom_charge(ia) != 0:
                    rloc, nexp, cexp = mol._pseudo[symb][1:4]
                    vloc_params[ia, 0] = rloc
                    for k in range(min(nexp, 4)):
                        vloc_params[ia, 1 + k] = cexp[k]
            self.hcore_short = pp_int.get_hcore_vnl(mol)
        else:
            self.hcore_short = pp_int.get_hcore_short(mol, self.r_ion)
        self.grid.set_atoms(R, mol.atom_charges(), vloc_params=vloc_params)
        self.e_self = pp_int.e_self_ion(mol, self.r_ion)
        self.e_ovlp, self.g_ovlp = pp_int.e_ovlp_and_grad(mol, self.r_ion)
        self._last_dm = None
        self._cosx = None

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        if mol is not None and mol is not self.mol:
            self.set_geometry(mol)
        if dm is None:
            dm = self.mf.make_rdm1()
        dm_arr = np.asarray(dm, dtype=np.float64)
        self.proj.project_density(dm_arr, self.grid, write_X=False)
        e_es_int, e_xc = self.grid.solve_from_rho_f()
        V = self.proj.assemble_vmat(self.grid)
        ecoul = e_es_int - self.e_self + self.e_ovlp + self.grid.last_e_vbar
        exc = e_xc
        self._last_dm = dm_arr.copy()

        if self.is_hybrid:
            if self.k_backend == 3:
                vk = self._get_cosx().get_k(dm_arr)
            elif self.k_backend == 1:
                vk = self.mf.get_k(self.mol, dm_arr, hermi=hermi) * self.hyb
                if abs(self.omega) > 1e-10:
                    vk += self.mf.get_k(self.mol, dm_arr, hermi=hermi, omega=self.omega) * (self.alpha - self.hyb)
            else:
                raise NotImplementedError(f'GPW supports k_backend=3 (GPU COSX) or 1 (CPU exact K); got {self.k_backend}')
            V = V - 0.5 * vk
            exc += -0.25 * float(np.einsum('ij,ji', dm_arr, vk))
        return lib.tag_array(V, ecoul=ecoul, exc=exc, vj=None, vk=None)

    def grad(self, mf=None, mo_energy=None, mo_coeff=None, mo_occ=None):
        mf = mf or self.mf
        mol = mf.mol
        if mol is not self.mol:
            self.set_geometry(mol)
        if mo_energy is None: mo_energy = mf.mo_energy
        if mo_coeff is None: mo_coeff = mf.mo_coeff
        if mo_occ is None: mo_occ = mf.mo_occ
        dm = np.asarray(mf.make_rdm1(mo_coeff, mo_occ), dtype=np.float64)

        # Reuse grid potential from last SCF step if DM already converged (< 1e-6); otherwise evaluate once with write_X=True
        same_dm = self._last_dm is not None and np.max(np.abs(dm - self._last_dm)) < 1e-6
        if not same_dm:
            self.proj.project_density(dm, self.grid, write_X=True)
            self.grid.solve_from_rho_f()
            self._last_dm = dm.copy()

        h_grad = pp_int.hcore_vnl_grad(mol, dm) if self.vbar_on_grid else pp_int.hcore_short_grad(mol, dm, self.r_ion)
        de = self.g_ovlp + h_grad
        de += self.proj.compute_pot_force(dm, self.grid)
        de += self.grid.force_rho_ion()

        # Pulay term: -2 tr(W dS/dR)
        dme0 = grad.rhf.make_rdm1e(mo_energy, mo_coeff, mo_occ)
        s1 = -mol.intor('int1e_ipovlp', comp=3)
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[ia] -= 2.0 * np.einsum('xij,ij->x', s1[:, p0:p1], dme0[p0:p1])

        # Exact exchange force for hybrids
        if self.is_hybrid:
            if self.k_backend == 3:
                de += self._get_cosx().force(dm)
            elif self.k_backend == 1:
                vk1 = grad.rhf.get_k(mol, dm) * self.hyb
                if abs(self.omega) > 1e-10:
                    with mol.with_range_coulomb(self.omega):
                        vk1 += grad.rhf.get_k(mol, dm) * (self.alpha - self.hyb)
                for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
                    de[ia] += -np.einsum('xij,ij->x', vk1[:, p0:p1], dm[p0:p1])
        return de


class GPWGradients(grad.rhf.Gradients):
    '''Gradients class for GPW-wired RKS (compatible with kernel(), as_scanner(), ShadowScanner, ShadowMD).'''

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        de = self.base._gpw_plan.grad(self.base, mo_energy=mo_energy, mo_coeff=mo_coeff, mo_occ=mo_occ)
        if atmlst is not None:
            de = de[atmlst]
        self.de = de
        return de


class _GPWMixin:
    '''Mixin for PySCF RKS so as_scanner() / GradScanner / ShadowScanner inherit GPW methods cleanly.'''

    def _gpw_sync(self, mol=None):
        m = self.mol if mol is None else mol
        p = self._gpw_plan
        p.mf = self
        if hasattr(self, 'with_df') and hasattr(self.with_df, 'cosx_force'):
            p.cosx_force = self.with_df.cosx_force
        if m is not p.mol:
            p.set_geometry(m)
        return p

    def get_hcore(self, mol=None):
        return self._gpw_sync(mol).hcore_short

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        p = self._gpw_sync(mol)
        return p.get_veff(mol=p.mol, dm=dm, dm_last=dm_last, vhf_last=vhf_last, hermi=hermi)

    def energy_nuc(self):
        return 0.0

    def nuc_grad_method(self):
        return GPWGradients(self)

    def reset(self, mol=None):
        super().reset(mol)
        if mol is not None:
            self._gpw_sync(mol)
        return self


_GPW_CLASSES = {}


def apply_gpw_gpu(mf, h=0.18, vacuum=4.0, r_ion=0.7, alpha_cut=1.3, remove_moment=9, fd_order=3,
                  r_skin=0.2, eps_smooth=2e-5, eps_tight=2e-5, k_backend=3, cosx_carry=0.0, cosx_levels=None,
                  max_workspace_mb=512.0, vbar_on_grid=True, keep_scf_kw=False):
    '''Attach GPU 2-level uniform-grid GPW to a PySCF RKS object (supports PBE, B3LYP, wB97X, wB97X-V, PBE0).'''
    from pyscf.OpenCL.gpu_profiles import BOX_SCF_KW, apply_scf_kw
    if not keep_scf_kw:
        apply_scf_kw(mf, BOX_SCF_KW)
    plan = GPWPlan(mf, h=h, vacuum=vacuum, r_ion=r_ion, alpha_cut=alpha_cut, remove_moment=remove_moment,
                   fd_order=fd_order, r_skin=r_skin, eps_smooth=eps_smooth, eps_tight=eps_tight,
                   k_backend=k_backend, cosx_carry=cosx_carry, cosx_levels=cosx_levels,
                   max_workspace_mb=max_workspace_mb, vbar_on_grid=vbar_on_grid)
    mf._gpw_plan = plan
    base_cls = type(mf)
    if not issubclass(base_cls, _GPWMixin):
        cls = _GPW_CLASSES.get(base_cls)
        if cls is None:
            cls = type(f'GPW{base_cls.__name__}', (_GPWMixin, base_cls), {})
            _GPW_CLASSES[base_cls] = cls
        mf.__class__ = cls
    if not hasattr(mf, 'with_df'):
        mf.with_df = SimpleNamespace(cosx_force=0.0)
    return mf
