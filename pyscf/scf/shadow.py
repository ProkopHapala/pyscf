'''Energies and forces for relaxation with about one SCF cycle per geometry.

    scan = ShadowScanner(mf)                    # RKS, RHF, UKS, UHF; mf set up as usual (GPU profile, density fitting)
    e, de = scan(mol)                           # or scan(coordinates in the unit of mol); same results as mf.nuc_grad_method().as_scanner(), approximate
    e, de = scan(mol, max_residual=1e-4)        # practically converged: final energies

  E = E[D_in] + tr F[D_in] (D_out - D_in),  D_out from the diagonalization of F[D_in];  forces: ordinary formula with D_out and the eigenvalues of F[D_in]
D_in is carried from geometry to geometry as S^1/2 D S^1/2, improved with an approximate inverse Jacobian from the SCF of the first geometry.
The error of the energy is of second order in the residual D_out - D_in and vanishes when the atoms come to rest. While the residual is larger than
max_residual (large steps) more cycles are done. A full SCF is done for the first geometry, for another molecule and if the cycles do not converge.
Needs a gap and integer occupations. Not for MD: without a second Fock build the forces are not exactly the derivative of E, energy drift is not tested.
Background: doc/tasks/Shadow_dynamics.md
'''
import numpy as np
from pyscf import gto, lib
from pyscf.lib import logger
from pyscf.scf import diis, hf, rohf, uhf
from pyscf.scf.dm_extrapolate import DMExtrapolator, dot


class Kernel:
    '''x + K r, K = approximate inverse Jacobian of the residual r(x) (multisecant, Anderson type) from (x, r) pairs.'''
    def __init__(self, mix, reg=1e-3):
        self.mix, self.reg, self.x, self.r = mix, reg, [], []

    def add(self, x, r):
        self.x.append(x.ravel())
        self.r.append(r.ravel())

    def freeze(self):
        dx, self.dr = np.diff(self.x, axis=0), np.diff(self.r, axis=0)
        n = np.linalg.norm(self.dr, axis=1)[:, None]
        self.dr = self.dr / n
        self.dy = dx / n + self.mix * self.dr
        self.A = np.linalg.inv(self.dr @ self.dr.T + self.reg * np.eye(len(n)))
        self.x = self.r = None

    def __call__(self, x, r):
        return x + self.mix * r - ((self.A @ (self.dr @ r.ravel())) @ self.dy).reshape(r.shape)


class ShadowScanner:
    MAX_CYCLES = 15  # cycles at one geometry before a full SCF is done

    def __init__(self, mf, max_residual=.03, mix=.4, nmax=2):
        if not isinstance(mf, (hf.RHF, uhf.UHF)) or isinstance(mf, rohf.ROHF):
            raise NotImplementedError(f'ShadowScanner for {type(mf).__name__}')
        self.mf, self.max_residual, self.mix, self.nmax = mf, max_residual, mix, nmax
        self.f = 1 if isinstance(mf, uhf.UHF) else 2  # electrons per orbital
        self.key = None
        self.n_fock = self.n_scf = 0  # Fock builds, full SCFs

    @property
    def mol(self):
        return self.mf.mol

    @property
    def converged(self):  # residual below max_residual; otherwise an exception was raised
        return self.mf.converged

    def fock(self, D):
        self.n_fock += 1
        mf = self.mf
        v = mf.get_veff(mf.mol, D)
        return self.h + v, mf.energy_elec(D, self.h, v)[0]

    def energy(self, D):
        '''Energy at the density matrix D; sets the orbitals of mf, D_out and the residual max|D_out - D|.'''
        mf = self.mf
        self.h, self.S = mf.get_hcore(), mf.get_ovlp()
        self.F, E = self.fock(D)
        mf.mo_energy, mf.mo_coeff = mf.eig(self.F, self.S)
        mf.mo_occ = mf.get_occ(mf.mo_energy, mf.mo_coeff)
        if not np.isin(mf.mo_occ, (0, self.f)).all():
            raise NotImplementedError('ShadowScanner: fractional occupations')
        self.D, self.Do = np.asarray(D), np.asarray(mf.make_rdm1())
        self.res = abs(self.Do - self.D).max()
        mf.converged, mf.e_tot = True, E + np.vdot(self.F, self.Do - self.D) + mf.energy_nuc()
        return mf.e_tot

    def lowdin(self):
        sh = self.carry._sh
        return dot(sh, self.D, sh), dot(sh, self.Do - self.D, sh)

    def project(self, D):
        '''Nearest density matrix of integer occupations, with its orbitals (exchange from occupied orbitals needs them).'''
        sh, sih, nocc = self.carry._sh, self.carry._sih, self.mf.mol.nelec
        C, occ = [], []
        for P, n in zip(np.reshape(dot(sh, D, sh), (-1, *sh.shape)), nocc):
            C.append(dot(sih, np.linalg.eigh(-P - P.T)[1]))
            occ.append(np.where(np.arange(len(sh)) < n, float(self.f), 0.))
        D = np.array([self.f * dot(c[:, :n], c[:, :n].T) for c, n in zip(C, nocc)])
        D, C, occ = (D, np.array(C), np.array(occ)) if self.f == 1 else (D[0], C[0], occ[0])
        return lib.tag_array(D, mo_coeff=C, mo_occ=occ)

    def improved(self):
        sih = self.carry._sih
        return self.project(dot(sih, self.kernel(*self.lowdin()), sih))

    def _scf(self, D, tol=1e-4, max_cycle=60):
        '''Full SCF from D; its densities and residuals give the kernel.'''
        self.n_scf += 1
        mf, acc, kernel = self.mf, diis.CDIIS(), Kernel(self.mix)
        for _ in range(max_cycle):
            e = self.energy(D)
            if self.res < .3:
                kernel.add(*self.lowdin())
            if self.res < tol and len(kernel.x) > 2:
                break
            D = mf.make_rdm1(mf.eig(acc.update(self.S, self.D, np.asarray(self.F)), self.S)[1], mf.mo_occ)
        else:
            raise RuntimeError(f'ShadowScanner: SCF not converged, residual {self.res:.1e}')
        kernel.freeze()
        self.kernel = kernel
        return e

    def gradient(self):
        g = self.mf.nuc_grad_method()
        g.verbose = 0
        return g.kernel()

    def __call__(self, mol_or_geom, max_residual=None):
        mf, tol = self.mf, max_residual or self.max_residual
        mol = mol_or_geom if isinstance(mol_or_geom, gto.MoleBase) else mf.mol.set_geom_(mol_or_geom, inplace=False)
        key = mol.nelec, mol.elements, mol._bas.tobytes(), mol._env[mol._bas[:, gto.PTR_EXP].min():].tobytes()
        first = key != self.key
        if first:
            self.carry, self.key = DMExtrapolator(self.nmax), key
        mf.reset(mol)
        D, n0, scf0 = self.carry.guess(mf.get_ovlp()), self.n_fock, self.n_scf
        if D is None:
            e = self._scf(mf.get_init_guess())
        else:
            e = self.energy(self.project(D))
        for _ in range(self.MAX_CYCLES):
            if self.res <= tol:
                break
            e = self.energy(self.improved())
        else:
            logger.info(mf, 'ShadowScanner: residual %.1e after %d cycles, full SCF', self.res, self.MAX_CYCLES)
            e = self._scf(self.Do, tol=min(tol, 1e-4))
        self.carry.push_lowdin(self.kernel(*self.lowdin()))
        mf.cycles = self.n_fock - n0
        logger.info(mf, 'ShadowScanner: E= %.10g  residual %.1e  %d Fock builds%s', e, self.res, mf.cycles, ', full SCF' if self.n_scf > scf0 else '')
        return e, self.gradient()
