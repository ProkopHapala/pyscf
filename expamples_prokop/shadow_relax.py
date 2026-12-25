#!/usr/bin/env python3
"""Prototype: relaxation (FIRE) or energies with ONE SCF step per geometry, forces of the shadow functional (doc/tasks/Shadow_dynamics.md).

  E = E[D_in] + tr F[D_in] (D_out - D_in),  D_out from one diagonalization of F[D_in],  D_in = S^-1/2 P S^-1/2 with P carried from geometry to geometry
  force: ordinary formula with D_out and the eigenvalues of F[D_in] + (full only) derivative of S^-1/2 contracted with F[D_out] - F[D_in], a second Fock build

  python3 expamples_prokop/shadow_relax.py fd                         force against finite differences at an unconverged density, H2O, CPU FP64
  python3 expamples_prokop/shadow_relax.py relax METHOD FILE [XC BASIS FMAX MIX NMAX RTOL K_BACKEND COSX_CARRY GRID OUT.xyz]  METHOD: bfgs, fire (converged SCF), shadow1 (one Fock build), shadow2 (with the extra term), shadow1-bfgs, shadow2-bfgs
"""
import sys
import time

import numpy as np

from pyscf import dft, gto, lib, scf
from pyscf.scf.dm_extrapolate import DMExtrapolator


class Kernel:
    """P + K (P_out - P), K = approximate inverse Jacobian of the residual (multisecant, Anderson type) from (P, residual) pairs; Loewdin basis"""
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

    def __call__(self, x, r):
        return x + self.mix * r - ((self.A @ (self.dr @ r.ravel())) @ self.dy).reshape(r.shape)


class Shadow:
    def __init__(self, mf, full=False, mix=0.6, nmax=2, rtol=np.inf):
        self.mf, self.full, self.mix, self.rtol = mf, full, mix, rtol  # rtol: another SCF step while max |D_out - D_in| is larger
        self.carry = DMExtrapolator(nmax)
        self.weight = 0.
        self.kernel = Kernel(mix)
        self.n_fock = 0

    def fock(self, dm):
        assert abs(dm - dm.T).max() < 1e-10
        self.n_fock += 1
        mf = self.mf
        v = mf.get_veff(mf.mol, dm)
        return self.h + v, mf.energy_elec(dm, self.h, v)[0]

    def energy(self, D):
        """Shadow energy at the density matrix D; keeps orbitals"""
        mf = self.mf
        self.h, self.S = mf.get_hcore(), mf.get_ovlp()
        self.F, E = self.fock(D)
        mf.mo_energy, mf.mo_coeff = mf.eig(self.F, self.S)
        mf.mo_occ = mf.get_occ(mf.mo_energy, mf.mo_coeff)
        mf.converged, self.D, self.Do = True, np.asarray(D), np.asarray(mf.make_rdm1())
        self.res = abs(self.Do - D).max()
        return E + np.vdot(self.F, self.Do - D) + mf.energy_nuc()

    def lowdin(self):
        sh = self.carry._sh
        return sh @ self.D @ sh, sh @ (self.Do - self.D) @ sh

    def project(self, D):
        """Nearest density of doubly occupied orbitals; the orbitals make exchange as cheap as in a normal SCF"""
        n, sh, sih = self.mf.mol.nelectron // 2, self.carry._sh, self.carry._sih
        P = sh @ D @ sh
        C = sih @ np.linalg.eigh(P + P.T)[1][:, -n:]
        return lib.tag_array(2 * C @ C.T, mo_coeff=C, mo_occ=np.full(n, 2.))

    def improved(self):
        sih = self.carry._sih
        return self.project(sih @ self.kernel(*self.lowdin()) @ sih)

    def gradient(self):
        g = self.mf.nuc_grad_method()
        g.verbose = 0
        de = g.kernel()
        if self.full:
            X = self.fock(self.mf.make_rdm1())[0] - self.F
            w, u = np.linalg.eigh(self.S)
            s = w**.5
            Y = u.T @ X @ self.D @ u  # tr X dD_in, D_in = S^-1/2 P S^-1/2: d(S^-1/2) = u [-(u.T dS u) / (s_i s_j (s_i + s_j))] u.T
            A = u @ (-(Y * s + (Y * s).T) / (np.outer(s, s) * (s[:, None] + s))) @ u.T
            ds = -self.mf.mol.intor('int1e_ipovlp', comp=3)  # <d/dr mu | nu> -> d/dR
            for a, (_, _, p, q) in enumerate(self.mf.mol.aoslice_by_atom()):
                de[a] += 2 * np.einsum('xij,ij->x', ds[:, p:q], A[p:q])
        return de

    def __call__(self, mol):
        """Energy, gradient at the next geometry"""
        mf = self.mf
        if self.carry.hist:
            mf.reset(mol)
            D = self.carry.guess(mf.get_ovlp())
            self.weight = max(self.weight, abs(self.carry.weights).sum())
            e = self.energy(self.project(D))
            while self.res > self.rtol:
                e = self.energy(self.improved())
        else:  # first geometry: converged SCF, its history gives the kernel
            self.carry.guess(mf.get_ovlp())
            diis, D = scf.diis.CDIIS(), np.asarray(mf.get_init_guess())
            for i in range(40):
                e = self.energy(D)
                if self.res < .3:
                    self.kernel.add(*self.lowdin())
                if self.res < 1e-4:
                    break
                c = mf.eig(diis.update(self.S, self.D, np.asarray(self.F)), self.S)[1]
                D = mf.make_rdm1(c, mf.mo_occ)
            else:
                raise RuntimeError(f'first SCF not converged, residual {self.res:.1e}')
            self.kernel.freeze()
        self.carry.push(self.improved())
        return e, self.gradient()


def fd():
    x0 = np.array([[0, 0, 0.], [0, 1.43, 1.11], [0, -1.43, 1.11]])
    mk = lambda x: gto.M(atom=[(s, p) for s, p in zip('OHH', x)], unit='Bohr', basis='def2-svp', verbose=0)
    mf = dft.RKS(mk(x0), xc='PBE0').density_fit()
    mf.grids.level = 5
    mf.conv_tol = 1e-12
    mf.kernel()
    root = lambda S, p: (lambda w, u: (u * w**p) @ u.T)(*np.linalg.eigh(S))
    P0 = root(mf.get_ovlp(), .5) @ mf.make_rdm1() @ root(mf.get_ovlp(), .5)
    rng = np.random.default_rng(1)
    d = rng.normal(size=x0.shape)
    sh = Shadow(mf)

    def E(x):
        mf.reset(mk(x))
        r = root(mf.get_ovlp(), -.5)
        return sh.energy(r @ P0 @ r)
    for a in (0., .01, .02, .04):
        x, n, h = x0 + a * d, rng.normal(size=x0.shape), 1e-3
        ref = (E(x + h * n) - E(x - h * n)) / (2 * h)
        E(x)
        out = []
        for sh.full in (False, True):
            out.append(np.vdot(sh.gradient(), n) - ref)
        print(f'displacement {a:.2f} Bohr: residual {sh.res:.1e}, dE {ref:+.6f}, error 1 build {out[0]:+.1e}, 2 builds {out[1]:+.1e}', flush=True)


def cool(hot=76, ok=66):
    '''Wait while the GPU is hot.'''
    from subprocess import check_output
    temp = lambda: int(check_output(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader']))
    if temp() >= hot:
        while temp() > ok:
            time.sleep(3)


def relax(method, path, xc='PBE', basis='def2-svp', fmax=.01, mix=.6, nmax=2, rtol='inf', k=2, carry=0, grid=3, out=None):
    from ase.calculators.calculator import Calculator, all_changes
    from ase.io import read
    from ase.optimize import BFGS, FIRE
    from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
    HA, BOHR = 27.211386, .529177210903
    at = read(path)
    mk = lambda x: gto.M(atom=list(zip(at.get_chemical_symbols(), x.tolist())), basis=basis, verbose=0)

    def setup(coarse, carried=True):
        mf = dft.RKS(mk(at.positions), xc=xc).density_fit()
        mf.grids.level, mf.nlcgrids.level = int(grid), 1
        mf.with_df.cosx_carry = float(carry) if carried else 0
        pbe = xc in ('PBE', 'PBE0')
        apply_gpu_profile(mf, 'production_box_gemm_gto', k_backend=int(k), xc_eval=None if pbe else 'cpu', xc_coarse_level=None if pbe or not coarse else 0)
        return mf
    mf = setup(not method.startswith('shadow'))  # the coarse XC grid needs a nearly converged density
    log, pause = [], [0.]
    run = Shadow(mf, 'shadow2' in method, float(mix), int(nmax), float(rtol)) if method.startswith('shadow') else mf.nuc_grad_method().as_scanner()

    class Calc(Calculator):
        implemented_properties = ['energy', 'forces']

        def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            t = time.time()
            cool()
            pause[0] += time.time() - t
            t, n = time.time(), getattr(run, 'n_fock', 0)
            e, g = run(mk(atoms.positions))
            t = time.time() - t
            log.append((run.res, run.n_fock - n) if isinstance(run, Shadow) else (0., run.base.cycles))
            print(f'  {len(log):3d} E {e:.6f} max|F| {np.linalg.norm(g, axis=1).max() * HA / BOHR:.4f} eV/A, {log[-1][1]} builds, residual {log[-1][0]:.1e}, {t:.2f} s', flush=True)
            self.results = {'energy': e * HA, 'forces': -g * HA / BOHR}
    at.calc = Calc()
    t = time.time()
    ok = (BFGS if 'bfgs' in method else FIRE)(at, logfile=None).run(fmax=float(fmax), steps=200)
    t = time.time() - t - pause[0]
    if out:
        at.write(out)
    mf2 = setup(False, False)
    e = mf2.kernel()
    g = mf2.nuc_grad_method().kernel()
    n = run.n_fock if isinstance(run, Shadow) else sum(x[1] for x in log)
    r = [x[0] for x in log]
    w = f', largest sum |weights| {run.weight:.1f}' if isinstance(run, Shadow) else ''
    print(f'{xc} {method} mix {mix} nmax {nmax} rtol {rtol}: finished {bool(ok)}, {len(log)} geometries, {n} Fock builds, {t:.1f} s, {t/len(log)*1e3:.0f} ms per geometry | converged SCF there: E {e:.7f}, max |F| {np.linalg.norm(g, axis=1).max()*HA/BOHR:.4f} eV/A | residual max {max(r):.1e}, last {r[-1]:.1e}{w}', flush=True)
    return at


if __name__ == '__main__':
    {'fd': fd, 'relax': relax}[sys.argv[1]](*sys.argv[2:])
