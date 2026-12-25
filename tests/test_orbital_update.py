'''Scanner with orbital updates (scf/orbital_update.py) against diagonalization: same energies, orbitals, forces, cycles; fallbacks.'''
import os
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.scf import orbital_update

BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'


def _scanner(mol, method, update):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol) if method == 'HF' else (dft.UKS if mol.spin else dft.RKS)(mol, xc=method)
    mf = mf.density_fit()
    if method != 'HF':
        mf.grids.level = 1
    mf.conv_tol, mf.conv_tol_grad, mf.dm_extrapolation, mf.orbital_update = 1e-10, 1e-6, 6, update
    return mf.nuc_grad_method().as_scanner()


def _path(mol, step, n=4):
    v = np.random.default_rng(1).normal(size=(mol.natm, 3)) * step
    return [mol.set_geom_(mol.atom_coords() + i * v, unit='Bohr', inplace=False) for i in range(n)]


@pytest.mark.parametrize('atom,basis,charge,method', ((BENZENE, 'def2-svp', 0, 'PBE'), (H2O, 'def2-tzvp', 1, 'PBE'), (H2O, 'def2-tzvp', 0, 'HF'), (BENZENE, 'sto-3g', -1, 'HF')))
def test_same_as_diagonalization(atom, basis, charge, method):
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=charge % 2, verbose=0)
    ref, g, fast = (_scanner(mol, method, k) for k in (0, 1, 2))
    for i, m in enumerate(_path(mol, .02)):
        (e0, f0), (e1, f1), (e2, f2) = ref(m), g(m), fast(m)
        a, b, c = ref.base, g.base, fast.base
        assert a.converged and b.converged and a.cycles == b.cycles == c.cycles
        assert abs(e1 - e0) < 1e-9 and abs(e2 - e0) < 1e-9
        assert abs(f1 - f0).max() < 1e-6 and abs(f2 - f0).max() < 1e-6
        assert abs(b.mo_energy - a.mo_energy).max() < 1e-6  # also the empty ones
        F, S = b.get_fock(), b.get_ovlp()
        for C in (np.atleast_3d(b.mo_coeff.T).T, np.atleast_3d(c.mo_coeff.T).T):
            assert max(abs(x.T @ S @ x - np.eye(len(S))).max() for x in C) < 1e-10
        for f, x, e in zip(np.atleast_3d(F.T).T, np.atleast_3d(b.mo_coeff.T).T, np.atleast_2d(b.mo_energy)):
            assert abs(x.T @ f @ x - np.diag(e)).max() < 1e-4
    n = g.base._orbital_updater.counts
    assert n[0] > 3 * n[1] / 2 and n[1] <= ref.base.cycles + 12


def test_jump_and_other_molecule():
    '''Large step, other number of electrons, other molecule.'''
    mol = gto.M(atom=H2O, basis='def2-svp', verbose=0)
    ref, g = _scanner(mol, 'HF', 0), _scanner(mol, 'HF', 1)
    for m in (mol, _path(mol, .4)[1], gto.M(atom=H2O, basis='def2-svp', charge=2, verbose=0), gto.M(atom='N 0 0 0; N 0 0 1.1', basis='def2-svp', verbose=0)):
        assert abs(g(m)[0] - ref(m)[0]) < 1e-8


def test_rotate_refuses():
    rng = np.random.default_rng(0)
    e, C = np.array([-2., -1., 1., 2., 3.]), np.linalg.qr(rng.normal(size=(5, 5)))[0]
    F = C @ np.diag(e) @ C.T
    assert abs(orbital_update.rotate(F, C, e, 2, True)[0] - e).max() < 1e-12
    swapped = C @ np.diag(e[[0, 2, 1, 3, 4]]) @ C.T
    assert orbital_update.rotate(swapped, C, e, 2, True) == 'gap'
    W = rng.normal(size=(5, 5)) * 3
    assert isinstance(orbital_update.rotate(F + W + W.T, C, e, 2, True), str)


def test_not_for_rohf():
    mf = scf.ROHF(gto.M(atom=H2O, charge=1, spin=1, verbose=0))
    mf.dm_extrapolation, mf.orbital_update = 6, 1
    with pytest.raises(NotImplementedError):
        mf.as_scanner()


def test_repeated_geometry():
    '''The same geometry several times, also right at the start: no singular matrix in the extrapolation.'''
    mol = gto.M(atom=H2O, basis='def2-svp', verbose=0)
    g, m2 = _scanner(mol, 'HF', 1), _path(mol, .02)[1]
    e = [g(m)[0] for m in (mol, mol, mol, m2, m2, mol)]
    assert max(abs(e[i] - e[0]) for i in (1, 2, 5)) < 1e-9 and abs(e[3] - e[4]) < 1e-9
