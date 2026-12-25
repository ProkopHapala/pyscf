'''ShadowScanner (scf/shadow.py): about one SCF cycle per geometry against converged SCF.'''
import os
import numpy as np
import pytest
from pyscf import dft, gto, md, scf
from pyscf.scf.shadow import ShadowMD, ShadowScanner

BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'


def _mf(mol, method='HF', gpu=None):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol) if method == 'HF' else (dft.UKS if mol.spin else dft.RKS)(mol, xc=method)
    mf = mf.density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-6
    if method != 'HF':
        mf.grids.level = 1
    if gpu:
        from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
        apply_gpu_profile(mf, 'production_box_gemm_gto', k_backend=gpu)
        mf.conv_tol_grad = 1e-5
    return mf


def _path(mol, step, n, seed=1):
    v = np.random.default_rng(seed).normal(size=(mol.natm, 3)) * step
    return [mol.set_geom_(mol.atom_coords() + i * v, unit='Bohr', inplace=False) for i in range(n)]


@pytest.mark.parametrize('atom,basis,charge,method,gpu', ((H2O, 'def2-svp', 0, 'HF', None), (H2O, 'def2-svp', 1, 'PBE0', None), (BENZENE, 'def2-svp', 0, 'PBE0', 3), (BENZENE, 'def2-svp', 0, 'PBE0', 2), (H2O, 'def2-tzvp', 1, 'PBE0', 2)))
def test_against_converged(atom, basis, charge, method, gpu):
    if gpu:
        pytest.importorskip('pyopencl')
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=charge, verbose=0)
    ref, scan = _mf(mol, method, gpu).nuc_grad_method().as_scanner(), ShadowScanner(_mf(mol, method, gpu))
    path = _path(mol, .01, 5)
    for i, m in enumerate(path):
        e, f = scan(m)
        if i:
            assert scan.mf.cycles <= 3
        e0, f0 = ref(m)
        assert abs(e - e0) < 2e-4 and abs(f - f0).max() < 6e-3 and scan.res <= scan.max_residual
    assert scan.n_scf == 1
    e, f = scan(path[-1], max_residual=2e-5 if gpu else 1e-6)
    assert abs(e - e0) < (2e-6 if gpu else 1e-9) and abs(f - f0).max() < (2e-5 if gpu else 1e-6)


def test_second_order():
    '''Error of the energy falls with the square of the residual.'''
    mol = gto.M(atom=H2O, basis='def2-svp', verbose=0)
    mf = _mf(mol)
    e0 = mf.kernel()
    D, s = mf.make_rdm1(), ShadowScanner(mf)
    s(mol)
    X = np.random.default_rng(0).normal(size=D.shape)
    err = []
    for h in (1e-2, 1e-3):
        s.energy(np.asarray(D) + h * (X + X.T) / 10)
        err.append(abs(mf.e_tot - e0) / s.res**2)
    assert .3 < err[0] / err[1] < 3


def test_jump_and_other_molecule():
    mol = gto.M(atom=H2O, basis='def2-svp', verbose=0)
    scan = ShadowScanner(_mf(mol))
    mols = (mol, _path(mol, .3, 2)[1], gto.M(atom=H2O, basis='def2-svp', charge=2, verbose=0), gto.M(atom='N 0 0 0; N 0 0 1.1', basis='def2-svp', verbose=0), mol)
    for m in mols:
        assert abs(scan(m, max_residual=1e-6)[0] - _mf(m).kernel()) < 1e-8
    assert scan.n_scf >= 4
    assert abs(scan(mol.atom_coords(unit='Ang') + [[0, 0, 0], [0, 0, .01], [0, 0, 0]], max_residual=1e-6)[0] - _mf(mol.set_geom_(mol.atom_coords(unit='Ang') + [[0, 0, 0], [0, 0, .01], [0, 0, 0]], inplace=False)).kernel()) < 1e-8


@pytest.mark.parametrize('charge', (0, 1))
def test_relaxation(charge):
    pytest.importorskip('scipy')
    from scipy.optimize import minimize
    mol = gto.M(atom='O 0 0 0; H 0 .8 .5; H 0 -.7 .65', basis='def2-svp', charge=charge, spin=charge, verbose=0)
    R = []
    for scan in (_mf(mol).nuc_grad_method().as_scanner(), ShadowScanner(_mf(mol))):
        f = lambda x: (lambda e, g: (e, g.ravel()))(*scan(mol.set_geom_(x.reshape(-1, 3), unit='Bohr', inplace=False)))
        x = minimize(f, mol.atom_coords().ravel(), jac=True, method='BFGS', options={'gtol': 1e-4}).x.reshape(-1, 3)
        R.append([np.linalg.norm(x[i] - x[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
    assert abs(np.subtract(*R)).max() < 2e-3


def test_refuses():
    with pytest.raises(NotImplementedError):
        ShadowScanner(scf.ROHF(gto.M(atom=H2O, charge=1, spin=1, verbose=0)))


@pytest.mark.parametrize('charge,method,gpu,steps', ((0, 'HF', None, 150), (1, 'HF', None, 150), (0, 'PBE0', 2, 100)))
def test_md_energy_conservation(charge, method, gpu, steps):
    '''NVE with one SCF cycle per step: no drift, energies near a converged SCF, one Fock build per step.'''
    if gpu:
        pytest.importorskip('pyopencl')
    mol = gto.M(atom=H2O, basis='def2-svp', charge=charge, spin=charge, verbose=0)
    scan, E, res, builds = ShadowMD(_mf(mol, method, gpu)), [], [], []
    if gpu:
        scan.mf.grids.level = 3
        scan.mf.reset(mol)
    v = np.random.default_rng(1).normal(size=(3, 3)) * np.sqrt(300 * 3.1668e-6 / (mol.atom_mass_list(isotope_avg=True)[:, None] * 1822.9))
    it = md.NVE(scan, dt=20, steps=steps, veloc=v, verbose=0, stdout=open(os.devnull, 'w'))
    it.callback = lambda env: (E.append(env['self'].epot + env['self'].ekin), res.append(scan.res), builds.append(scan.n_fock))
    it.kernel()
    assert (np.diff(builds[8:]) == 1).all()  # the first 6 geometries are converged
    e = scan(scan.mol)[0]
    E, k = np.array(E[8:]), steps // 4
    assert max(res) < .1
    assert abs(E[-k:].mean() - E[:k].mean()) < 1e-4 and E.std() < 2e-4
    assert abs(e - _mf(scan.mol, method, None).kernel()) < 5e-3


def test_md_refuses_jump():
    mol = gto.M(atom=H2O, basis='def2-svp', verbose=0)
    scan, path = ShadowMD(_mf(mol)), _path(mol, .01, 8)
    for m in path[:7]:
        scan(m)
    with pytest.raises(RuntimeError, match='ShadowMD'):
        scan(mol.set_geom_(mol.atom_coords() * 1.6, unit='Bohr', inplace=False))
