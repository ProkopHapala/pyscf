'''Seminumerical exchange on the GPU (OpenCL/cosx.py) against pyscf.sgx on the same grid, density fitting and itself.'''
import os
import numpy as np
import pytest
from pyscf import dft, gto, sgx

pytest.importorskip('pyopencl')
from pyscf.OpenCL import cosx, init_device
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile

H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'
BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')


def _mol(atom, basis, charge=0, cart=False):
    return gto.M(atom=atom, basis=basis, charge=charge, spin=charge % 2, cart=cart, verbose=0)


def _mf(mol, xc, k_backend=3, levels=None, tol=1e-5):
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc).density_fit()
    mf.grids.level = mf.nlcgrids.level = 1
    mf.with_df.cosx_levels = levels
    apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval='cpu', k_backend=k_backend)
    mf.conv_tol, mf.conv_tol_grad = 1e-7, tol
    return mf


def _dm(mol):
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='PBE').density_fit()
    mf.grids.level = 0
    mf.max_cycle = 5
    mf.kernel()
    return np.array(mf.make_rdm1())


# diffuse functions, f shells, general contraction, second row, Cartesian d, one and two density matrices; 1/r, erf and both
@pytest.mark.parametrize('atom,basis,charge,cart,ops', [
    (H2O, 'def2-tzvpd', 0, False, ((1., 0.),)), (H2O, 'def2-tzvpd', 1, False, ((.2, 0.), (.8, .3))), (H2O, 'cc-pvtz', 1, False, ((1., 0.),)), (H2O, 'def2-svp', 0, True, ((1., .4),)),
    ('H 0 0 0; Cl 0 0 1.3', 'def2-tzvp', 0, False, ((.25, 0.), (-.25, .11))), (BENZENE, 'def2-svp', -1, False, ((.15, 0.), (.85, .3)))])
def test_k_vs_sgx(atom, basis, charge, cart, ops):
    init_device(quiet=True)
    mol = _mol(atom, basis, charge, cart)
    dm = _dm(mol)
    plan = cosx.CosxPlan(mol, ops, levels=(1, 1))
    ref = 0
    for f, w in ops:
        with mol.with_range_coulomb(w):
            s = sgx.SGX(mol)
            s.build(level=1)
            ref = ref + f * s.get_jk(dm, with_j=False, direct_scf_tol=1e-13)[1]
    assert abs(plan.get_k(dm) - ref).max() < 2e-5


@pytest.mark.parametrize('charge', (0, 1))
def test_chunks(monkeypatch, charge):
    '''Many small chunks and AO values that are not kept give the same K and force.'''
    init_device(quiet=True)
    mol = _mol(BENZENE, 'def2-svp', charge)
    dm = _dm(mol)
    ref = cosx.CosxPlan(mol, ((1., 0.),), levels=(1, 1))
    ref.grid(1)  # before the constants change
    monkeypatch.setattr(cosx, 'CHUNK_BYTES', 2**21)
    monkeypatch.setattr(cosx, 'PHI_BYTES', 0)
    p = cosx.CosxPlan(mol, ((1., 0.),), levels=(1, 1))
    assert len(p.grid(1).chunks) > 3 and len(ref.grid(1).chunks) == 1
    assert abs(p.get_k(dm) - ref.get_k(dm)).max() < 1e-6 and abs(p.force(dm) - ref.force(dm)).max() < 1e-6


# not benzene+-: Jahn-Teller degenerate, forces depend on the SCF convergence (3e-5) and the start decides which state is found
@pytest.mark.parametrize('atom,xc,charge', ((BENZENE, 'PBE0', 0), (H2O, 'PBE0', 1), (BENZENE, 'WB97X', 0), (BENZENE, 'HSE06', 0), (BENZENE, 'WB97M_V', 0), (H2O, 'WB97M_V', 1)))
def test_scf_two_grids(atom, xc, charge):
    '''Coarse grid + correction gives energy and forces of the fine grid; both are close to density fitting.'''
    mol = _mol(atom, 'def2-svp', charge)
    E, F = [], []
    for k, levels in ((3, None), (3, (2, 2)), (2, None)):
        mf = _mf(mol, xc, k, levels, tol=1e-5 if k == 3 else 5e-5)  # FP32 DF-K with the wB97M-V operator stalls at |g| = 1e-5 (benzene)
        E.append(mf.kernel())
        assert mf.converged
        F.append(mf.nuc_grad_method().kernel())
        if k == 3:
            assert isinstance(mf.with_df._k_plan, cosx.CosxPlan) and mf.with_df._cderi is None
    assert abs(E[0] - E[1]) < 3e-6 and abs(F[0] - F[1]).max() < 2e-5
    assert abs(E[0] - E[2]) < 5e-4 and abs(F[0] - F[2]).max() < 2e-4


def test_scanner():
    '''A new geometry gets new grids: same energy and forces as a fresh calculation.'''
    mol = _mol(H2O, 'def2-tzvp')
    scan = _mf(mol, 'PBE0').nuc_grad_method().as_scanner()
    scan(mol)
    mol2 = mol.set_geom_('O 0 0 0; H 0 .8 .6; H 0 -.757 .587', inplace=False)
    e, f = scan(mol2)
    mf = _mf(mol2, 'PBE0')
    assert abs(e - mf.kernel()) < 1e-6 and abs(f - mf.nuc_grad_method().kernel()).max() < 1e-5


def test_no_silent_fallback():
    mf = _mf(_mol(H2O, 'def2-svp'), 'PBE0')
    mf.kernel()
    with pytest.raises(NotImplementedError):
        mf.get_k()
    dm = np.array(mf.make_rdm1())
    dm[0, 1] += .1
    with pytest.raises(NotImplementedError):
        mf.with_df._k_plan.get_k(dm)


@pytest.mark.parametrize('xc,charge', (('WB97X', 0), ('PBE0', 1)))
def test_carried_correction(xc, charge, monkeypatch):
    '''Coarse grid + correction of a previous geometry: close to the final grid, and not used after a large step or for another molecule.'''
    mol = _mol(BENZENE if xc == 'WB97X' else H2O, 'def2-svp', charge)
    scan = [_mf(mol, xc) for _ in range(2)]
    scan[0].with_df.cosx_carry = .1
    levels, f = [], cosx.CosxPlan.grid
    monkeypatch.setattr(cosx.CosxPlan, 'grid', lambda self, l: (levels.append(l), f(self, l))[1])
    scan = [mf.nuc_grad_method().as_scanner() for mf in scan]
    v = np.random.default_rng(1).normal(size=(mol.natm, 3))
    v /= np.linalg.norm(v, axis=1).max()
    for step, fine in ((0, True), (.05, False), (.09, False), (.3, True), (.35, False)):
        m = mol.set_geom_(mol.atom_coords() + step * v, unit='Bohr', inplace=False)
        levels.clear()
        e, g = scan[0](m)
        assert (2 in levels) == fine and 0 in levels
        e0, g0 = scan[1](m)
        assert abs(e - e0) < 3e-5 and abs(g - g0).max() < 1e-4
    levels.clear()
    scan[0].base.with_df.cosx_force = .05  # large forces: the correction is kept over a longer distance, here .5 Bohr
    e, g = scan[0](mol.set_geom_(mol.atom_coords() - .05 * v, unit='Bohr', inplace=False))
    assert 2 not in levels and abs(g).max() > 1e-3
    scan[0](_mol(H2O, 'def2-tzvp', charge))
    assert 2 in levels
