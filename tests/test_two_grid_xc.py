'''XC on a coarse grid with a fine grid correction (OpenCL/two_grid.py) against the fine grid alone.'''
import os
import numpy as np
import pytest
from pyscf import dft, gto

pytest.importorskip('pyopencl')
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
from pyscf.OpenCL.two_grid import TwoGridXC

H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'
BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')


def _mf(atom, xc, charge=0, coarse=0, basis='def2-svp'):
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=charge % 2, verbose=0)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc).density_fit()
    mf.grids.level, mf.nlcgrids.level = 3, 1
    apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval=None if xc in ('PBE', 'PBE0') else 'cpu', xc_coarse_level=coarse)
    return mf


@pytest.mark.parametrize('atom,xc,charge', ((BENZENE, 'PBE', 0), (BENZENE, 'PBE0', 0), (H2O, 'PBE0', 1), (H2O, 'r2SCAN', 0), (BENZENE, 'WB97M_V', 0), (H2O, 'WB97M_V', 1)))
def test_scf(atom, xc, charge):
    E, F = [], []
    for coarse in (0, None):
        mf = _mf(atom, xc, charge, coarse)
        E.append(mf.kernel())
        F.append(mf.nuc_grad_method().kernel())
        assert mf.converged
        if coarse == 0:
            p = mf._xc_gpu_plan
            assert isinstance(p, TwoGridXC) and p.corr is not None and p.n_fine <= 2 and p.coarse.ngrids < .4 * p.fine.ngrids
    assert abs(E[0] - E[1]) < 5e-6 and abs(F[0] - F[1]).max() < 4e-5


@pytest.mark.parametrize('charge', (0, 1))
def test_expansion(charge):
    '''At D* energy and potential are those of the fine grid; near D* the error of both is much smaller than that of the coarse grid.'''
    mf = _mf(H2O, 'PBE', charge)
    mf.kernel()
    p = mf._xc_gpu_plan
    f = 'nr_uks_hermite_onthefly' if charge else 'nr_rks_hermite_onthefly'
    dm = np.array(mf.make_rdm1())
    p.last = p.corr = None
    e, v = getattr(p, f)(dm)[1:]
    e1, v1 = getattr(p.fine, f)(dm)[1:]
    assert p.n_fine == 2 and abs(e - e1) < 2e-6 and abs(v - v1).max() < 2e-6
    d = np.random.default_rng(1).normal(size=dm.shape) * 2e-3
    dm2 = dm + d + d.swapaxes(-1, -2)
    e, v = getattr(p, f)(dm2)[1:]
    e1, v1 = getattr(p.fine, f)(dm2)[1:]
    ec, vc = getattr(p.coarse, f)(dm2)[1:]
    assert p.n_fine == 2 and abs(e - e1) < .2 * abs(ec - e1) and abs(v - v1).max() < .2 * abs(vc - v1).max()


def test_scanner():
    '''New geometry: both grids are rebuilt, the extrapolated density is corrected in the first cycle.'''
    scan = _mf(BENZENE, 'PBE0').nuc_grad_method().as_scanner()
    mol = scan.mol
    x = mol.atom_coords()
    for i in range(3):
        mol2 = mol.set_geom_(x + .004 * i * np.eye(12, 3), unit='Bohr', inplace=False)
        e, f = scan(mol2)
    assert isinstance(scan.base._xc_gpu_plan, TwoGridXC) and scan.base._xc_gpu_plan.fine.mol is scan.base.mol
    mf = _mf(mol2.atom, 'PBE0', coarse=None)
    mf.mol.set_geom_(x + .008 * np.eye(12, 3), unit='Bohr')
    mf.reset(mf.mol)
    assert abs(e - mf.kernel()) < 5e-6 and abs(f - mf.nuc_grad_method().kernel()).max() < 4e-5
