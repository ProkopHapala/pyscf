'''wB97 family of functionals on the GPU in FP64 (OpenCL/wb97.cl) against libxc.'''
import os
import numpy as np
import pytest
pytest.importorskip('pyopencl')
from pyscf import dft, gto
from pyscf.OpenCL import get_queue, wb97
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile

BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'


@pytest.mark.parametrize('xc', ('WB97', 'WB97X', 'WB97X_D', 'WB97X_D3', 'WB97X_V'))
@pytest.mark.parametrize('spin', (0, 1))
def test_functional(xc, spin):
    '''Random densities 1e-9 .. 1e3 with reduced gradients 1e-3 .. 30, any polarization.'''
    rng, n = np.random.default_rng(spin), 20000
    rho = np.empty((2, 4, n))
    rho[:, 0] = 10**rng.uniform(-9, 3, n)
    rho[1, 0] *= 10**rng.uniform(-3, 0, n)
    d = rng.normal(size=(2, 3, n))
    rho[:, 1:] = d / np.linalg.norm(d, axis=1)[:, None] * (10**rng.uniform(-3, 1.5, (2, n)) * rho[:, 0]**(4 / 3))[:, None]
    if not spin:
        rho = rho[0]
    ref = dft.numint.NumInt().eval_xc_eff(xc, rho, deriv=1, xctype='GGA', spin=spin)[:2]
    exc, v = wb97.eval_xc_eff(get_queue(), xc, rho, spin)
    assert (abs(exc - ref[0]) < 1e-10 * (1 + abs(ref[0]))).all()
    assert (abs(v - ref[1]) < 1e-9 * (1 + abs(ref[1]))).all()


@pytest.mark.parametrize('spin', (0, 1))
def test_empty_points(spin):
    rho = np.zeros((2, 4, 3))
    rho[0, 0, 1], rho[:, 0, 2] = .3, -1e-9
    exc, v = wb97.eval_xc_eff(get_queue(), 'WB97X', rho if spin else rho.sum(axis=0), spin)
    assert np.isfinite(exc).all() and np.isfinite(v).all() and exc[0] == exc[2] == 0 and exc[1] < 0


@pytest.mark.parametrize('atom,charge', ((BENZENE, 0), (H2O, 1)))
def test_scf_and_force(atom, charge):
    mol = gto.M(atom=atom, basis='def2-svp', charge=charge, spin=charge, verbose=0)
    out, dm = [], None
    for xc_eval in ('cpu', None):
        mf = (dft.UKS if charge else dft.RKS)(mol, xc='WB97X').density_fit()
        mf.grids.level = 1
        apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval=xc_eval)
        assert mf._xc_gpu_plan.xc_wb97 == (xc_eval is None)
        mf.conv_tol_grad = 1e-5
        e, f = mf.kernel(), mf.nuc_grad_method().kernel()
        dm = np.asarray(mf.make_rdm1()) if dm is None else dm
        plan = mf._xc_gpu_plan
        exc, v = (plan.nr_uks_hermite_onthefly if charge else plan.nr_rks_hermite_onthefly)(dm)[1:]
        out.append((e, f, exc, np.asarray(v)))
    (e0, f0, x0, v0), (e, f, x, v) = out
    assert abs(x - x0) < 1e-10 and abs(v - v0).max() < 1e-6  # same density
    assert abs(e - e0) < 1e-6 and abs(f - f0).max() < 1e-5  # where the FP32 SCF stops differs


def test_other_functionals_refused():
    assert wb97.func_id('WB97X') == 464 and wb97.func_id('WB97M_V') is wb97.func_id('PBE0') is wb97.func_id('.5*WB97X') is None
    mf = dft.RKS(gto.M(atom=H2O, basis='sto-3g', verbose=0), xc='B3LYP').density_fit()
    with pytest.raises(ValueError, match='wB97 family'):
        apply_gpu_profile(mf, 'production_box_gemm_gto')


@pytest.mark.parametrize('nlc_level', (1, 0))
def test_with_vv10(nlc_level):
    '''wB97X-V: VV10 on the XC grid (density on the host) and on a grid of its own.'''
    mol, out, dm = gto.M(atom=H2O, basis='def2-svp', verbose=0), [], None
    for xc_eval in ('cpu', None):
        mf = dft.RKS(mol, xc='WB97X_V').density_fit()
        mf.grids.level, mf.nlcgrids.level, mf.nlcgrids.prune = 1, nlc_level, mf.grids.prune
        apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval=xc_eval)
        dm = mf.get_init_guess() if dm is None else dm
        plan = mf._xc_gpu_plan
        assert plan._wb97_on_buffers() == (xc_eval is None and nlc_level == 0)
        out.append(plan.nr_rks_hermite_onthefly(np.asarray(dm))[1:])
    assert abs(out[0][0] - out[1][0]) < 1e-9 and abs(out[0][1] - out[1][1]).max() < 1e-6
