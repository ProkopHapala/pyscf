'''Meta-GGA (tau) and VV10 on the GPU against the FP64 CPU code: wB97M-V and others, RKS and UKS, matrices, SCF and forces.'''
import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft import numint
from pyscf.grad import rks as rks_grad, uks as uks_grad

pytest.importorskip('pyopencl')
from pyscf.OpenCL import vv10, xc_grid
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, get_profile

PROFILE = 'production_box_gemm_gto'
KW = get_profile(PROFILE)['setup_kw']
H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'


def _mf(basis, spin=0, xc='PBE', level=1, nlc_level=1):
    mol = gto.M(atom=H2O, basis=basis, spin=spin, charge=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc).density_fit()
    mf.grids.level, mf.nlcgrids.level = level, nlc_level
    return mf


@pytest.fixture(scope='module', params=[('def2-svp', 0), ('def2-tzvpd', 0), ('def2-tzvpd', 1)], ids=lambda p: f'{p[0]}-spin{p[1]}')
def state(request):
    mf = _mf(*request.param)
    mf.max_cycle = 4
    mf.kernel()
    return mf, np.asarray(mf.make_rdm1())


def _atom_force(mol, v, dm):
    return np.array([2 * np.einsum('xij,ij->x', v[:, a:b], dm[a:b]) for a, b in mol.aoslice_by_atom()[:, 2:]])


@pytest.mark.parametrize('xc', ['PBE', 'TPSS', 'R2SCAN', 'M06L', 'B97M_V', 'WB97M_V'])
def test_matrix_and_force(state, xc):
    '''E, Vxc and XC force for a fixed density. PBE runs in FP32 on the GPU: diffuse functions need its potential also at rho < 4e-7.'''
    mf, dm = state
    mol, g, ni, uks = mf.mol, mf.grids, mf._numint, dm.ndim == 3
    plan = xc_grid.setup_xc_grid_gpu(mol, g, xc, **{**KW, 'xc_eval': 'gpu' if xc == 'PBE' else 'cpu'})
    _, e, v = (ni.nr_uks if uks else ni.nr_rks)(mol, g, xc, dm)
    vg = (uks_grad if uks else rks_grad).get_vxc(ni, mol, g, xc, dm)[1]
    f = _atom_force(mol, vg[0], dm[0]) + _atom_force(mol, vg[1], dm[1]) if uks else _atom_force(mol, vg, dm)
    if ni.libxc.is_nlc(xc):
        plan.setup_nlc(g, xc)
        dt = dm[0] + dm[1] if uks else dm
        _, enlc, vnlc = ni.nr_nlc_vxc(mol, g, xc, dt)
        e, v, f = e + enlc, v + vnlc, f + _atom_force(mol, rks_grad.get_nlc_vxc(ni, mol, g, xc, dt)[1], dt)
    _, e1, v1 = (plan.nr_uks_hermite_onthefly if uks else plan.nr_rks_hermite_onthefly)(dm)
    f1 = (plan.nr_uks_xc_force if uks else plan.nr_rks_xc_force)(dm)
    assert abs(e1 - e) < 5e-6
    assert abs(v1 - v).max() < 5e-6
    assert abs(f1 - f).max() < 5e-6


def test_incremental_vmat(state):
    '''The incremental update of the potential must follow the tau part too.'''
    mf, dm = state
    if dm.ndim == 3:
        pytest.skip('RKS')
    plan = xc_grid.setup_xc_grid_gpu(mf.mol, mf.grids, 'TPSS', **{**KW, 'xc_eval': 'cpu'})
    for s in (1e-1, 1e-2, 1e-4, 1e-6):
        d = dm * (1 + s)
        v1 = plan.nr_rks_hermite_onthefly(d)[2]
    assert abs(v1 - mf._numint.nr_rks(mf.mol, mf.grids, 'TPSS', d)[2]).max() < 1e-5


def test_pair_sum(state):
    '''Sizes not divisible by the block and work-group size; different inner and outer grids.'''
    mf, dm = state
    if dm.ndim == 3:
        pytest.skip('RKS')
    x = mf.grids.coords
    r = mf._numint.eval_rho(mf.mol, mf._numint.eval_ao(mf.mol, x, 1), dm, xctype='GGA')
    a = (r[:, :1001], x[:1001], r[:, 501:], mf.grids.weights[501:], x[501:], (6., .01))
    ref, val = numint._vv10nlc(*a), numint._vv10nlc(*a, pair_sum=vv10.pair_sum)
    assert abs(val[0] - ref[0]).max() < 1e-6 * abs(ref[0]).max()
    assert abs(val[1] - ref[1]).max(axis=1) == pytest.approx(0, abs=2e-6 * abs(ref[1]).max())


@pytest.mark.parametrize('xc,spin,nlc_level', [('WB97M_V', 0, 1), ('WB97M_V', 0, 0), ('WB97M_V', 1, 1), ('WB97M_V', 1, 0), ('TPSS', 0, 1), ('B97M_V', 0, 1), ('PBE', 0, 1)])
def test_scf_and_forces(xc, spin, nlc_level):
    '''Same and different grids of XC and VV10; PBE + nlc='VV10' has the functional on the GPU and VV10 on the host side.'''
    def make():
        mf = _mf('def2-svp', spin, xc, 1, nlc_level)
        if xc == 'PBE':
            mf.nlc = 'VV10'
        return mf
    ref = make()
    ref.conv_tol_grad = 1e-6
    e0, f0 = ref.kernel(), ref.nuc_grad_method().kernel()
    mf = apply_gpu_profile(make(), PROFILE, xc_eval=None if xc == 'PBE' else 'cpu')
    mf.conv_tol_grad = 1e-5
    e1, f1 = mf.kernel(), mf.nuc_grad_method().kernel()
    assert mf.converged and (mf._xc_gpu_plan.nlc is not None) == mf.do_nlc() == bool(ref.do_nlc())
    if mf.do_nlc():
        assert (mf._xc_gpu_plan._nlc_plan is None) == (nlc_level == 1 and xc != 'PBE')
    assert abs(e1 - e0) < 1e-5
    assert abs(f1 - f0).max() < 5e-5


def test_scanner_new_geometry():
    '''Grids, tau and VV10 plans are rebuilt for a new geometry.'''
    def moved(mf): return mf.mol.set_geom_('O 0 0 0.05; H 0 .80 .587; H 0 -.757 .60', inplace=False)
    mf = apply_gpu_profile(_mf('def2-svp', 0, 'WB97M_V'), PROFILE, xc_eval='cpu')
    s = mf.nuc_grad_method().as_scanner()
    s(mf.mol)
    e1, f1 = s(moved(mf))
    ref = _mf('def2-svp', 0, 'WB97M_V').nuc_grad_method().as_scanner()
    e0, f0 = ref(moved(mf))
    assert abs(e1 - e0) < 1e-5 and abs(f1 - f0).max() < 1e-4


def test_unsupported_raise():
    mf = apply_gpu_profile(_mf('def2-svp', 0, 'WB97M_V'), PROFILE, xc_eval='cpu')
    mf.nlc = 0
    with pytest.raises(RuntimeError):
        mf.kernel()
    with pytest.raises(NotImplementedError):  # tau exists only in the GTO kernels
        xc_grid.setup_xc_grid_gpu(mf.mol, mf.grids, 'TPSS', **{**get_profile('production_box_gemm')['setup_kw'], 'xc_eval': 'cpu'})
    with pytest.raises(ValueError):  # no functional but PBE on the GPU
        apply_gpu_profile(_mf('def2-svp', 0, 'TPSS'), PROFILE)
