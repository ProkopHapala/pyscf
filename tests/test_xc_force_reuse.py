'''The XC force reuses the potential of the last SCF cycle: same force as a full calculation, and never the potential of another density.'''
import os
import numpy as np
import pytest
from pyscf import dft, gto

pytest.importorskip('pyopencl')
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile


@pytest.mark.parametrize('xc,charge,coarse', (('PBE', 0, None), ('PBE', 1, None), ('PBE0', 0, None), ('WB97M_V', 0, None), ('WB97M_V', 1, None), ('WB97M_V', 0, 0)))
def test_reuse(xc, charge, coarse, monkeypatch):
    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='def2-svp', charge=charge, spin=charge, verbose=0)
    mf = (dft.UKS if charge else dft.RKS)(mol, xc=xc).density_fit()
    mf.grids.level, mf.nlcgrids.level = 2, 1
    apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval='cpu' if xc == 'WB97M_V' else None, xc_coarse_level=coarse)
    mf.kernel()
    plan = getattr(mf._xc_gpu_plan, 'fine', mf._xc_gpu_plan)
    f = plan.nr_uks_xc_force if charge else plan.nr_rks_xc_force
    v = mf._xc_gpu_plan.nr_uks_hermite_onthefly if charge else mf._xc_gpu_plan.nr_rks_hermite_onthefly
    parts = [p for p in (plan, plan._nlc_plan) if p is not None]
    dm = np.array(mf.make_rdm1())

    def full(d):
        for p in parts:
            p._wv_dm = None
        return f(d)

    if coarse is None:  # with two grids the last cycle did not use the fine one
        assert all(p._has_wv((dm if p is plan or not charge else dm.sum(axis=0)).astype(np.float32)) for p in parts)
    F = f(dm)
    assert abs(F - full(dm)).max() < 1e-7
    dm2 = dm * 1.02
    ref = full(dm2)
    assert abs(ref - F).max() > 1e-4
    v(dm)
    assert abs(f(dm2) - ref).max() < 1e-7  # another density: computed again
    assert abs(f(dm) - F).max() < 1e-7
    v(dm)
    dm *= 1.02  # changed in place by the caller
    assert abs(f(dm) - ref).max() < 1e-7


@pytest.mark.parametrize('xc,charge,k_backend', (('PBE', 1, 2), ('PBE0', 0, 2), ('PBE0', 1, 3), ('HSE06', 0, 3)))
def test_nuclear_force_and_overlap(xc, charge, k_backend):
    '''Nuclear attraction together with J on the GPU, J beside XC + K: same forces as with the nuclei on the CPU, one after the other.'''
    mol = gto.M(atom=os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz'), basis='def2-svp', charge=charge, spin=charge, verbose=0)
    mf = (dft.UKS if charge else dft.RKS)(mol, xc=xc).density_fit()
    mf.grids.level = 1
    apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval='cpu' if xc == 'HSE06' else None, k_backend=k_backend)
    mf.max_cycle = 6
    mf.kernel()
    g = mf.nuc_grad_method()
    assert g._gpu_nuc()
    f = g.kernel()
    mf.overlap_j_xc = False
    g = mf.nuc_grad_method()
    g._gpu_nuc = lambda: False
    assert abs(f - g.kernel()).max() < 2e-8
