'''Exchange force on the GPU (OpenCL/k_force.py, FP32) against the FP64 CPU code (GTOdf_k_ip1_force).'''
import os
import numpy as np
import pytest
from pyscf import dft, gto

pytest.importorskip('pyopencl')
from pyscf.OpenCL import k_force
from pyscf.OpenCL.df_k import k_operators
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
from pyscf.df.grad import rhf as df_grad

H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'
BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')


def _scf(atom, basis, xc, charge=0, cart=False, cycles=5):
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=charge % 2, cart=cart, verbose=0)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc).density_fit()
    mf.grids.level = 0
    apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval='cpu')
    if cycles:
        mf.max_cycle = cycles
    mf.kernel()
    return mf


# segmented and general contractions, diffuse functions, d/f shells, second row, both spins, all operator types
@pytest.mark.parametrize('atom,basis,xc,charge,cart', [
    (H2O, 'def2-svp', 'PBE0', 0, False), (H2O, 'def2-tzvpd', 'WB97X', 0, False), (H2O, 'def2-tzvpd', 'LC_WPBE', 0, False), (H2O, 'cc-pvtz', 'PBE0', 1, False),
    (H2O, 'def2-svp', 'CAMB3LYP', 1, True), ('H 0 0 0; Cl 0 0 1.3', 'def2-tzvp', 'WB97X', 0, False), (BENZENE, 'def2-svp', 'PBE0', -1, False), (BENZENE, 'def2-svp', 'HSE06', 0, False)])
def test_vs_cpu(atom, basis, xc, charge, cart):
    mf = _scf(atom, basis, xc, charge, cart)
    g, dm = mf.nuc_grad_method(), mf.make_rdm1()
    try:
        ops = k_operators(mf)
    except NotImplementedError:
        pytest.skip('operator not positive')
    for tagged in (True, False):  # orbitals or factorized density matrix
        d = dm if tagged else np.array(dm)
        for response in (True, False):
            g.auxbasis_response = response
            ref, val = (df_grad.get_k_force(g, mf.mol, d, ops=ops, engine=e) for e in ('cpu', 'gpu'))
            assert abs(ref).max() > 1e-3 and abs(val - ref).max() < 5e-7
            if response:
                assert abs(val.sum(axis=0)).max() < 1e-7


def test_small_buffers(monkeypatch):
    '''Same result if auxiliary functions and AO pairs are processed in small pieces.'''
    mf = _scf(BENZENE, 'def2-svp', 'PBE0')
    g, dm, ops = mf.nuc_grad_method(), mf.make_rdm1(), k_operators(mf)
    ref = df_grad.get_k_force(g, mf.mol, dm, ops=ops, engine='gpu')
    monkeypatch.setattr(k_force, 'BLOCK', 17)
    monkeypatch.setattr(k_force, 'H_BYTES', 1)
    assert abs(df_grad.get_k_force(g, mf.mol, dm, ops=ops, engine='gpu') - ref).max() < 1e-7


@pytest.mark.parametrize('charge', (0, 1))
def test_used_in_gradient(monkeypatch, charge):
    '''nuc_grad_method() picks the GPU for large enough molecules and gives the forces of the CPU engine.'''
    mf = _scf(BENZENE, 'def2-svp', 'PBE0', charge)
    calls = []
    f = k_force.force_3c
    monkeypatch.setattr(k_force, 'force_3c', lambda *a, **k: calls.append(1) or f(*a, **k))
    f1 = mf.nuc_grad_method().kernel()
    assert calls
    monkeypatch.setattr(k_force, 'MIN_SIZE', 1e99)
    f0 = mf.nuc_grad_method().kernel()
    assert len(calls) == 1 and abs(f1 - f0).max() < 1e-6
