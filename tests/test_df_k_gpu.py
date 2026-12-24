"""GPU DF exchange (OpenCL/df_k.py) and PBE0 on the GPU vs the CPU (FP64).

  PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 -m pytest tests/test_df_k_gpu.py -v
"""
import os
import numpy as np
import pytest
from pyscf import dft, gto

pytest.importorskip('pyopencl')
from pyscf.OpenCL import df_k, xc_grid
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, get_profile

H2O = 'O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587'
BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
CASES = {'h2o': (H2O, 0, 0), 'h2o+': (H2O, 1, 1), 'h2o-': (H2O, -1, 1), 'h_atom': ('H 0 0 0', 0, 1),
         'benzene': (BENZENE, 0, 0), 'benzene+': (BENZENE, 1, 1), 'benzene-': (BENZENE, -1, 1)}
_ref = {}


def make_mf(name, xc='PBE0'):
    atom, charge, spin = CASES[name]
    mol = gto.M(atom=atom, basis='def2svp', charge=charge, spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc).density_fit()
    mf.grids.level = 1
    return mf


def system(name):
    if name not in _ref:
        mf = make_mf(name)
        mf.max_cycle = 2
        mf.kernel()
        dm = mf.make_rdm1()
        _ref[name] = mf, dm, mf.with_df.get_jk(dm, with_j=False)[1]
    return _ref[name]


def check(k, ref, dm):
    s = .5 if np.ndim(dm) == 3 else .25
    dE = s * np.einsum('...ij,...ij', np.asarray(dm), k - ref).sum()
    print(f'max|dK|={abs(k - ref).max():.1e} dEx={dE:+.1e} Ha')
    assert abs(k - ref).max() < 1e-5 and abs(dE) < 2e-5


@pytest.mark.parametrize('case', CASES)
def test_k(case):
    mf, dm, ref = system(case)
    plan = df_k.DFKPlan(mf.with_df)
    assert df_k.occupied_orbitals(dm)[1] == 'orbitals'
    check(plan.get_k(dm), ref, dm)
    d = np.array(dm)  # no orbital tags
    assert df_k.occupied_orbitals(d)[1] != 'orbitals'
    check(plan.get_k(d), ref, dm)
    diff = d - np.asarray(mf.get_init_guess())  # indefinite
    check(plan.get_k(diff), mf.with_df.get_jk(diff, with_j=False)[1], diff)


@pytest.mark.parametrize('kw', ({'block': 7}, {'block': 100}, {'mem_frac': 0.}, {'block': 50, 'mem_frac': 1e-3}))
def test_block_size_and_streaming(kw):
    """Same K for any block size and when B is (partly) uploaded in every call."""
    mf, dm, ref = system('benzene-')
    plan = df_k.DFKPlan(mf.with_df, **kw)
    if 'mem_frac' in kw:
        assert len(plan.resident) < plan.nblk
    for _ in range(2):
        check(plan.get_k(dm), ref, dm)


def test_streaming_from_disk():
    mf, dm, ref = system('benzene')
    dfobj = mf.with_df.copy().reset()
    dfobj.storage = 'outcore'
    dfobj.build()
    assert not isinstance(dfobj._cderi, np.ndarray)
    check(df_k.DFKPlan(dfobj, mem_frac=0.).get_k(dm), ref, dm)


def test_unsupported_raise():
    mf, dm, _ = system('h2o')
    plan = df_k.DFKPlan(mf.with_df)
    with pytest.raises(NotImplementedError):
        plan.get_k(np.triu(dm))
    with pytest.raises(NotImplementedError):
        plan.get_k(np.asarray(dm) + 0j)


@pytest.mark.parametrize('case', ('h2o', 'benzene', 'benzene-'))
@pytest.mark.parametrize('profile', ('production_box_gemm_gto', 'production_otf'))
def test_pbe0_functional(case, profile):
    mf, dm, _ = system(case)
    ni, spin = mf._numint, mf.mol.spin
    n0, e0, v0 = (ni.nr_uks if spin else ni.nr_rks)(mf.mol, mf.grids, 'PBE0', dm)
    plan = xc_grid.setup_xc_grid_gpu(mf.mol, mf.grids, 'PBE0', **get_profile(profile)['setup_kw'])
    n, e, v = (plan.nr_uks_hermite_onthefly if spin else plan.nr_rks_hermite_onthefly)(np.asarray(dm))
    print(f'dExc={e - e0:+.1e} max|dV|={abs(v - v0).max():.1e}')
    assert abs(e - e0) < 3e-5 and abs(v - v0).max() < 2e-5 * max(1, abs(v0).max())


def test_functional_gate():
    f = xc_grid._pbe_x_scale
    assert [f(x) for x in ('PBE', 'PBE0', '0.4*HF+0.6*PBE,PBE')] == [1, .75, .6]
    assert all(f(x) is None for x in ('B3LYP', 'HSE06', 'revPBE', 'PBESOL', 'LDA,VWN', 'TPSS', 'PBE,', 'HF'))


@pytest.mark.parametrize('case,xc', [(c, 'PBE0') for c in CASES] + [('h2o', 'B3LYP'), ('h2o+', 'B3LYP')])
def test_scf_and_forces(case, xc):
    cpu, gpu = make_mf(case, xc), make_mf(case, xc)
    cpu.conv_tol, cpu.conv_check = 1e-9, False
    e0 = cpu.kernel()
    apply_gpu_profile(gpu, 'production_box_gemm_gto', **({'xc_eval': 'cpu'} if xc != 'PBE0' else {}))
    assert gpu.with_df.k_backend == 2 and df_k.overlaps_cpu_j(gpu)
    if case == 'benzene+':  # Jahn-Teller degenerate: at the 5e-5 of the profile the CPU forces are off by 1e-3 as well
        gpu.conv_tol_grad = 1e-5
    e1 = gpu.kernel()
    print(f'dE={e1 - e0:+.1e} Ha, cycles {cpu.cycles} {gpu.cycles}')
    assert cpu.converged and gpu.converged and abs(e1 - e0) < 2e-5
    if gpu.mol.natm > 1:
        f0, f1 = cpu.nuc_grad_method().kernel(), gpu.nuc_grad_method().kernel()
        print(f'max|dF|={abs(f1 - f0).max():.1e}')
        assert abs(f1 - f0).max() < 2e-4


@pytest.mark.parametrize('case', ('h2o', 'h2o+', 'benzene', 'benzene-'))
@pytest.mark.parametrize('aux_response', (True, False))
def test_k_force(case, aux_response):
    """get_k_force against the K part of the CPU get_jk at the same density (both FP64)."""
    from pyscf.df.grad import rhf as df_grad
    mf, dm, _ = system(case)
    g = mf.nuc_grad_method()
    g.auxbasis_response = aux_response
    vk = g.get_jk(mf.mol, dm)[1]
    D, V = np.asarray(dm).reshape(-1, *dm.shape[-2:]), np.asarray(vk).reshape(-1, 3, *dm.shape[-2:])
    w = -1. if len(D) == 2 else -.5  # E = w/2 Tr(D K)
    ref = w * np.array([2 * np.einsum('sxij,sij->x', V[:, :, p0:p1], D[:, p0:p1]) for p0, p1 in mf.mol.aoslice_by_atom()[:, 2:]])
    if aux_response:
        ref += w * np.einsum('ssax->ax', np.asarray(vk.aux))
    f = df_grad.get_k_force(g, mf.mol, dm)
    print(f'max|f|={abs(ref).max():.2f} err={abs(f - ref).max():.1e}')
    assert abs(f - ref).max() < 1e-7
    assert abs(df_grad.get_k_force(g, mf.mol, np.array(dm)) - ref).max() < 1e-6  # without orbital tags


RSH = ('HSE06', 'CAMB3LYP', 'WB97X', 'LC_WPBE')  # short-range only, both, both with full long range, long-range only


@pytest.mark.parametrize('xc', RSH)
@pytest.mark.parametrize('case', ('h2o', 'benzene', 'benzene-'))
def test_rsh_k(case, xc):
    """One tensor of the combined operator: FP32 K against the same tensor in FP64, and against exact four-center integrals no worse than PySCF's two fits."""
    mf0, dm, _ = system(case)
    mf = make_mf(case, xc)
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(xc)
    kdf = df_k.rsh_exchange_df(mf.with_df, df_k.k_operators(mf))
    ref = kdf.get_jk(dm, with_j=False)[1]
    check(df_k.get_k(kdf, dm), ref, dm)
    two = mf.with_df.get_jk(dm, with_j=False, omega=omega)[1] * (alpha - hyb) + (mf0.with_df.get_jk(dm, with_j=False)[1] * hyb if hyb else 0)
    exact = 0
    for f, w in df_k.k_operators(mf):
        with mf.mol.with_range_coulomb(w):
            exact = exact + f * gto_k(mf.mol, dm)
    s = .5 if np.ndim(dm) == 3 else .25
    e1, e2 = (s * np.einsum('...ij,...ij', np.asarray(dm), k - exact).sum() for k in (ref, two))
    print(f'fit error of Ex: one tensor {e1:+.1e}, two {e2:+.1e} Ha')
    assert abs(e1) < abs(e2) + 1e-5


def gto_k(mol, dm):
    from pyscf.scf import hf
    return hf.get_jk(mol, np.asarray(dm), hermi=1, with_j=False)[1]


@pytest.mark.parametrize('xc', RSH + ('PBE0',))
@pytest.mark.parametrize('case', ('h2o', 'h2o-'))
def test_k_force_finite_difference(case, xc):
    """d/dR of -w Tr(D K) at fixed orbital coefficients, FP64."""
    from pyscf.df.grad import rhf as df_grad
    dm = np.asarray(system(case)[1])
    mf = make_mf(case, xc)
    mf.with_df.build()
    ops = df_k.k_operators(mf)
    f = df_grad.get_k_force(mf.nuc_grad_method(), mf.mol, dm, ops=ops)
    def energy(x):
        d = make_mf(case, xc).with_df
        d.mol = mf.mol.set_geom_(x, unit='Bohr', inplace=False)
        k = df_k.rsh_exchange_df(d, ops).get_jk(dm, with_j=False)[1]
        return -(.5 if dm.ndim == 3 else .25) * np.einsum('...ij,...ij', dm, k).sum()
    x0, h = mf.mol.atom_coords(), 2e-3
    for a, c in ((0, 2), (1, 1), (2, 2)):
        d = np.zeros_like(x0); d[a, c] = h
        num = (8 * (energy(x0 + d) - energy(x0 - d)) - energy(x0 + 2 * d) + energy(x0 - 2 * d)) / (12 * h)
        print(f'atom {a} {"xyz"[c]}: {f[a, c]:+.8f} err {f[a, c] - num:+.1e}')
        assert abs(f[a, c] - num) < 1e-6


@pytest.mark.parametrize('case,xc', [(c, x) for c in ('h2o', 'h2o+', 'benzene-') for x in RSH] + [('h2o', 'WB97X_V'), ('h2o+', 'WB97X_V')])
def test_rsh_scf_and_forces(case, xc):
    cpu, gpu = make_mf(case, xc), make_mf(case, xc)
    cpu.conv_tol, cpu.conv_check = 1e-9, False
    cpu.nlcgrids.level = gpu.nlcgrids.level = 0
    e0 = cpu.kernel()
    apply_gpu_profile(gpu, 'production_box_gemm_gto', xc_eval='cpu')
    assert gpu.with_df._k_df._k_plan is not None and gpu.with_df._cderi is None and df_k.overlaps_cpu_j(gpu)
    if case == 'benzene-':
        gpu.conv_tol_grad = 1e-5
    e1 = gpu.kernel()
    print(f'dE={e1 - e0:+.1e} Ha, cycles {cpu.cycles} {gpu.cycles}')
    assert cpu.converged and gpu.converged and abs(e1 - e0) < 3e-5
    f0, f1 = cpu.nuc_grad_method().kernel(), gpu.nuc_grad_method().kernel()
    print(f'max|dF|={abs(f1 - f0).max():.1e}')
    assert abs(f1 - f0).max() < 2e-4
    e2 = gpu.reset(gpu.mol).kernel()  # tensors and plans are rebuilt
    assert abs(e2 - e1) < 1e-5


def test_k_force_foreign_tensor_raises():
    from pyscf.df.grad import rhf as df_grad
    mf, dm, _ = system('h2o')
    d = make_mf('h2o')
    d.with_df.build()
    d.with_df._cderi = d.with_df._cderi[::-1]  # valid tensor (same J, K) of another factorization
    with pytest.raises(RuntimeError, match='metric factor'):
        df_grad.get_k_force(d.nuc_grad_method(), d.mol, dm)


def test_scanner_new_geometry():
    mf, ref = make_mf('h2o+'), make_mf('h2o+')
    apply_gpu_profile(mf, 'production_box_gemm_gto')
    scan = mf.as_scanner()
    scan(mf.mol)
    mol2 = mf.mol.set_geom_(H2O.replace('0.587', '0.600'), inplace=False)
    assert abs(scan(mol2) - ref.as_scanner()(mol2)) < 2e-5
    assert scan.with_df.k_backend == 2 and scan.with_df._k_plan is not None
