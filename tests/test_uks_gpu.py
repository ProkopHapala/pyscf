"""GPU spin-polarized (UKS) PBE vs CPU NumInt / libxc (FP64).

  PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 -m pytest tests/test_uks_gpu.py -v
"""
import os
import numpy as np
import pytest
from pyscf import dft, gto

cl = pytest.importorskip('pyopencl')
from pyscf.OpenCL import get_ctx, get_prg, get_queue, xc_grid
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, get_profile

H2O = 'O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587'
BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
CASES = {'h2o+': (H2O, 1, 1), 'h2o_triplet': (H2O, 0, 2), 'h_atom': ('H 0 0 0', 0, 1), 'benzene-': (BENZENE, -1, 1), 'benzene+': (BENZENE, 1, 1)}
PROFILES = ('production_box_gemm_gto', 'production_box_gemm', 'production_otf')
_ref = {}


def make_mf(name, xc='PBE'):
    atom, charge, spin = CASES[name]
    mf = dft.UKS(gto.M(atom=atom, basis='ccpvdz', charge=charge, spin=spin, verbose=0), xc=xc).density_fit()
    mf.grids.level = 1
    return mf


def system(name, xc='PBE'):
    """Polarized density: SCF-like orbitals of the core-screened minao guess, occupied with the true na, nb."""
    if (name, xc) not in _ref:
        mf = make_mf(name, xc)
        mf.grids.build(with_non0tab=True)
        mf.max_cycle = 2
        mf.kernel()
        dm = np.asarray(mf.make_rdm1())
        _ref[name, xc] = mf.mol, mf.grids, dm, mf._numint.nr_uks(mf.mol, mf.grids, xc, dm)
    return _ref[name, xc]


def setup_plan(profile, mol, grids, xc='PBE', **kw):
    return xc_grid.setup_xc_grid_gpu(mol, grids, xc, **{**get_profile(profile)['setup_kw'], **kw})


@pytest.mark.parametrize('xc,cx', (('PBE', 1), ('PBE0', .75)))
def test_functional_vs_libxc(xc, cx):
    """Pointwise: n = 1e-6..30, any polarization incl. exactly 0 and 1, reduced gradients up to s ~ 3."""
    rng = np.random.default_rng(1)
    N = 20000
    n = 10 ** rng.uniform(-6, 1.5, N)
    z = rng.uniform(-1, 1, N)
    z[:2000], z[2000:3000], z[3000:4000] = 0, 1, -1
    rho = np.zeros((2, 4, N))
    for s, sg in enumerate((1, -1)):
        r = n * (1 + sg * z) / 2
        d = rng.normal(size=(3, N))
        rho[s, 0], rho[s, 1:] = r, d / np.linalg.norm(d, axis=0) * rng.uniform(0, 3, N) * 6.2 * r ** (4 / 3)
    exc, vxc = dft.numint.NumInt().eval_xc_eff(xc, rho, deriv=1, xctype='GGA', spin=1)[:2]
    ctx = get_ctx()
    q, prg, mf = get_queue(), get_prg(), cl.mem_flags
    rd = lambda a: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a, dtype=np.float32))
    wr = lambda m: cl.Buffer(ctx, mf.READ_WRITE, 4 * m)
    out = [wr(N), wr(N), wr(4 * N), wr(4 * N)]
    cl.Kernel(prg, 'pbe_xc_pol_f32')(q, (N,), None, rd(rho[0]), rd(rho[1]), rd(np.ones(N)), *out, np.int32(N), np.float32(cx))
    e, w = np.empty(N, np.float32), np.empty((2, 4, N), np.float32)
    cl.enqueue_copy(q, e, out[1]); cl.enqueue_copy(q, w[0], out[2]); cl.enqueue_copy(q, w[1], out[3]).wait()
    w[:, 0] *= 2
    err_e = abs(e / exc - 1).max()
    occ = rho[:, 0] > 0  # the potential of an empty channel never acts on an occupied orbital
    err_v = max((abs(w[s, 0] - vxc[s, 0]) / abs(vxc[:, 0]).max(axis=0))[occ[s]].max() for s in range(2))
    gscale = abs(vxc[:, 1:]).max(axis=(0, 1)) + 1e-12
    err_g = max((abs(w[s, 1:] - vxc[s, 1:]).max(axis=0) / gscale)[occ[s]].max() for s in range(2))
    print(f'rel err exc={err_e:.1e} vrho={err_v:.1e} vgrad={err_g:.1e}')
    assert err_e < 1e-5 and err_v < 3e-5 and err_g < 1e-4


@pytest.mark.parametrize('profile', PROFILES)
@pytest.mark.parametrize('case', CASES)
def test_nr_uks(case, profile):
    mol, grids, dm, ref = system(case)
    plan = setup_plan(profile, mol, grids)
    for _ in range(2):  # 2nd call: incremental vmat history of each spin
        n, e, v = plan.nr_uks_hermite_onthefly(dm)
        print(f'dN={n - sum(ref[0]):+.1e} dExc={e - ref[1]:+.1e} max|dV|={abs(v - ref[2]).max(axis=(1, 2))}')
        assert abs(n - sum(ref[0])) < 3e-5 and abs(e - ref[1]) < 3e-5 and abs(v - ref[2]).max() < 2e-5 * max(1, abs(ref[2]).max())  # FP32: relative (V of the empty H-atom beta channel is ~100 Ha)


def test_closed_shell_limit_and_no_state_mixing():
    mol, grids, dm, _ = system('benzene-')
    d = dm.sum(axis=0)
    plan = setup_plan('production_box_gemm_gto', mol, grids)
    n, e, v = plan.nr_rks_hermite_onthefly(d)
    n2, e2, v2 = plan.nr_uks_hermite_onthefly(np.array([d, d]) / 2)
    assert abs(e - e2) < 1e-5 and abs(v2 - v).max() < 5e-6
    v += 1; v2 += 1  # callers add J in place
    plan.nr_uks_hermite_onthefly(dm)
    assert abs(plan.nr_rks_hermite_onthefly(d)[2] - v + 1).max() < 5e-6  # RKS history survives UKS calls


@pytest.mark.parametrize('case', CASES)
def test_xc_force(case):
    from pyscf.grad import uks as uks_grad
    mol, grids, dm, _ = system(case)
    v = uks_grad.get_vxc(dft.numint.NumInt(), mol, grids, 'PBE', dm)[1]
    ref = np.array([sum(2 * np.einsum('xij,ij->x', v[s][:, p0:p1], dm[s][p0:p1]) for s in range(2)) for p0, p1 in mol.aoslice_by_atom()[:, 2:]])
    f = setup_plan('production_box_gemm_gto', mol, grids).nr_uks_xc_force(dm)
    print(f'max|f|={abs(ref).max():.2f} err={abs(f - ref).max():.1e}')
    assert abs(f - ref).max() < 2e-5


@pytest.mark.parametrize('case,xc', [(c, 'PBE') for c in CASES] + [('h2o+', 'PBE0')])
def test_scf_and_forces(case, xc):
    cpu, gpu = make_mf(case, xc), make_mf(case, xc)
    cpu.conv_tol = 1e-9
    cpu.conv_check = False  # as in the GPU profile; benzene+ is Jahn-Teller degenerate and its extra cycle misses the gradient limit
    e0 = cpu.kernel()
    apply_gpu_profile(gpu, 'production_box_gemm_gto', **({'xc_eval': 'cpu'} if xc != 'PBE' else {}))
    assert gpu.backend == 2
    e1 = gpu.kernel()
    print(f'dE={e1 - e0:+.1e} Ha  S2 {cpu.spin_square()[0]:.4f} {gpu.spin_square()[0]:.4f}  cycles {cpu.cycles} {gpu.cycles}')
    assert cpu.converged and gpu.converged
    assert abs(e1 - e0) < 3e-5
    assert abs(cpu.spin_square()[0] - gpu.spin_square()[0]) < 1e-3
    if gpu.mol.natm > 1:
        f0, f1 = cpu.nuc_grad_method().kernel(), gpu.nuc_grad_method().kernel()
        print(f'max|dF|={abs(f1 - f0).max():.1e}')
        assert abs(f1 - f0).max() < 2e-4


def test_scanner_new_geometry():
    mf = make_mf('h2o+')
    apply_gpu_profile(mf, 'production_box_gemm_gto')
    scan = mf.as_scanner()
    scan(mf.mol)
    mol2 = mf.mol.set_geom_(H2O.replace('0.587', '0.600'), inplace=False)
    ref = make_mf('h2o+')
    assert abs(scan(mol2) - ref.as_scanner()(mol2)) < 3e-5
