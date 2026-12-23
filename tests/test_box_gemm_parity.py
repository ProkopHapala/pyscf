"""GPU box-GEMM XC vs CPU NumInt (FP64) on the same grid.

  PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 -m pytest tests/test_box_gemm_parity.py -v
"""
import os
import numpy as np
import pytest
from pyscf import dft, gto

pytest.importorskip('pyopencl')
from pyscf.OpenCL import xc_grid
from pyscf.OpenCL.box_gemm import build_grids_gpu
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, get_profile

BOX = ('production_box_gemm', 'production_box_gemm_gto', 'production_box_gemm_gto_exact')
H2O = 'O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587'
H2S = 'S 0 0 0; H 0 0.97 0.93; H 0 -0.97 0.93'
BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
CASES = {
    'h2o_631g': (H2O, '6-31g', False), 'h2o_dz': (H2O, 'ccpvdz', False), 'h2o_dz_cart': (H2O, 'ccpvdz', True),
    'h2o_tz_f': (H2O, 'ccpvtz', False), 'h2s_tz_f_cart': (H2S, 'ccpvtz', True), 'benzene_dz': (BENZENE, 'ccpvdz', False),
}
_ref = {}


def system(name, xc='PBE'):
    if (name, xc) not in _ref:
        atom, basis, cart = CASES[name]
        mol = gto.M(atom=atom, basis=basis, cart=cart, verbose=0)
        grids = dft.gen_grid.Grids(mol)
        grids.level = 1
        grids.build(with_non0tab=True)
        dm = np.asarray(dft.RKS(mol).get_init_guess(key='minao'))
        _ref[name, xc] = mol, grids, dm, dft.numint.NumInt().nr_rks(mol, grids, xc, dm)
    return _ref[name, xc]


def setup_plan(profile, mol, grids, xc='PBE', **kw):
    skw = {**get_profile(profile)['setup_kw'], **kw}
    skw.pop('splitk_wgs', None)
    return xc_grid.setup_xc_grid_gpu(mol, grids, xc, **skw)


def check(plan, dm, ref, tol_v=2e-5, tol_e=3e-5):
    for _ in range(2):  # 2nd call catches stale partial buffers
        n, e, v = plan.nr_rks_hermite_onthefly(dm)
        print(f'dN={n - ref[0]:+.2e} dExc={e - ref[1]:+.2e} max|dV|={abs(v - ref[2]).max():.2e}')
        assert abs(n - ref[0]) < 3e-5
        assert abs(e - ref[1]) < tol_e
        assert abs(v - ref[2]).max() < tol_v


@pytest.mark.parametrize('profile', BOX)
@pytest.mark.parametrize('case', CASES)
def test_parity(case, profile):
    mol, grids, dm, ref = system(case)
    check(setup_plan(profile, mol, grids), dm, ref)


@pytest.mark.parametrize('profile', BOX)
def test_phi_cache_gives_identical_result(profile):
    mol, grids, dm, _ = system('benzene_dz')
    out = []
    for mb in (512, 0):
        plan = setup_plan(profile, mol, grids, phi_cache_mb=mb)
        assert (plan.otf['phi_cache_bytes'] > 0) == (mb > 0)
        out.append(plan.nr_rks_hermite_onthefly(dm)[2])
    assert abs(out[0] - out[1]).max() < 1e-7


@pytest.mark.parametrize('profile', ('production_otf', 'production_radial_screened_splitk'))
def test_cartesian_basis_older_paths(profile):
    mol, grids, dm, ref = system('h2o_dz_cart')
    check(setup_plan(profile, mol, grids), dm, ref)


@pytest.mark.parametrize('profile', ('production_otf', 'production_radial_screened_splitk'))
def test_oversized_atom_raises(profile):
    mol, grids, _, _ = system('h2o_tz_f')
    with pytest.raises(NotImplementedError, match='Cartesian AOs'):
        setup_plan(profile, mol, grids)


def test_non_pbe_needs_explicit_cpu_xc():
    mol, grids, dm, ref = system('h2o_dz', 'BLYP')
    with pytest.raises(ValueError, match='xc_eval'):
        setup_plan('production_box_gemm_gto', mol, grids, 'BLYP')
    check(setup_plan('production_box_gemm_gto', mol, grids, 'BLYP', xc_eval='cpu'), dm, ref)


def test_plan_cache_is_bounded_and_keeps_held_plans():
    first = None
    for i in range(5):
        mol = gto.M(atom=f'H 0 0 0; F 0 0 {0.9 + 0.01 * i}', basis='6-31g', verbose=0)
        grids = dft.gen_grid.Grids(mol)
        grids.level = 0
        grids.build()
        plan = setup_plan('production_box_gemm_gto', mol, grids)
        dm = np.asarray(dft.RKS(mol).get_init_guess(key='minao'))
        if first is None:
            first = plan, dm, plan.nr_rks_hermite_onthefly(dm)[1]
        assert len(xc_grid._xc_plan_cache) <= xc_grid.MAX_CACHED_PLANS
    assert first[0].nr_rks_hermite_onthefly(first[1])[1] == pytest.approx(first[2], abs=1e-6)


def test_gpu_becke_grid():
    mol, grids, dm, _ = system('benzene_dz')
    g = dft.gen_grid.Grids(mol)
    g.level = grids.level
    build_grids_gpu(g)
    assert g.coords.shape == grids.coords.shape
    assert abs(g.coords - grids.coords).max() < 1e-12
    assert abs(g.weights - grids.weights).max() < 1e-5 * abs(grids.weights).max()


def test_scf_converges_with_profile_defaults():
    mol = system('h2o_dz')[0]
    e = []
    for profile in (None, 'production_box_gemm_gto'):
        mf = dft.RKS(mol, xc='PBE').density_fit()
        mf.grids.level = 1
        if profile:
            apply_gpu_profile(mf, profile)
        e.append(mf.kernel())
        assert mf.converged
    assert abs(e[0] - e[1]) < 1e-5


@pytest.mark.parametrize('case', ('h2o_dz', 'h2o_dz_cart', 'benzene_dz'))
def test_j_only_equals_whitened_df(case):
    mol, _, dm, _ = system(case)
    full = dft.RKS(mol, xc='PBE').density_fit().with_df.build()
    raw = dft.RKS(mol, xc='PBE').density_fit().with_df.build_j_only()
    dms = np.array([dm, dm + np.random.RandomState(1).rand(*dm.shape) * 1e-2])  # 2nd one is not symmetric
    for d in (dm, dms):
        assert abs(raw.get_jk(d, with_k=False)[0] - full.get_jk(d, with_k=False)[0]).max() < 1e-9
    assert raw._cderi is None
    assert abs(raw.get_jk(dm)[1] - full.get_jk(dm)[1]).max() < 1e-9  # K still works, builds _cderi on demand
    assert raw.reset(mol)._j_only is None


def test_j_only_linear_dependent_auxbasis(monkeypatch):
    import scipy.linalg
    mol, _, dm, _ = system('h2o_dz')
    ref = dft.RKS(mol, xc='PBE').density_fit().with_df.build_j_only().get_jk(dm, with_k=False)[0]

    def fail(*a, **k):
        raise scipy.linalg.LinAlgError
    monkeypatch.setattr(scipy.linalg, 'cho_factor', fail)
    raw = dft.RKS(mol, xc='PBE').density_fit().with_df.build_j_only()
    assert raw._j_only[2] == 'eig'
    assert abs(raw.get_jk(dm, with_k=False)[0] - ref).max() < 1e-8


def test_profile_uses_j_only_except_for_hybrids():
    mol = system('h2o_dz')[0]
    for xc, kw, raw in (('PBE', {}, True), ('PBE0', {'xc_eval': 'cpu'}, False)):
        mf = dft.RKS(mol, xc=xc).density_fit()
        mf.grids.level = 1
        apply_gpu_profile(mf, 'production_box_gemm_gto', **kw)
        assert (mf.with_df._j_only is not None) == raw
        assert (mf.with_df._cderi is None) == raw
        ref = dft.RKS(mol, xc=xc).density_fit()
        ref.grids.level = 1
        assert mf.kernel() == pytest.approx(ref.kernel(), abs=1e-5)
        assert abs(mf.nuc_grad_method().kernel() - ref.nuc_grad_method().kernel()).max() < 2e-5


@pytest.mark.parametrize('xc', ('PBE', 'LDA,VWN'))
@pytest.mark.parametrize('fused', ('gemm', False, 'tiled'))
def test_precomputed_paths(fused, xc):
    mol, grids, dm, ref = system('h2o_dz', xc)
    xc_grid.clear_xc_plan_cache()
    plan = xc_grid.get_xc_grid_plan(mol, grids, xc)
    plan.setup_precomputed_gto(fused=fused, xc_eval='gpu' if xc == 'PBE' else 'cpu')
    n, e, v = plan.nr_rks_precomputed_gto(dm)
    assert abs(e - ref[1]) < 3e-5
    assert abs(v - ref[2]).max() < 3e-5


def test_j_only_respects_outcore_request():
    from pyscf.OpenCL.gpu_profiles import prepare_df_for_scf
    mf = dft.RKS(system('h2o_dz')[0], xc='PBE').density_fit()
    prepare_df_for_scf(mf, storage='outcore', build_mode='j_only')
    assert mf.with_df._j_only is None and mf.with_df.describe_cderi()[0] == 'outcore'


def test_no_pip_pyscf_libraries_loaded():
    import os
    import pyscf
    from pyscf import cc, lib  # noqa: F401  (cc loads libccsdt)
    root = os.path.dirname(pyscf.__file__)
    libs = {l.split()[-1] for l in open('/proc/self/maps') if '.so' in l and '/pyscf/' in l}
    assert any(l.endswith('libcgto.so') for l in libs)
    assert not [l for l in libs if not l.startswith(root)]


def atom_sum(mol, v, dm):
    return np.array([2 * np.einsum('xij,ij->x', v[:, p0:p1], dm[p0:p1]) for p0, p1 in mol.aoslice_by_atom()[:, 2:]])


@pytest.mark.parametrize('profile', BOX)
@pytest.mark.parametrize('case', CASES)
def test_xc_force(case, profile):
    from pyscf.grad import rks as rks_grad
    mol, grids, dm, _ = system(case)
    ref = atom_sum(mol, rks_grad.get_vxc(dft.numint.NumInt(), mol, grids, 'PBE', dm)[1], dm)
    plan = setup_plan(profile, mol, grids)
    for _ in range(2):
        f = plan.nr_rks_xc_force(dm)
        print(f'max|f|={abs(ref).max():.2f} err={abs(f - ref).max():.1e}')
        assert abs(f - ref).max() < 2e-5


def test_xc_force_far_from_origin():
    # single FP32 coordinates lose digits at large |x|; the kernels use hi + lo
    from pyscf.grad import rks as rks_grad
    atom = [('O', (30, 20, -25)), ('H', (30, 20.757, -24.413)), ('H', (30, 19.243, -24.413))]
    mol = gto.M(atom=atom, basis='ccpvdz', verbose=0)
    grids = dft.gen_grid.Grids(mol)
    grids.level = 1
    grids.build(with_non0tab=True)
    dm = np.asarray(dft.RKS(mol).get_init_guess(key='minao'))
    ref = atom_sum(mol, rks_grad.get_vxc(dft.numint.NumInt(), mol, grids, 'PBE', dm)[1], dm)
    assert abs(setup_plan('production_box_gemm_gto', mol, grids).nr_rks_xc_force(dm) - ref).max() < 5e-6


@pytest.mark.parametrize('response', (True, False))
@pytest.mark.parametrize('case', CASES)
def test_j_force(case, response):
    from pyscf.df.grad.rhf import get_j_force
    mol, _, dm, _ = system(case)
    mf = dft.RKS(mol, xc='PBE').density_fit()
    g = mf.nuc_grad_method()
    g.auxbasis_response = response
    v = g.get_j(mol, dm)
    ref = atom_sum(mol, v, dm) + (v.aux.sum((0, 1)) if response else 0)
    assert abs(get_j_force(g, mol, dm) - ref).max() < 1e-9  # integrals recomputed
    mf.with_df.build_j_only()
    assert abs(get_j_force(g, mol, dm) - ref).max() < 1e-9  # integrals reused from the SCF


def test_grad_scanner_new_geometry():
    # mf.reset(mol) used to keep the GPU plan of the old geometry
    mf = dft.RKS(system('h2o_dz')[0], xc='PBE').density_fit()
    mf.grids.level = 1
    apply_gpu_profile(mf, 'production_box_gemm_gto')
    mf.conv_tol = 1e-7
    scan = mf.nuc_grad_method().as_scanner()
    for dz in (0, .1, .2):
        mol = gto.M(atom=f'O 0 0 {dz}; H 0 0.757 0.587; H 0 -0.757 0.587', basis='ccpvdz', verbose=0)
        e, f = scan(mol)
        ref = dft.RKS(mol, xc='PBE').density_fit()
        ref.grids.level = 1
        assert e == pytest.approx(ref.kernel(), abs=1e-5)
        assert abs(f - ref.nuc_grad_method().kernel()).max() < 2e-5
    assert scan.base.conv_tol == 1e-7


@pytest.mark.parametrize('response', (True, False))
@pytest.mark.parametrize('case', CASES)
def test_j_force_gpu(case, response):
    from pyscf.df.grad.rhf import get_j_force
    mol, _, dm, _ = system(case)
    g = dft.RKS(mol, xc='PBE').density_fit().nuc_grad_method()
    g.auxbasis_response = response
    assert abs(get_j_force(g, mol, dm, engine='gpu') - get_j_force(g, mol, dm, cutoff=1e-14)).max() < 5e-8


def test_j_engine_fp64_far_centers():
    # hi - hi must be formed in FP64: FP32 subtraction rounds for distant centers (1e-8 relative error)
    from pyscf import df
    from pyscf.OpenCL import j_engine as je
    mol = gto.M(atom='O 0.123 0 0; H 0 0.757 9.587; H 7.3 -0.757 0.587', basis='ccpvdz', verbose=0)
    aux = df.addons.make_auxmol(mol, 'def2-universal-jfit')
    c = np.random.default_rng(0).normal(size=aux.nao)
    a = je.aux_dists(aux, c)
    e = sum(np.einsum('ni,ni', t.h, je.potential(t, [(1, s) for s in a], 1e-16, 0)[:, :je.nherm(t.L)]) for t in a)
    assert e == pytest.approx(c.dot(aux.intor('int2c2e')).dot(c), rel=1e-11)


def h2o(x, basis='ccpvdz'):
    return gto.M(atom=[('O', (0, 0, 0)), ('H', (0, .757 + x, .587)), ('H', (0, -.757, .587 - .5 * x))], basis=basis, verbose=0)


@pytest.mark.parametrize('kind', (dft.RKS, dft.UKS))
def test_dm_extrapolation_guess(kind):
    # smooth path: the extrapolated density must be far closer than the last one, and a proper density
    from pyscf.scf.dm_extrapolate import DMExtrapolator
    ex, err = DMExtrapolator(5), []
    for i in range(7):
        mf = kind(h2o(.01 * i), xc='PBE').density_fit().run(conv_tol=1e-11)
        s, dm = mf.get_ovlp(), mf.make_rdm1()
        d0 = ex.guess(s)
        assert (d0 is None) == (i == 0)
        if i:
            assert np.einsum('...ij,ji', d0, s).sum() == pytest.approx(10, abs=1e-6)
            x = abs(ex._sh @ (d0 - dm) @ ex._sh).max(), abs(ex._sh @ dm @ ex._sh / (2 if dm.ndim == 2 else 1) - ex.hist[-1][1]).max()
            err.append(x)
        ex.push(dm)
    assert len(ex.hist) == 5
    assert err[-1][0] < .05 * err[-1][1]


def test_dm_extrapolation_scanner():
    # same energies with fewer cycles; a geometry jump and a new basis must not break it
    path = [.01 * i for i in range(6)] + [.4, 0.]
    res = {}
    for n in (0, 6):
        mf = dft.RKS(h2o(0), xc='PBE').density_fit()
        mf.dm_extrapolation, mf.conv_tol = n, 1e-10
        scan = mf.as_scanner()
        res[n] = [(scan(h2o(x)), scan.cycles) for x in path] + [(scan(h2o(0, '631g')), scan.cycles)]
    for (e0, _), (e6, _) in zip(res[0], res[6]):
        assert e6 == pytest.approx(e0, abs=1e-8)
    assert res[6][5][1] < res[0][5][1]


def benzene_mf(xc='PBE', **kw):
    mol = gto.M(atom=system('benzene_dz')[0].atom, unit=system('benzene_dz')[0].unit, basis='ccpvdz', verbose=0, **kw)
    mf = dft.RKS(mol, xc=xc).density_fit()
    mf.grids.level = 1
    return mf


@pytest.mark.parametrize('case,on_gpu', (('PBE', True), ('PBE0', False), ('finite_nuclei', False), ('extra_hcore', False)))
def test_full_force_gpu_nuclear_attraction(case, on_gpu, monkeypatch):
    mf = benzene_mf('PBE0' if case == 'PBE0' else 'PBE', **({'nucmod': 'G'} if case == 'finite_nuclei' else {}))
    apply_gpu_profile(mf, 'production_box_gemm_gto', **({'xc_eval': 'cpu'} if case == 'PBE0' else {}))
    mf.kernel()
    ref = mf.nuc_grad_method()
    ref.grids = mf.grids.copy()  # not the grids of the GPU plan -> CPU path
    g = mf.nuc_grad_method()
    if case == 'extra_hcore':
        for x in (g, ref):
            monkeypatch.setattr(x, 'get_hcore', lambda mol=None, f=x.get_hcore: 1.01 * f(mol))
    assert g._gpu_nuc() == on_gpu and not ref._gpu_nuc()
    f = g.kernel()
    assert abs(f - ref.kernel()).max() < 1e-5
    assert not g._nuc_in_veff
    # outside grad_elec the public pieces are unchanged
    assert abs(g.hcore_generator(mf.mol)(0) - ref.hcore_generator(mf.mol)(0)).max() == 0
    assert abs(mf.nuc_grad_method().kernel(atmlst=[2, 0]) - f[[2, 0]]).max() < 1e-5 or case == 'extra_hcore'


@pytest.mark.parametrize('case', CASES)
def test_direct_j(case):
    # J without stored int3c2e: full density, increments, non-symmetric and stacked densities
    mol, _, dm, _ = system(case)
    ref, d = dft.RKS(mol, xc='PBE').density_fit(), dft.RKS(mol, xc='PBE').density_fit()
    ref.with_df.build_j_only()
    d.with_df.build_j_direct()
    rng = np.random.default_rng(0)
    for i in range(4):
        x = dm + (1e-2 * rng.normal(size=dm.shape) * abs(dm) if i else 0)
        j = d.get_j(mol, x)
        assert abs(j - ref.get_j(mol, x)).max() < 5e-7
        assert abs(j - j.T).max() < 1e-13
    two = np.array([dm, .5 * dm])
    assert abs(d.get_j(mol, two) - ref.get_j(mol, two)).max() < 5e-7
    dj = d.with_df._j_direct
    dj.CUTOFF, dj.FP64_CUT, dj.dm = 1e-14, 0, None  # all FP64, from scratch
    assert abs(d.get_j(mol, dm) - ref.get_j(mol, dm)).max() < 1e-10


def test_direct_j_long_increment_chain():
    mol, _, dm, _ = system('benzene_dz')
    mf = dft.RKS(mol, xc='PBE').density_fit()
    mf.with_df.build_j_direct()
    for i in range(45):  # passes MAX_INCREMENTS twice
        j = mf.get_j(mol, dm * (1 + .01 * np.sin(i)))
    ref = dft.RKS(mol, xc='PBE').density_fit()
    ref.with_df.build_j_only()
    assert abs(j - ref.get_j(mol, dm * (1 + .01 * np.sin(44)))).max() < 5e-7


def test_direct_j_linear_dependent_aux():
    mol = system('h2o_dz')[0]
    aux = {'O': gto.basis.load('def2-universal-jfit', 'O'), 'H': gto.basis.load('def2-universal-jfit', 'H')}
    aux['O'] = aux['O'] + aux['O'][:3]  # duplicated shells: singular metric
    dm, js = np.asarray(dft.RKS(mol).get_init_guess(key='minao')), []
    for build in ('build_j_only', 'build_j_direct'):
        mf = dft.RKS(mol, xc='PBE').density_fit(auxbasis=aux)
        getattr(mf.with_df, build)()
        js.append(mf.get_j(mol, dm))
    assert abs(js[0] - js[1]).max() < 5e-7


def test_direct_j_scf_forces_and_mode_choice():
    from pyscf.OpenCL.gpu_profiles import prepare_df_for_scf
    from pyscf.OpenCL.j_engine import use_direct_j
    from pyscf.df import addons
    res = []
    for mode in ('j_only', 'j_direct'):
        mf = benzene_mf()
        apply_gpu_profile(mf, 'production_box_gemm_gto', df_build_mode=mode)
        scan = mf.nuc_grad_method().as_scanner()
        for z in (0, .05):
            r = mf.mol.atom_coords() * (1 + z)
            e, f = scan(mf.mol.set_geom_(r, unit='Bohr', inplace=False))
            res.append((e, f))
            assert (scan.base.with_df._j_direct is None) == (mode == 'j_only')
    for a, b in zip(res[:2], res[2:]):
        assert a[0] == pytest.approx(b[0], abs=1e-5)
        assert abs(a[1] - b[1]).max() < 3e-5
    mol = benzene_mf().mol
    assert not use_direct_j(mol, addons.make_auxmol(mol, 'def2-universal-jfit'))  # small: stored integrals are faster
    hyb = benzene_mf('PBE0')
    prepare_df_for_scf(hyb, build_mode='j_direct')
    assert hyb.with_df._j_direct is None and hyb.with_df._cderi is not None


@pytest.mark.parametrize('profile', BOX)
def test_incremental_vmat(profile):
    # V after a chain of small and large density changes = V computed in one go; the skip error must not add up
    mol, grids, dm, _ = system('benzene_dz')
    inc, full = setup_plan(profile, mol, grids), setup_plan(profile, mol, grids)
    full.vmat_inc_eps = 0
    rng = np.random.default_rng(0)
    for i in range(35):  # passes VMAT_FULL_EVERY
        x = rng.normal(size=dm.shape) * (1e-1 if i == 20 else 1e-5)
        d = dm * (1 + x + x.T)
        v = inc.nr_rks_hermite_onthefly(d)[2]
        if i in (1, 19, 20, 29, 34):
            assert abs(v - full.nr_rks_hermite_onthefly(d)[2]).max() < 5e-6
        v += 1  # callers add J in place
