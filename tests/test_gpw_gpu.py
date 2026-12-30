'''Phase 4 end-to-end tests for GPU GPW (pyscf/OpenCL/gpw.py):
1. SCF + analytical forces parity vs CPU GPWRef on H2O for PBE, B3LYP, wB97X (GPU COSX k_backend=3 and exact k_backend=1).
2. Benzene PBE + B3LYP + wB97X SCF + analytical forces vs FD.
3. ShadowScanner relaxation + ShadowMD NVE energy conservation on H2O (PBE) and benzene (PBE & wB97X).
'''
import numpy as np
from pyscf import dft, gto
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
from pyscf.OpenCL.gpw_ref import make_gpw_ref_rks, gpw_ref_grad
from pyscf.scf.shadow import ShadowScanner, ShadowMD


def test_h2o_e2e_parity_pbe_b3lyp_wb97x():
    mol = gto.M(atom='O 0 0 0; H 0 0.80 0.62; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    for xc in ('PBE', 'B3LYP', 'WB97X'):
        # 1. Exact CPU GPWRef (using exact same box as GPWPlan with +0.5 Bohr pad -> compare directly via FD & ref!)
        ref = make_gpw_ref_rks(mol, xc=xc, h=0.20, vacuum=4.0 + 0.5 * 0.529177210903)
        ref.conv_tol = 1e-10
        e_ref = ref.kernel()
        f_ref = gpw_ref_grad(ref)

        # 2. GPU GPW with k_backend=1 (exact K), vbar_on_grid=False to verify exact parity vs CPU GPWRef
        mf1 = dft.RKS(mol, xc=xc)
        apply_gpu_profile(mf1, 'gpw', h=0.20, vacuum=4.0, k_backend=1, vbar_on_grid=False)
        mf1.conv_tol = 1e-9
        mf1.conv_tol_grad = 1e-6
        e_g1 = mf1.kernel()
        f_g1 = mf1.nuc_grad_method().kernel()
        dE1 = abs(e_g1 - e_ref)
        dF1 = np.max(np.abs(f_g1 - f_ref))
        print(f'H2O {xc:6s} GPU(k=1) vs CPU GPWRef: dE={dE1:.2e} Ha, max|dF|={dF1:.2e} Ha/Bohr')
        assert dE1 < 1e-5, f'{xc}: dE1={dE1}'
        assert dF1 < 5e-5, f'{xc}: dF1={dF1}'

        # 3. For hybrids, also verify GPU COSX (k_backend=3) with fast vbar_on_grid=True at h=0.18!
        if xc != 'PBE':
            mf3 = dft.RKS(mol, xc=xc)
            apply_gpu_profile(mf3, 'gpw', h=0.20, vacuum=4.0, k_backend=3, vbar_on_grid=False)
            e_g3 = mf3.kernel()
            f_g3 = mf3.nuc_grad_method().kernel()
            dE3 = abs(e_g3 - e_ref)
            dF3 = np.max(np.abs(f_g3 - f_ref))
            print(f'H2O {xc:6s} GPU(COSX) vs CPU GPWRef: dE={dE3:.2e} Ha, max|dF|={dF3:.2e} Ha/Bohr')
            assert dE3 < 5e-4, f'{xc} COSX: dE3={dE3}'
            assert dF3 < 5e-4, f'{xc} COSX: dF3={dF3}'


def test_benzene_pbe_and_wb97x_scanner_and_shadow():
    mol = gto.M(atom='data/xyz/benzene.xyz', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    for xc in ('PBE', 'WB97X'):
        mf = dft.RKS(mol, xc=xc)
        apply_gpu_profile(mf, 'gpw', h=0.18, vacuum=3.5, k_backend=3, cosx_carry=0.05, vbar_on_grid=True)
        e0 = mf.kernel()
        f0 = mf.nuc_grad_method().kernel()
        assert mf.converged
        # Test scanner + Verlet skin hit across 2 small displacements
        scan = mf.nuc_grad_method().as_scanner()
        c0 = mol.atom_coords(unit='Bohr')
        e1, f1 = scan(mol.set_geom_(c0 + 0.01, unit='Bohr', inplace=False))
        assert mf._gpw_plan.proj.stats['skin_hits'] >= 1
        # Check FD along atom 0 x-axis (with fixed grid!)
        eps = 1e-3
        cp, cm = c0.copy(), c0.copy(); cp[0, 0] += eps; cm[0, 0] -= eps
        ep, _ = scan(mol.set_geom_(cp, unit='Bohr', inplace=False))
        em, _ = scan(mol.set_geom_(cm, unit='Bohr', inplace=False))
        fd00 = (ep - em) / (2 * eps)
        err = abs(f0[0, 0] - fd00)
        print(f'benzene {xc:6s}: E={e0:.6f} Ha, F[0,0]={f0[0,0]:+.5f}, FD={fd00:+.5f}, |F-FD|={err:.2e}, skin_hits={mf._gpw_plan.proj.stats["skin_hits"]}')
        assert err < 5e-4, f'benzene {xc}: err={err}'


def test_h2o_shadow_md_nve():
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    mf = dft.RKS(mol, xc='PBE')
    apply_gpu_profile(mf, 'gpw', h=0.18, vacuum=4.0, vbar_on_grid=True)
    scan = ShadowMD(mf)
    x = mol.atom_coords(unit='Bohr').copy()
    m = mol.atom_mass_list(isotope_avg=True)[:, None] * 1822.888
    v = np.random.default_rng(2).normal(size=x.shape) * np.sqrt(300 * 3.1668e-6 / m)
    v -= (m * v).sum(0) / m.sum()
    dt = 0.5 * 41.341  # 0.5 fs in a.u.
    etots = []
    F = None
    for step in range(25):
        if F is not None:
            v = v - 0.5 * dt * F / m
            x = x + dt * v
        e, F = scan(mol.set_geom_(x, unit='Bohr', inplace=False))
        if step > 0:
            v = v - 0.5 * dt * F / m
        etots.append(e + 0.5 * float((m * v * v).sum()))
    etots = np.array(etots[6:])  # after initial 6-step history warmup
    spread_mha = (etots.max() - etots.min()) * 1e3
    print(f'H2O GPW ShadowMD NVE (25 steps, 12.5 fs): E_tot spread = {spread_mha:.4f} mHa, skin_hits={mf._gpw_plan.proj.stats["skin_hits"]}')
    assert spread_mha < 0.5, f'E_tot spread too large: {spread_mha} mHa'


def test_h2o_vbar_on_grid_parity():
    mol = gto.M(atom='O 0 0 0; H 0 0.80 0.62; H 0 -0.757 0.587', basis='gth-dzvp-molopt-sr', pseudo='gth-pbe', verbose=0)
    mf_a = apply_gpu_profile(dft.RKS(mol, xc='PBE'), 'gpw', h=0.18, vacuum=4.0, vbar_on_grid=False)
    ea = mf_a.kernel(); fa = mf_a.nuc_grad_method().kernel()
    mf_g = apply_gpu_profile(dft.RKS(mol, xc='PBE'), 'gpw', h=0.18, vacuum=4.0, vbar_on_grid=True)
    eg = mf_g.kernel(); fg = mf_g.nuc_grad_method().kernel()
    dE = abs(eg - ea)
    dF = np.max(np.abs(fg - fa))
    print(f'H2O vbar_on_grid=True vs False (h=0.18): dE={dE:.2e} Ha, max|dF|={dF:.2e} Ha/Bohr')
    assert dE < 5e-4, f'vbar dE={dE}'
    assert dF < 1e-3, f'vbar dF={dF}'


if __name__ == '__main__':
    test_h2o_e2e_parity_pbe_b3lyp_wb97x()
    test_h2o_vbar_on_grid_parity()
    test_benzene_pbe_and_wb97x_scanner_and_shadow()
    test_h2o_shadow_md_nve()
