'''Phase 0 tests: exact analytic molecular GTH PP gradients and smooth neutralizer helpers.'''
import time
import numpy as np
from pyscf import dft, gto
from pyscf.gto import pp_int


def _fd_grad(mol, fn, eps=1e-4):
    c0 = mol.atom_coords(unit='Bohr')
    fd = np.zeros_like(c0)
    for ia in range(mol.natm):
        for ax in range(3):
            c1, c2 = c0.copy(), c0.copy()
            c1[ia, ax] += eps
            c2[ia, ax] -= eps
            fd[ia, ax] = (fn(mol.set_geom_(c1, unit='Bohr', inplace=False)) - fn(mol.set_geom_(c2, unit='Bohr', inplace=False))) / (2 * eps)
    return fd


def test_hcore_short_and_ovlp_identities():
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    r_ion = 0.7
    # 1. hcore_short + V_ion == T + get_gth_pp
    h_ref = mol.intor_symmetric('int1e_kin') + pp_int.get_gth_pp(mol)
    h_rec = pp_int.get_hcore_short(mol, r_ion) + pp_int.get_v_ion(mol, r_ion)
    assert np.max(np.abs(h_ref - h_rec)) < 1e-13

    # 2. e_ovlp_and_grad vs FD
    e0, g0 = pp_int.e_ovlp_and_grad(mol, r_ion)
    fd_ovlp = _fd_grad(mol, lambda m: pp_int.e_ovlp_and_grad(m, r_ion)[0])
    assert np.max(np.abs(g0 - fd_ovlp)) < 1e-8, np.max(np.abs(g0 - fd_ovlp))
    assert np.max(np.abs(g0.sum(0))) < 1e-13

    # 3. hcore_short_grad vs FD at fixed random symmetric DM
    rng = np.random.default_rng(7)
    A = rng.normal(size=(mol.nao, mol.nao))
    dm = A + A.T
    g_hs = pp_int.hcore_short_grad(mol, dm, r_ion)
    fd_hs = _fd_grad(mol, lambda m: float(np.einsum('ij,ji', dm, pp_int.get_hcore_short(m, r_ion))))
    assert np.max(np.abs(g_hs - fd_hs)) < 1e-7, np.max(np.abs(g_hs - fd_hs))
    assert np.max(np.abs(g_hs.sum(0))) < 1e-11
    print(f'identities PASS: ovlp={np.max(np.abs(g0-fd_ovlp)):.2e}, hcore_short={np.max(np.abs(g_hs-fd_hs)):.2e}')


def test_scf_grad_gth_pbe_b3lyp_wb97x():
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    for xc, tol in (('PBE', 1e-6), ('B3LYP', 1e-6), ('WB97X', 2e-5)):
        mf = dft.RKS(mol, xc=xc)
        mf.conv_tol = 1e-12
        mf.grids.level = 4
        mf.kernel()
        g = mf.nuc_grad_method().kernel()

        def energy(m):
            m1 = dft.RKS(m, xc=xc)
            m1.conv_tol = 1e-12
            m1.grids.level = 4
            return m1.kernel()

        fd = _fd_grad(mol, energy)
        err = np.max(np.abs(g - fd))
        net = np.max(np.abs(g.sum(0)))
        print(f'{xc:6s}: max|grad - FD| = {err:.2e}, net = {net:.2e}')
        assert err < tol, f'{xc}: err={err}'
        assert net < tol, f'{xc}: net={net}'


def test_ptcda_hcore_short_speed():
    mol = gto.M(atom='data/xyz/PTCDA.xyz', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    t0 = time.perf_counter()
    h = pp_int.get_hcore_short(mol, 0.7)
    t1 = time.perf_counter()
    dm = np.eye(mol.nao)
    g = pp_int.hcore_short_grad(mol, dm, 0.7)
    t2 = time.perf_counter()
    assert h.shape == (mol.nao, mol.nao) and g.shape == (mol.natm, 3)
    print(f'PTCDA gth-dzvp: get_hcore_short {(t1-t0)*1e3:.1f} ms, hcore_short_grad {(t2-t1)*1e3:.1f} ms')


if __name__ == '__main__':
    test_hcore_short_and_ovlp_identities()
    test_scf_grad_gth_pbe_b3lyp_wb97x()
    test_ptcda_hcore_short_speed()
