'''Phase 1 tests: CPU reference 2-level exponent-split GPW (variational exactness, parity vs reference, FD forces).'''
import numpy as np
from pyscf import dft, gto
from pyscf.OpenCL.gpw_ref import GPWRef, make_gpw_ref_rks, gpw_ref_grad


def test_variational_adjoint_and_electron_conservation():
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    mf_ref = dft.RKS(mol, xc='PBE')
    mf_ref.conv_tol = 1e-11
    mf_ref.kernel()
    dm = mf_ref.make_rdm1()

    gpw = GPWRef(mol, xc='PBE', h=0.20, vacuum=4.0)
    e_es, e_xc, V = gpw.veff_and_energy(dm)
    rho_f, v_es, v_eff_f, v_eff_c, _, _ = gpw._last

    # 1. Electron conservation
    dne = abs(rho_f.sum() * gpw.dvf - mol.nelectron)
    assert dne < 1e-6, f'dNe={dne}'

    # 2. Exact adjoint identity: tr(D V_grid) == int rho_f v_eff_f dv_f
    lhs = float(np.einsum('ij,ji', dm, V))
    rhs = float(np.sum(rho_f * v_eff_f)) * gpw.dvf
    adj_err = abs(lhs - rhs)
    assert adj_err < 1e-11, f'adjoint err={adj_err}'

    # 3. Finite-difference derivative d(E_es + E_xc)/dD_ij == V_ij (exact at rm=0; check rm=9 too)
    rng = np.random.default_rng(3)
    dD = rng.normal(size=dm.shape)
    dD = 0.5 * (dD + dD.T)
    gpw0 = GPWRef(mol, xc='PBE', h=0.20, vacuum=4.0, remove_moment=0)
    _, _, V0 = gpw0.veff_and_energy(dm)
    eps = 1e-6
    e1 = sum(gpw0.veff_and_energy(dm + eps * dD)[:2])
    e2 = sum(gpw0.veff_and_energy(dm - eps * dD)[:2])
    fd = (e1 - e2) / (2 * eps)
    an = float(np.einsum('ij,ji', dD, V0))
    assert abs(fd - an) < 1e-8, f'dE/dD mismatch: an={an}, fd={fd}, diff={an-fd:.2e}'
    print(f'adjoint PASS: dNe={dne:.2e}, adj={adj_err:.2e}, dE/dD(rm=0)={abs(fd-an):.2e}')


def test_scf_and_forces_pbe_b3lyp_wb97x():
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    # Test slightly displaced geometry so forces are nonzero
    mol2 = gto.M(atom='O 0 0 0; H 0 0.80 0.62; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    for xc in ('PBE', 'B3LYP', 'WB97X'):
        # Reference PySCF (Becke level 4 + analytic J)
        ref1 = dft.RKS(mol, xc=xc); ref1.conv_tol = 1e-11; ref1.grids.level = 4; e_ref1 = ref1.kernel()
        ref2 = dft.RKS(mol2, xc=xc); ref2.conv_tol = 1e-11; ref2.grids.level = 4; e_ref2 = ref2.kernel()
        f_ref2 = ref2.nuc_grad_method().kernel()

        # GPW h_c=0.18 -> h_f=0.09 A, vac=4.0 A, remove_moment=9
        mf1 = make_gpw_ref_rks(mol, xc=xc, h=0.18, vacuum=4.0); mf1.conv_tol = 1e-11; e_g1 = mf1.kernel()
        mf2 = make_gpw_ref_rks(mol2, xc=xc, h=0.18, vacuum=4.0); mf2.conv_tol = 1e-11; e_g2 = mf2.kernel()
        f_g2 = gpw_ref_grad(mf2)

        # FD of GPW energy on 2 representative coords (O_z, H1_y) with fixed grid origin
        eps = 1e-4
        c0 = mol2.atom_coords(unit='Bohr')
        fd_errs = []
        for ia, ax in ((0, 2), (1, 1)):
            c1, c2 = c0.copy(), c0.copy(); c1[ia, ax] += eps; c2[ia, ax] -= eps
            m_p = mol2.set_geom_(c1, unit='Bohr', inplace=False)
            m_m = mol2.set_geom_(c2, unit='Bohr', inplace=False)
            mf2.reset(m_p); mf2._gpw.set_geometry(m_p); ep = mf2.kernel()
            mf2.reset(m_m); mf2._gpw.set_geometry(m_m); em = mf2.kernel()
            fd_errs.append(abs(f_g2[ia, ax] - (ep - em) / (2 * eps)))

        dE_rel = ((e_g2 - e_g1) - (e_ref2 - e_ref1)) * 1e3  # mHa
        err_fd = max(fd_errs)
        err_ref = np.max(np.abs(f_g2 - f_ref2))
        print(f'{xc:6s}: dE_abs={(e_g1-e_ref1)*1e3:+.3f} mHa, dE_rel={dE_rel:+.4f} mHa, max|F-FD|={err_fd:.2e}, max|F-ref|={err_ref:.2e}')
        assert abs(dE_rel) < 0.35, f'{xc}: dE_rel={dE_rel} mHa'
        assert err_fd < 5e-5, f'{xc}: err_fd={err_fd}'
        assert err_ref < 3e-3, f'{xc}: err_ref={err_ref}'


def test_charged_molecule():
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='gth-dzvp', pseudo='gth-pbe', charge=-1, verbose=0)
    ref = dft.RKS(mol, xc='PBE'); ref.conv_tol = 1e-11; ref.grids.level = 4; e_ref = ref.kernel()
    mf = make_gpw_ref_rks(mol, xc='PBE', h=0.20, vacuum=4.5, remove_moment=9); mf.conv_tol = 1e-11; e_gpw = mf.kernel()
    f_gpw = gpw_ref_grad(mf)
    f_ref = ref.nuc_grad_method().kernel()
    print(f'OH- PBE: dE={(e_gpw-e_ref)*1e3:+.3f} mHa, max|F-ref|={np.max(np.abs(f_gpw-f_ref)):.2e}')
    assert np.max(np.abs(f_gpw - f_ref)) < 5e-4


if __name__ == '__main__':
    test_variational_adjoint_and_electron_conservation()
    test_scf_and_forces_pbe_b3lyp_wb97x()
    test_charged_molecule()
