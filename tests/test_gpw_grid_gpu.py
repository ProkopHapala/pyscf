'''Phase 2 tests: OpenCL GPW fine-grid chain (interp/restrict, DST Poisson + remove_moment=9,
FD6 GGA XC for PBE / B3LYP / wB97X, smooth rho_ion + force) vs CPU GPWRef + PTCDA timing.'''
import time
import numpy as np
import pyopencl as cl
from pyscf import dft, gto
from pyscf.OpenCL.gpw_ref import GPWRef, restrict3d
from pyscf.OpenCL.gpw_grid import GPWGridChainGPU


def test_grid_chain_parity_pbe_b3lyp_wb97x():
    mol = gto.M(atom='O 0 0 0; H 0 0.80 0.62; H 0 -0.757 0.587', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    mf = dft.RKS(mol, xc='PBE')
    mf.conv_tol = 1e-10
    mf.kernel()
    dm = mf.make_rdm1()

    for xc in ('PBE', 'B3LYP', 'WB97X'):
        ref = GPWRef(mol, xc=xc, h=0.20, vacuum=4.0, r_ion=0.7, remove_moment=9, fd_order=3)
        e_es_ref, e_xc_ref, _ = ref.veff_and_energy(dm)
        rho_f_ref, v_es_ref, v_eff_f_ref, v_eff_c_ref, _, _ = ref._last
        # Separate rho_sc and tight residual
        phi_sc = ref.ao_sc[0]
        rho_sc = np.einsum('gi,ij,gj->g', phi_sc, dm, phi_sc).astype(np.float32)
        drho_f = np.zeros(ref.Nf, dtype=np.float32)
        pt, ps = ref.ao_tf[0], ref.ao_sf[0]
        drho_f.reshape(-1)[ref.tight_idx] = np.einsum('gi,ij,gj->g', pt, dm, pt + 2.0 * ps).astype(np.float32)

        # Reference ion force
        R = mol.atom_coords(); Z = mol.atom_charges(); alpha = 0.5 / ref.r_ion**2; pref = (alpha / np.pi)**1.5
        vf_flat = v_es_ref.ravel() * ref.dvf
        f_ion_ref = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            d = ref.coords_f - R[ia]
            d2 = np.einsum('gx,gx->g', d, d)
            f_ion_ref[ia] = 2.0 * alpha * np.einsum('g,gx->x', vf_flat * (-Z[ia] * pref * np.exp(-alpha * d2)), d)

        gpu = GPWGridChainGPU(ref.Nc, ref.origin_c, ref.hc, xc=xc, r_ion=0.7, remove_moment=9, fd_order=3)
        gpu.set_atoms(mol.atom_coords(), mol.atom_charges())
        b_rc = cl.Buffer(gpu.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(rho_sc))
        b_df = cl.Buffer(gpu.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(drho_f))
        gpu.interpolate_coarse_f32(b_rc)
        gpu.add_tight_f32(b_df)
        e_es_int, e_xc_gpu = gpu.solve_from_rho_f(n_poisson_iter=2)
        e_es_gpu = e_es_int - ref.e_self + ref.e_ovlp

        # Download arrays to check pointwise parity
        v_es_gpu = np.empty(ref.Nf, dtype=np.float64)
        wv_c_gpu = np.empty(ref.Nc, dtype=np.float32)
        wv_f_gpu = np.empty(ref.Nf, dtype=np.float32)
        cl.enqueue_copy(gpu.queue, v_es_gpu, gpu.b_phi)
        cl.enqueue_copy(gpu.queue, wv_c_gpu, gpu.b_wv_c)
        cl.enqueue_copy(gpu.queue, wv_f_gpu, gpu.b_wv_f)
        f_ion_gpu = gpu.force_rho_ion()

        err_es = abs(e_es_gpu - e_es_ref)
        err_xc = abs(e_xc_gpu - e_xc_ref)
        err_phi = np.max(np.abs(v_es_gpu - v_es_ref))
        # Compare weighted potential on non-vacuum region (where rho > 1e-6; vacuum has rho < 1e-8)
        rho_c_ref = restrict3d(rho_f_ref)
        m_act = rho_c_ref > 1e-6
        err_wvc = np.max(np.abs(wv_c_gpu[m_act] - (v_eff_c_ref[m_act] * ref.dvc)))
        err_fion = np.max(np.abs(f_ion_gpu - f_ion_ref))
        print(f'{xc:6s} (mode={gpu.xc_mode}): dE_es={err_es:.2e}, dE_xc={err_xc:.2e}, max|dphi|={err_phi:.2e}, max|dwv_c(act)|={err_wvc:.2e}, max|dF_ion|={err_fion:.2e}')
        assert err_es < 1e-6, f'{xc}: err_es={err_es}'
        assert err_xc < 2e-5, f'{xc}: err_xc={err_xc}'
        assert err_phi < 5e-6, f'{xc}: err_phi={err_phi}'
        assert err_wvc < 1e-4, f'{xc}: err_wvc={err_wvc}'
        assert err_fion < 1e-6, f'{xc}: err_fion={err_fion}'


def test_ptcda_grid_chain_timing():
    mol = gto.M(atom='data/xyz/PTCDA.xyz', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    hc = 0.20 / 0.529177210903
    vac = 3.5 / 0.529177210903
    R = mol.atom_coords()
    cmin, cmax = R.min(0) - vac, R.max(0) + vac
    Nc = tuple(int(np.ceil((cmax[i] - cmin[i]) / hc)) for i in range(3))
    origin_c = 0.5 * (cmin + cmax) - 0.5 * (np.array(Nc) - 1) * hc
    for xc in ('PBE', 'WB97X', 'B3LYP'):
        gpu = GPWGridChainGPU(Nc, origin_c, hc, xc=xc, r_ion=0.7, remove_moment=9, fd_order=3)
        gpu.set_atoms(R, mol.atom_charges())
        # Fill plausible smooth density on coarse grid
        rho_c = np.zeros(Nc, dtype=np.float32)
        rho_c[Nc[0] // 4:3 * Nc[0] // 4, Nc[1] // 4:3 * Nc[1] // 4, Nc[2] // 4:3 * Nc[2] // 4] = 0.05
        b_rc = cl.Buffer(gpu.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=rho_c)
        gpu.interpolate_coarse_f32(b_rc)
        gpu.solve_from_rho_f()  # warm
        gpu.queue.finish()
        t0 = time.perf_counter()
        nrep = 5
        for _ in range(nrep):
            gpu.interpolate_coarse_f32(b_rc)
            gpu.solve_from_rho_f()
        gpu.queue.finish()
        dt = (time.perf_counter() - t0) * 1e3 / nrep
        t1 = time.perf_counter()
        gpu.force_rho_ion()
        gpu.queue.finish()
        df = (time.perf_counter() - t1) * 1e3
        print(f'PTCDA fine grid {gpu.Nf} {xc:6s} (mode={gpu.xc_mode}): chain={dt:.2f} ms/call, force_ion={df:.2f} ms')


if __name__ == '__main__':
    test_grid_chain_parity_pbe_b3lyp_wb97x()
    test_ptcda_grid_chain_timing()
