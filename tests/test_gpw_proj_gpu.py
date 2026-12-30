'''Phase 3 tests: OpenCL 2-level GTO Block-GEMM projector parity (rho, Vmat, 1st-deriv force,
determinism, Verlet skin) against CPU GPWRef + PTCDA timing.'''
import time
import numpy as np
import pyopencl as cl
from pyscf import dft, gto
from pyscf.OpenCL.gpw_ref import GPWRef
from pyscf.OpenCL.gpw_grid import GPWGridChainGPU
from pyscf.OpenCL.gpw_proj import GPWProjectorGPU


def test_projector_parity_h2o_and_benzene():
    for label, atom in [
        ('H2O', 'O 0 0 0; H 0 0.80 0.62; H 0 -0.757 0.587'),
        ('benzene', 'data/xyz/benzene.xyz'),
    ]:
        mol = gto.M(atom=atom, basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
        mf = dft.RKS(mol, xc='PBE')
        mf.conv_tol = 1e-10
        mf.kernel()
        dm = mf.make_rdm1()

        ref = GPWRef(mol, xc='PBE', h=0.20, vacuum=4.0, r_ion=0.7, remove_moment=9, fd_order=3)
        e_es_ref, e_xc_ref, V_ref = ref.veff_and_energy(dm)
        rho_f_ref = ref._last[0]
        from pyscf.gto import pp_int
        f_grid_ref = ref.grad_grid(dm) - ref.g_ovlp - pp_int.hcore_short_grad(mol, dm, ref.r_ion)

        grid = GPWGridChainGPU(ref.Nc, ref.origin_c, ref.hc, xc='PBE', r_ion=0.7, remove_moment=9, fd_order=3)
        grid.set_atoms(mol.atom_coords(), mol.atom_charges())
        proj = GPWProjectorGPU(mol, ref.Nc, ref.origin_c, ref.hc, alpha_cut=ref.alpha_cut, r_skin=0.2)

        proj.project_density(dm, grid, write_X=False)
        rho_f_gpu = np.empty(ref.Nf, dtype=np.float64)
        cl.enqueue_copy(grid.queue, rho_f_gpu, grid.b_rho_f)

        e_es_int, e_xc_gpu = grid.solve_from_rho_f(n_poisson_iter=2)
        e_es_gpu = e_es_int - ref.e_self + ref.e_ovlp
        V_gpu = proj.assemble_vmat(grid)
        # Determinism check (64-bit integer accumulation)
        V_gpu2 = proj.assemble_vmat(grid)
        assert np.array_equal(V_gpu, V_gpu2), 'Vmat not bitwise deterministic!'

        f_pot_gpu = proj.compute_pot_force(dm, grid)
        f_ion_gpu = grid.force_rho_ion()
        f_grid_gpu = f_pot_gpu + f_ion_gpu

        err_rho = np.max(np.abs(rho_f_gpu - rho_f_ref))
        err_ne = abs(rho_f_gpu.sum() * ref.dvf - mol.nelectron)
        err_es = abs(e_es_gpu - e_es_ref)
        err_xc = abs(e_xc_gpu - e_xc_ref)
        err_V = np.max(np.abs(V_gpu - V_ref))
        err_F = np.max(np.abs(f_grid_gpu - f_grid_ref))
        print(f'{label:8s}: max|drho|={err_rho:.2e}, dNe={err_ne:.2e}, dE_es={err_es:.2e}, dE_xc={err_xc:.2e}, max|dV|={err_V:.2e}, max|dF|={err_F:.2e} (coarse={proj._coarse["n_tasks"]} blks, tight={proj._fine["n_tasks"]} blks)')
        assert err_rho < 1e-5, err_rho
        assert err_ne < 1e-5, err_ne
        assert err_es < 1e-5, err_es
        assert err_xc < 1e-5, err_xc
        assert err_V < 5e-5, err_V
        assert err_F < 5e-5, err_F

        # Verlet skin test: displace by 0.1 Bohr (< 0.2 skin) -> skin hit, matches full rebuild!
        if label == 'H2O':
            c_new = mol.atom_coords() + np.array([[0.05, -0.04, 0.03], [-0.02, 0.05, -0.01], [0.01, -0.02, 0.04]])
            proj.set_positions(c_new)
            assert proj.stats['skin_hits'] == 1
            grid.set_atoms(c_new, mol.atom_charges())
            proj.project_density(dm, grid)
            grid.solve_from_rho_f(n_poisson_iter=2)
            V_skin = proj.assemble_vmat(grid)
            proj.set_positions(c_new, force_rebuild=True)
            proj.project_density(dm, grid)
            grid.solve_from_rho_f(n_poisson_iter=2)
            V_full = proj.assemble_vmat(grid)
            err_skin = np.max(np.abs(V_skin - V_full))
            print(f'  Verlet skin PASS: max|V_skin - V_full| = {err_skin:.2e}')
            assert err_skin < 1e-6


def test_ptcda_projector_timing():
    mol = gto.M(atom='data/xyz/PTCDA.xyz', basis='gth-dzvp', pseudo='gth-pbe', verbose=0)
    hc = 0.20 / 0.529177210903
    vac = 3.5 / 0.529177210903
    R = mol.atom_coords()
    cmin, cmax = R.min(0) - vac, R.max(0) + vac
    Nc = tuple(int(np.ceil((cmax[i] - cmin[i]) / hc)) for i in range(3))
    origin_c = 0.5 * (cmin + cmax) - 0.5 * (np.array(Nc) - 1) * hc

    t0 = time.perf_counter()
    grid = GPWGridChainGPU(Nc, origin_c, hc, xc='PBE', r_ion=0.7, remove_moment=9, fd_order=3)
    grid.set_atoms(R, mol.atom_charges())
    proj = GPWProjectorGPU(mol, Nc, origin_c, hc, alpha_cut=2.0, r_skin=0.2)
    t_init = (time.perf_counter() - t0) * 1e3
    dm = np.eye(mol.nao) * (mol.nelectron / mol.nao)

    # Warm
    proj.project_density(dm, grid)
    grid.solve_from_rho_f()
    proj.assemble_vmat(grid)
    proj.compute_pot_force(dm, grid)
    grid.queue.finish()

    # Timed steady-state SCF operations (cached Phi!)
    nrep = 5
    t_rho = t_grid = t_vmat = 0.0
    for _ in range(nrep):
        grid.queue.finish(); ta = time.perf_counter()
        proj.project_density(dm, grid)
        grid.queue.finish(); tb = time.perf_counter()
        grid.solve_from_rho_f()
        grid.queue.finish(); tc = time.perf_counter()
        proj.assemble_vmat(grid)
        grid.queue.finish(); td = time.perf_counter()
        t_rho += tb - ta; t_grid += tc - tb; t_vmat += td - tc
    t_rho *= 1e3 / nrep; t_grid *= 1e3 / nrep; t_vmat *= 1e3 / nrep

    # Timed force + skin move
    grid.queue.finish(); tf0 = time.perf_counter()
    proj.compute_pot_force(dm, grid)
    grid.force_rho_ion()
    grid.queue.finish(); tf1 = time.perf_counter()

    R2 = R + 0.02
    tm0 = time.perf_counter()
    proj.set_positions(R2)
    grid.set_atoms(R2, mol.atom_charges())
    proj.project_density(dm, grid)  # includes Phi eval once for new geom!
    grid.queue.finish(); tm1 = time.perf_counter()

    print(f'PTCDA gth-dzvp GPW GPU (Nc={Nc}, Nf={grid.Nf}, coarse={proj._coarse["n_tasks"]} blks [{len(proj._coarse["batches"])} batch], tight={proj._fine["n_tasks"]} blks):')
    print(f'  init={t_init:.0f} ms | per-SCF: rho={t_rho:.2f} ms + grid_chain={t_grid:.2f} ms + vmat={t_vmat:.2f} ms = {t_rho+t_grid+t_vmat:.2f} ms!')
    print(f'  force(pot+ion)={(tf1-tf0)*1e3:.2f} ms | skin_move+Phi+rho={(tm1-tm0)*1e3:.2f} ms (skin_hits={proj.stats["skin_hits"]})')


if __name__ == '__main__':
    test_projector_parity_h2o_and_benzene()
    test_ptcda_projector_timing()
