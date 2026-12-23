#!/usr/bin/env python3
"""Full SCF + MD-step / geometry-update breakdown benchmark (CPU vs GPU XC profiles).

Measures EVERYTHING required for an MD step or geometry scan step:
  1. Per-geometry precompute (setup):
     - grids.build() (atomic grids + Becke partition + spatial sort + non0tab)
     - 1e integrals (S overlap + T + V_nuc = get_hcore / get_ovlp)
     - DF cderi build (with_df.build(), timed with df_threads)
     - XC GPU setup (compile/Hermite/GTO + screening CSR + buffer upload)
  2. SCF loop (conv_tol from --conv-tol or the profile, conv_tol_grad=1e-5):
     - Total SCF wall, cycle count, converged flag, |dE| vs CPU ref
     - Per-cycle mean breakdown: get_veff (XC + DF J), diag/eig, DIIS/other
  3. Simulated 2nd MD step (warm OpenCL compile cache, perturbed geometry + warm dm0):
     - Shows real steady-state MD step cost without one-time OpenCL JIT compile!

Usage (when GPU is free):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/prokophapala/git/pyscf \\
    python3 -u expamples_prokop/bench_md_scf_cycle.py --mol benzene --basis ccpvdz --grid-level 2
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/prokophapala/git/pyscf \\
    python3 -u expamples_prokop/bench_md_scf_cycle.py --mol PTCDA --basis 6-31g --grid-level 2 --df-threads 4
"""
import argparse
import gc
import os
import re
import time
import numpy as np
from pyscf import dft, gto, lib

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
XYZ_DIR = os.path.join(REPO, 'data', 'xyz')

DEFAULT_PROFILES = (
    'cpu_reference',
    'production_radial_screened_splitk',
    'production_box_gemm',
    'production_box_gemm_gto',
    'production_box_gemm_gto_exact',
)


def read_xyz(name, jitter_bohr=0.0, seed=7):
    path = os.path.join(XYZ_DIR, f'{name}.xyz')
    with open(path) as f:
        lines = f.readlines()
    natom = int(lines[0].strip())
    rng = np.random.default_rng(seed)
    atoms = []
    for line in lines[2:2 + natom]:
        parts = line.split()
        if re.match(r'^[A-Z][a-z]?$', parts[0]):
            xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            if jitter_bohr > 0.0:
                xyz = xyz + rng.normal(scale=jitter_bohr * 0.529177, size=3)
            atoms.append(f'{parts[0]} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f}')
    return '; '.join(atoms)


def _instrument_scf(mf):
    """Wrap get_hcore, get_ovlp, get_jk (DF J), get_veff, eig to time every stage cleanly."""
    rec = {'hcore': 0.0, 'ovlp': 0.0, 'j': 0.0, 'veff': 0.0, 'eig': 0.0, 'n_veff': 0, 'n_j': 0, 'n_eig': 0}

    orig_hcore = mf.get_hcore
    orig_ovlp = mf.get_ovlp
    orig_get_j = mf.get_j
    orig_veff = mf.get_veff
    orig_eig = mf.eig

    def timed_hcore(*a, **kw):
        t0 = time.perf_counter()
        out = orig_hcore(*a, **kw)
        rec['hcore'] += time.perf_counter() - t0
        return out

    def timed_ovlp(*a, **kw):
        t0 = time.perf_counter()
        out = orig_ovlp(*a, **kw)
        rec['ovlp'] += time.perf_counter() - t0
        return out

    def timed_get_j(*a, **kw):
        t0 = time.perf_counter()
        out = orig_get_j(*a, **kw)
        rec['j'] += time.perf_counter() - t0
        rec['n_j'] += 1
        return out

    def timed_veff(*a, **kw):
        t0 = time.perf_counter()
        out = orig_veff(*a, **kw)
        rec['veff'] += time.perf_counter() - t0
        rec['n_veff'] += 1
        return out

    def timed_eig(*a, **kw):
        t0 = time.perf_counter()
        out = orig_eig(*a, **kw)
        rec['eig'] += time.perf_counter() - t0
        rec['n_eig'] += 1
        return out

    mf.get_hcore = timed_hcore
    mf.get_ovlp = timed_ovlp
    mf.get_j = timed_get_j
    mf.get_veff = timed_veff
    mf.eig = timed_eig
    return rec


def project_dm0_from_mo(mo_coeff, mo_occ, s_new):
    """Idempotent MO-projected initial density for a new MD geometry:
    D0 = 2 * C_occ @ (C_occ^T S_new C_occ)^(-1) @ C_occ^T  (exact Tr(D0 S_new) = Nelec).
    """
    c_occ = mo_coeff[:, mo_occ > 0]
    m = c_occ.T @ s_new @ c_occ
    c_orth = np.linalg.solve(m, c_occ.T)
    return 2.0 * (c_occ @ c_orth)


def run_one_step(mol, profile, grid_level, df_threads, dm0=None, mo_prev=None, reset_cl=True,
                 e_ref=None, gpu_grids=False, scf_threads=1, conv_tol=None):
    from pyscf.OpenCL import init_device, reset_opencl
    from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, get_profile, prepare_df_for_scf
    from pyscf.OpenCL.xc_grid import clear_xc_plan_cache
    from pyscf.OpenCL.box_gemm import build_grids_gpu

    if profile != 'cpu_reference' and reset_cl:
        reset_opencl()
        clear_xc_plan_cache()
        init_device(quiet=True)

    mf = dft.RKS(mol, xc='PBE').density_fit()
    mf.grids.level = grid_level
    mf.conv_tol = 1e-8
    mf.conv_tol_grad = 1e-5
    mf.max_cycle = 50
    mf.verbose = 0

    # Stage 1: Grids build
    lib.num_threads(scf_threads)
    t0 = time.perf_counter()
    if gpu_grids and profile != 'cpu_reference':
        build_grids_gpu(mf.grids, with_non0tab=False)
    else:
        mf.grids.build(with_non0tab=(profile == 'cpu_reference'))
    t_grids = (time.perf_counter() - t0) * 1e3

    # Stage 2: 1e integrals (S, hcore) explicitly timed before SCF
    t0 = time.perf_counter()
    s1e = mf.get_ovlp()
    t_ovlp = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    h1e = mf.get_hcore()
    t_hcore = (time.perf_counter() - t0) * 1e3
    # Cache so SCF does not rebuild them twice
    mf.get_ovlp = lambda *a, **kw: s1e
    mf.get_hcore = lambda *a, **kw: h1e

    if mo_prev is not None:
        dm0 = project_dm0_from_mo(mo_prev[0], mo_prev[1], s1e)

    # Stage 3: DF cderi build (incore)
    t0 = time.perf_counter()
    prepare_df_for_scf(mf, storage='incore', require_incore=True, build_threads=df_threads,
                       build_mode=None if profile == 'cpu_reference' else get_profile(profile).get('df_build_mode'))
    t_df = (time.perf_counter() - t0) * 1e3

    # Stage 4: XC GPU setup (compile + tables + screen CSR + buffers)
    t0 = time.perf_counter()
    if profile != 'cpu_reference':
        # DF already prepared above; set setup=True to run XC plan setup only
        apply_gpu_profile(mf, profile, setup=True, df_storage='incore')
    t_xc_setup = (time.perf_counter() - t0) * 1e3

    if conv_tol is not None:
        mf.conv_tol = conv_tol  # after apply_gpu_profile, which sets the profile default

    # Stage 5: Full SCF loop
    lib.num_threads(scf_threads)
    rec = _instrument_scf(mf)
    t0 = time.perf_counter()
    if dm0 is not None:
        e_tot = mf.kernel(dm0=dm0)
    else:
        e_tot = mf.kernel()
    t_scf = (time.perf_counter() - t0) * 1e3

    n_cyc = max(mf.cycles, 1)
    t_veff_ms = rec['veff'] * 1e3
    t_j_ms = rec['j'] * 1e3
    t_xc_ms = max(0.0, t_veff_ms - t_j_ms)  # approximate when overlap_j_xc=False; note overlap hides J
    t_eig_ms = rec['eig'] * 1e3
    t_other_ms = max(0.0, t_scf - t_veff_ms - t_eig_ms)
    t_setup_tot = t_grids + t_ovlp + t_hcore + t_df + t_xc_setup
    t_md_tot = t_setup_tot + t_scf
    de = abs(e_tot - e_ref) if e_ref is not None else 0.0

    dm_out = mf.make_rdm1()
    mo_out = (mf.mo_coeff.copy(), mf.mo_occ.copy())
    conv_out = bool(mf.converged)
    cyc_out = int(mf.cycles)
    if hasattr(mf, 'with_df') and mf.with_df is not None:
        mf.with_df.reset()
    mf._xc_gpu_plan = None
    del mf, s1e, h1e
    gc.collect()
    return dict(
        profile=profile, e_tot=e_tot, de=de, converged=conv_out, cycles=cyc_out,
        t_grids=t_grids, t_1e=t_ovlp + t_hcore, t_df=t_df, t_xc_setup=t_xc_setup,
        t_setup=t_setup_tot, t_scf=t_scf, t_md=t_md_tot,
        veff_cyc=t_veff_ms / max(rec['n_veff'], 1),
        j_cyc=t_j_ms / max(rec['n_j'], 1),
        xc_cyc=t_xc_ms / max(rec['n_veff'], 1),
        eig_cyc=t_eig_ms / max(rec['n_eig'], 1),
        other_cyc=t_other_ms / n_cyc,
        dm=dm_out, mo=mo_out,
    )


def print_row(tag, r):
    print(f"{tag:<34s} | setup={r['t_setup']:6.0f} (grd={r['t_grids']:4.0f} 1e={r['t_1e']:3.0f} df={r['t_df']:4.0f} xc={r['t_xc_setup']:4.0f}) "
          f"| scf={r['t_scf']:6.0f} ({r['cycles']:2d}c {'OK' if r['converged'] else 'NO'}) "
          f"[veff={r['veff_cyc']:5.1f} j={r['j_cyc']:4.1f} eig={r['eig_cyc']:4.1f} oth={r['other_cyc']:4.1f}] "
          f"| MD={r['t_md']:6.0f}ms | dE={r['de']:.1e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mol', default='benzene')
    ap.add_argument('--basis', default='6-31g')
    ap.add_argument('--grid-level', type=int, default=2)
    ap.add_argument('--df-threads', type=int, default=4)
    ap.add_argument('--scf-threads', type=int, default=1)
    ap.add_argument('--conv-tol', type=float, default=None, help='Override conv_tol for all runs (default: 1e-8 CPU, profile value on GPU)')
    ap.add_argument('--gpu-grids', action='store_true', help='Use GPU OpenCL Becke partition for grids.build on GPU profiles')
    ap.add_argument('--project-dm0', action='store_true', help='Project step-1 MOs under S_new for idempotent MD2 initial guess')
    ap.add_argument('--profiles', nargs='+', default=list(DEFAULT_PROFILES))
    ap.add_argument('--md-step2', action='store_true', help='Also time a perturbed 2nd MD step with warm CL + dm0')
    args = ap.parse_args()

    lib.num_threads(args.scf_threads)

    mol1 = gto.M(atom=read_xyz(args.mol), basis=args.basis, verbose=0)
    mol2 = gto.M(atom=read_xyz(args.mol, jitter_bohr=0.02), basis=args.basis, verbose=0) if args.md_step2 else None
    print(f"=== Full SCF + MD-step Breakdown: {args.mol} ({args.basis}, grid={args.grid_level}, "
          f"df_thr={args.df_threads}, scf_thr={args.scf_threads}, gpu_grids={args.gpu_grids}, proj_dm0={args.project_dm0}) "
          f"natm={mol1.natm} nao={mol1.nao_nr()} ===\n", flush=True)

    e_ref1 = None
    e_ref2 = None
    for prof in args.profiles:
        r1 = run_one_step(mol1, prof, args.grid_level, args.df_threads, dm0=None, reset_cl=True,
                          e_ref=e_ref1, gpu_grids=args.gpu_grids, scf_threads=args.scf_threads, conv_tol=args.conv_tol)
        if prof == 'cpu_reference':
            e_ref1 = r1['e_tot']
        print_row(f'{prof} [step1]', r1)
        if mol2 is not None:
            r2 = run_one_step(mol2, prof, args.grid_level, args.df_threads,
                              dm0=None if args.project_dm0 else r1['dm'],
                              mo_prev=r1['mo'] if args.project_dm0 else None,
                              reset_cl=False, e_ref=e_ref2, gpu_grids=args.gpu_grids, scf_threads=args.scf_threads, conv_tol=args.conv_tol)
            if prof == 'cpu_reference':
                e_ref2 = r2['e_tot']
            print_row(f'{prof} [MD2  ]', r2)


if __name__ == '__main__':
    main()
