#!/usr/bin/env python3
'''Wall time of whole MD steps (setup + SCF + forces) as a user calls them.

full: serial DF.build, forces by the CPU reference code; j_only: overlapped J-only setup, XC force on GPU + screened J force.

  PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u expamples_prokop/bench_md_steps.py --mol PTCDA --basis 6-31g
Run on an idle machine: a background compile doubles the times.
'''
import argparse, os, sys, time
import numpy as np
from pyscf import dft, gto, lib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_md_scf_cycle import project_dm0_from_mo, read_xyz
from pyscf.OpenCL.box_gemm import build_grids_gpu
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, prepare_df_for_scf


def run(name, basis, mode, nsteps, fthreads=8, profile='production_box_gemm_gto'):
    mo, rows = None, []
    for i in range(nsteps + 1):  # step 0 = kernel compile + minao guess, not in the median
        lib.num_threads(4)
        mol = gto.M(atom=read_xyz(name, jitter_bohr=[0, .02, .01, .015, .005][i % 5]), basis=basis, verbose=0)
        t0 = time.perf_counter()
        mf = dft.RKS(mol, xc='PBE').density_fit()
        mf.grids.level = 2
        s, h = mf.get_ovlp(), mf.get_hcore()
        mf.get_ovlp, mf.get_hcore = (lambda *a, s=s: s), (lambda *a, h=h: h)
        if mode == 'full':
            build_grids_gpu(mf.grids)
            prepare_df_for_scf(mf, build_threads=8, build_mode='full')
        apply_gpu_profile(mf, profile)
        t1 = time.perf_counter()
        e = mf.kernel(dm0=project_dm0_from_mo(*mo, s) if mo else None)
        t2 = time.perf_counter()
        lib.num_threads(fthreads)
        g = mf.nuc_grad_method()
        if mode == 'full':
            g.grids = mf.grids.copy()  # not the grids of the GPU plan -> CPU path
        f = g.kernel()
        t3 = time.perf_counter()
        mo = mf.mo_coeff, mf.mo_occ
        rows.append((t1 - t0, t2 - t1, t3 - t2, t3 - t0))
        print(f'{mode:6s} step {i}: setup {rows[-1][0]*1e3:5.0f}  scf {rows[-1][1]*1e3:5.0f}  forces {rows[-1][2]*1e3:5.0f}  total {rows[-1][3]*1e3:5.0f} ms  cycles {mf.cycles} conv {mf.converged}  E {e:.7f}  max|F| {abs(f).max():.6f}', flush=True)
    return np.median(np.array(rows[1:]), axis=0) * 1e3


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mol', default='PTCDA'); ap.add_argument('--basis', default='6-31g'); ap.add_argument('--steps', type=int, default=3); ap.add_argument('--force-threads', type=int, default=8)
    a = ap.parse_args()
    for mode in ('full', 'j_only'):
        r = run(a.mol, a.basis, mode, a.steps, a.force_threads)
        print(f'== {mode:6s} median of steps 1-{a.steps}: setup {r[0]:.0f}  scf {r[1]:.0f}  forces {r[2]:.0f}  total {r[3]:.0f} ms', flush=True)
