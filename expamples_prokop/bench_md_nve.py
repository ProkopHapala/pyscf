#!/usr/bin/env python3
'''NVE dynamics with the pyscf.md integrator: time per step, SCF cycles and drift of the conserved energy.

  PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -u expamples_prokop/bench_md_nve.py --mol benzene --basis ccpvdz --steps 100
--old: last density as guess and the former thresholds (conv_tol 1e-6, conv_tol_grad 1e-5, conv_check).
'''
import argparse, os, sys, time
import numpy as np
from pyscf import dft, gto, md
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_md_scf_cycle import read_xyz
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
from pyscf.OpenCL.xc_grid import XCGridPlan
from pyscf.scf.shadow import ShadowMD

ap = argparse.ArgumentParser()
ap.add_argument('--mol', default='PTCDA'); ap.add_argument('--basis', default='6-31g'); ap.add_argument('--steps', type=int, default=15); ap.add_argument('--dt-fs', type=float, default=1.)
ap.add_argument('--T', type=float, default=300.); ap.add_argument('--df', help='df_build_mode, e.g. j_only or j_direct'); ap.add_argument('--old', action='store_true'); ap.add_argument('--tolg', type=float); ap.add_argument('--vmat-eps', type=float, help='XCGridPlan.vmat_inc_eps, 0 = full vmat every cycle'); ap.add_argument('--save', help='npy file for E_tot per step'); ap.add_argument('--profile', default='production_box_gemm_gto')
ap.add_argument('--xc', default='PBE'); ap.add_argument('--k', type=int, default=2, help='exchange of hybrids: 2 density fitting, 3 COSX'); ap.add_argument('--levels', type=int, nargs=2, help='COSX grid levels, default cosx.LEVELS')
ap.add_argument('--xc-coarse', type=int, help='coarse grid level of two-grid XC')
ap.add_argument('--shadow', action='store_true', help='one SCF cycle per step, scf/shadow.py:ShadowMD'); ap.add_argument('--carry', type=float, default=0, help='with_df.cosx_carry, needs --k 3'); ap.add_argument('--xc-eval', help='cpu for functionals other than PBE, PBE0, wB97 family')
a = ap.parse_args()
if a.vmat_eps is not None:
    XCGridPlan.vmat_inc_eps = a.vmat_eps
mol = gto.M(atom=read_xyz(a.mol), basis=a.basis, verbose=0)
mf = dft.RKS(mol, xc=a.xc).density_fit()
mf.with_df.cosx_levels, mf.with_df.cosx_carry = a.levels, a.carry
mf.grids.level = 2
apply_gpu_profile(mf, a.profile, df_build_mode=a.df, k_backend=a.k, xc_coarse_level=a.xc_coarse, xc_eval=a.xc_eval)
if a.old:
    mf.conv_tol, mf.conv_tol_grad, mf.conv_check, mf.dm_extrapolation = 1e-6, 1e-5, True, 0
# own generator: runs that differ only in SCF settings must start from identical velocities
m = mol.atom_mass_list(isotope_avg=True)[:, None] * 1822.888486
v = np.random.default_rng(1).normal(size=(mol.natm, 3)) * np.sqrt(a.T * 3.1668116e-6 / m)
v -= (m * v).sum(0) / m.sum()
if a.tolg:
    mf.conv_tol_grad = a.tolg
g = ShadowMD(mf) if a.shadow else mf.nuc_grad_method().as_scanner()
rows, t = [], [time.perf_counter()]


def cb(env):
    s = env['self']
    t.append(time.perf_counter())
    rows.append((t[-1] - t[-2], g.base.cycles, s.epot + s.ekin, s.ekin, g.base.converged, getattr(g, 'res', 0)))


it = md.NVE(g, dt=a.dt_fs * 41.341, steps=a.steps, veloc=v, verbose=0, stdout=open(os.devnull, 'w'))
it.callback = cb
it.kernel()
r = np.array(rows, dtype=float)
w = r[8:]
x = np.arange(len(w)) * a.dt_fs
fit = np.polyfit(x, w[:, 2], 1)
print(f'{a.mol} {a.basis} {a.xc} K{a.k} coarse {a.xc_coarse} {"shadow" if a.shadow else "old" if a.old else "new"} carry {a.carry}: cycles {r[:, 1].astype(int).tolist()}')
if a.shadow:
    print('residual, every 5th step:', ' '.join(f'{x:.0e}' for x in r[::5, 5]))
print(f'== steps 8+: {np.median(w[:, 0])*1e3:.0f} ms/step, {w[:, 1].mean():.1f} cycles, converged {bool(r[:, 4].all())} | E_tot drift {fit[0]*1e3/mol.natm*1e6:+.2f} uHa/atom/ps, fluctuation {(w[:, 2] - np.polyval(fit, x)).std()*1e6:.1f} uHa (E_kin {w[:, 3].mean()*1e3:.1f} mHa)', flush=True)
if a.save:
    np.save(a.save, r[:, 2])
