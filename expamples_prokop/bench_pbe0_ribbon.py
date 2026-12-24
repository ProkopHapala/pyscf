"""PBE0 (or --func) / def2-SVP SCF (and forces) of H-bonded ribbons with exchange on the GPU or CPU.

  PYTHONPATH=$PWD OMP_NUM_THREADS=8 python3 expamples_prokop/bench_pbe0_ribbon.py --rings 3 --grid 1 --k gpu [--state A --charge -1 --force]
--k cpu --xc cpu is the path before OpenCL/df_k.py.
"""
import argparse, os, time
import numpy as np
from pyscf import dft, gto, lib
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile

ap = argparse.ArgumentParser()
ap.add_argument('--rings', type=int, default=3)
ap.add_argument('--state', default='A')
ap.add_argument('--charge', type=int, default=-1)
ap.add_argument('--grid', type=int, default=1)
ap.add_argument('--k', choices=('gpu', 'cpu'), default='gpu')
ap.add_argument('--xc', choices=('gpu', 'cpu'), default='gpu')
ap.add_argument('--func', default='PBE0', help='e.g. HSE06, CAMB3LYP, WB97X; anything but PBE0 needs --xc cpu')
ap.add_argument('--conv_tol', type=float, default=1e-6)
ap.add_argument('--force', action='store_true')
ap.add_argument('--dir', default=os.path.expanduser('~/git/SPAMMM/ERC2026/edge_junction_models'))
a = ap.parse_args()

T = {}
def timed(obj, name, key):
    f = getattr(obj, name)
    def g(*args, **kw):
        t = time.perf_counter(); r = f(*args, **kw)
        T.setdefault(key, []).append(time.perf_counter() - t)
        return r
    setattr(obj, name, g)

mol = gto.M(atom=f'{a.dir}/{a.rings}_ring{"s" * (a.rings > 1)}_state{a.state}.xyz', basis='def2svp', charge=a.charge, spin=a.charge % 2, verbose=3)
mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=a.func).density_fit()
mf.grids.level = a.grid
t0 = time.perf_counter()
apply_gpu_profile(mf, 'production_box_gemm_gto', k_backend=2 if a.k == 'gpu' else 1, xc_eval=a.xc)
mf.conv_tol = a.conv_tol
t1 = time.perf_counter()
for n in ('nr_uks_hermite_onthefly', 'nr_rks_hermite_onthefly'):
    timed(mf._xc_gpu_plan, n, 'XC')
if a.k == 'gpu':
    timed((mf.with_df._k_df or mf.with_df)._k_plan, 'get_k', 'K (GPU)')
timed(mf, 'get_j', 'J (CPU, overlapped)')
timed(mf, 'get_jk', 'get_jk, all calls')
e = mf.kernel()
t2 = time.perf_counter()
print(f'{a.rings} rings {a.state} charge {a.charge} grid {a.grid} K={a.k} XC={a.xc}: {a.func} nao {mol.nao} naux {mf.with_df.auxmol.nao} nelec {mol.nelec} threads {lib.num_threads()}')
print(f'E = {e:.6f} Ha  converged={mf.converged} cycles={mf.cycles}  setup {t1 - t0:.2f} s  SCF {t2 - t1:.2f} s')
for k, v in T.items():
    print(f'  {k:22s} n={len(v):3d} first {v[0]:.3f}  median {np.median(v):.3f}  sum {sum(v):.2f} s')
if a.force:
    grad = mf.nuc_grad_method()
    grad.verbose = 0
    g = grad.kernel()
    print(f'  force {time.perf_counter() - t2:.2f} s  max|g| {abs(g).max():.5f}')
