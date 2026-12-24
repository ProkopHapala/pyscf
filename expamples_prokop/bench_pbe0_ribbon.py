"""PBE0 (or --func) / def2-SVP SCF (and forces) of H-bonded ribbons with exchange on the GPU or CPU.

  PYTHONPATH=$PWD OMP_NUM_THREADS=8 python3 expamples_prokop/bench_pbe0_ribbon.py --rings 3 --grid 1 --k gpu [--state A --charge -1 --force]
--k cpu --xc cpu is the path before OpenCL/df_k.py. --xyz FILE --basis B take any molecule; --cpu is plain PySCF without GPU, e.g. for wB97M-V:
  bench_pbe0_ribbon.py --xyz data/xyz/adenine.xyz --charge 0 --func WB97M_V --basis def2-tzvp --grid 3 --xc cpu --force [--cpu]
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
ap.add_argument('--k', choices=('gpu', 'cosx', 'cpu'), default='gpu', help='gpu: density fitting, cosx: seminumerical (OpenCL/cosx.py)')
ap.add_argument('--xc', choices=('gpu', 'cpu'), default='gpu')
ap.add_argument('--func', default='PBE0', help='e.g. HSE06, CAMB3LYP, WB97X; anything but PBE0 needs --xc cpu')
ap.add_argument('--conv_tol', type=float, default=1e-6)
ap.add_argument('--xyz', default=None)
ap.add_argument('--basis', default='def2svp')
ap.add_argument('--nlc_grid', type=int, default=None, help='grid level of VV10, default --grid')
ap.add_argument('--cpu', action='store_true')
ap.add_argument('--conv_tol_grad', type=float, default=5e-5)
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

mol = gto.M(atom=a.xyz or f'{a.dir}/{a.rings}_ring{"s" * (a.rings > 1)}_state{a.state}.xyz', basis=a.basis, charge=a.charge, spin=a.charge % 2, verbose=3)
mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=a.func).density_fit()
mf.grids.level = a.grid
mf.nlcgrids.level = a.grid if a.nlc_grid is None else a.nlc_grid
t0 = time.perf_counter()
if a.cpu:
    mf.initialize_grids(mol); mf.with_df.build()
else:
    apply_gpu_profile(mf, 'production_box_gemm_gto', k_backend={'gpu': 2, 'cosx': 3, 'cpu': 1}[a.k], xc_eval=a.xc)
mf.conv_tol, mf.conv_tol_grad, mf.conv_check = a.conv_tol, a.conv_tol_grad, False
t1 = time.perf_counter()
if a.cpu:
    for n in ('nr_uks', 'nr_rks'):
        timed(mf._numint, n, 'XC')
    timed(mf._numint, 'nr_nlc_vxc', 'VV10')
else:
    for n in ('nr_uks_hermite_onthefly', 'nr_rks_hermite_onthefly'):
        timed(mf._xc_gpu_plan, n, 'XC (with VV10)')
if a.k != 'cpu' and not a.cpu and mf._numint.libxc.is_hybrid_xc(a.func):
    timed((mf.with_df._k_df or mf.with_df)._k_plan, 'get_k', 'K (GPU)')
timed(mf, 'get_j', 'J (CPU, overlapped)')
timed(mf, 'get_jk', 'get_jk, all calls')
e = mf.kernel()
t2 = time.perf_counter()
print(f'{a.xyz or str(a.rings) + " rings " + a.state} charge {a.charge} grid {a.grid} {"plain CPU" if a.cpu else f"K={a.k} XC={a.xc}"}: {a.basis} {a.func} nao {mol.nao} naux {mf.with_df.auxmol.nao} nelec {mol.nelec} threads {lib.num_threads()}')
print(f'E = {e:.6f} Ha  converged={mf.converged} cycles={mf.cycles}  setup {t1 - t0:.2f} s  SCF {t2 - t1:.2f} s')
for k, v in T.items():
    print(f'  {k:22s} n={len(v):3d} first {v[0]:.3f}  median {np.median(v):.3f}  sum {sum(v):.2f} s')
if a.force:
    grad = mf.nuc_grad_method()
    grad.verbose = 0
    g = grad.kernel()
    print(f'  force {time.perf_counter() - t2:.2f} s  max|g| {abs(g).max():.5f}')
