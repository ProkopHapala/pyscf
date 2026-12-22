#!/usr/bin/env python3
"""A/B wall + OpenCL time of one XC call per GPU profile; profiles are interleaved so clock drift hits all equally.

  PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 -u expamples_prokop/bench_xc_ab.py --mol PTCDA --basis 6-31g
Run alone: any other GPU/CPU load distorts it.
"""
import argparse
import time
import numpy as np
from pyscf import dft, gto, lib
from pyscf.OpenCL import xc_grid
from pyscf.OpenCL.gpu_profiles import get_profile
from bench_md_scf_cycle import read_xyz


def make_plan(profile, mol, grids, **kw_extra):
    kw = {**get_profile(profile)['setup_kw'], **kw_extra}
    kw.pop('splitk_wgs', None)
    return xc_grid.setup_xc_grid_gpu(mol, grids, 'PBE', **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mol', default='benzene')
    ap.add_argument('--basis', default='6-31g')
    ap.add_argument('--grid-level', type=int, default=2)
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--calls', type=int, default=8)
    ap.add_argument('--profiles', nargs='+', default=['production_box_gemm', 'production_box_gemm_gto'])
    ap.add_argument('--phi-cache-mb', type=int, default=512, help='box_gemm* only; 0 = evaluate AOs on the fly')
    args = ap.parse_args()
    lib.num_threads(4)
    mol = gto.M(atom=read_xyz(args.mol), basis=args.basis, verbose=0)
    grids = dft.gen_grid.Grids(mol)
    grids.level = args.grid_level
    grids.build(with_non0tab=True)
    dm = np.asarray(dft.RKS(mol).get_init_guess(key='minao'))
    ref = dft.numint.NumInt().nr_rks(mol, grids, 'pbe', dm)
    wall = {p: [] for p in args.profiles}
    cl = {p: [] for p in args.profiles}
    err = {}
    for _ in range(args.rounds):
        for p in args.profiles:
            xc_grid.clear_xc_plan_cache()  # profiles share the (mol, grids) cache key
            plan = make_plan(p, mol, grids, phi_cache_mb=args.phi_cache_mb)
            for _ in range(4):
                plan.nr_rks_hermite_onthefly(dm)
            for _ in range(args.calls):
                t0 = time.perf_counter()
                n, e, v = plan.nr_rks_hermite_onthefly(dm)
                wall[p].append((time.perf_counter() - t0) * 1e3)
            for _ in range(3):
                plan.nr_rks_hermite_onthefly(dm, profile=True)
                cl[p].append((plan.last_timing['gpu_rho_cl'] * 1e3, plan.last_timing['gpu_vmat_cl'] * 1e3))
            err[p] = e - ref[1], abs(v - ref[2]).max()
    print(f'{args.mol} {args.basis} nao={mol.nao_nr()} ngrids={grids.coords.shape[0]}')
    for p in args.profiles:
        rho, vmat = np.min(cl[p], axis=0)
        print(f'{p:36s} wall min={min(wall[p]):7.2f} med={np.median(wall[p]):7.2f} ms | CL rho={rho:6.2f} vmat={vmat:6.2f} | dExc={err[p][0]:+.1e} max|dV|={err[p][1]:.1e}', flush=True)


if __name__ == '__main__':
    main()
