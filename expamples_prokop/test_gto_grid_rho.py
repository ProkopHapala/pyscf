#!/usr/bin/env python3
'''Compare multi-ζ vs split-ζ GTO density projection vs numint reference.

Report: doc/reports/GTO_FDBM_grid_projection.md
Plots: debug/gto_grid_rho/

Usage:
  PYTHONPATH=/home/prokop/git/pyscf python3 expamples_prokop/test_gto_grid_rho.py
  PYTHONPATH=/home/prokop/git/pyscf python3 expamples_prokop/test_gto_grid_rho.py --mol pentacene
  PYTHONPATH=/home/prokop/git/pyscf python3 expamples_prokop/test_gto_grid_rho.py --mol pentacene --step-A 0.1 --margin-A 5 --z-extra-A 6
'''
from __future__ import annotations

import argparse
import os
import re
import time
import numpy as np
from pyscf import gto, dft
from pyscf.data import nist
from pyscf.OpenCL.grid_gto import (
    GTOGridProjector, make_grid_spec, grid_coords, rho_numint_ref, shell_zeta_ranks,
)

ANG = nist.BOHR
OUT = os.path.join(os.path.dirname(__file__), '..', 'debug', 'gto_grid_rho')
XYZ_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz')


def read_xyz(path):
    with open(path) as f:
        lines = f.readlines()
    natom = int(lines[0].strip())
    atoms = []
    for line in lines[2:2 + natom]:
        parts = line.split()
        if not re.match(r'^[A-Z][a-z]?$', parts[0]):
            continue
        atoms.append(f'{parts[0]} {float(parts[1]):.6f} {float(parts[2]):.6f} {float(parts[3]):.6f}')
    return '\n'.join(atoms)


def make_mol(name, basis):
    if name == 'H2O':
        atom = '''
        O  0.000000  0.000000  0.117300
        H  0.000000  0.757200 -0.469200
        H  0.000000 -0.757200 -0.469200
        '''
    else:
        path = os.path.join(XYZ_DIR, f'{name}.xyz')
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        atom = read_xyz(path)
    return gto.M(atom=atom, basis=basis, unit='Angstrom', verbose=0)


def build_fdbm_grid(mol, step_A, margin_A, z_extra_A):
    '''Uniform Cartesian grid in Bohr; ngrid padded to multiple of 8.'''
    coords_A = mol.atom_coords() * ANG
    lo = coords_A.min(axis=0) - margin_A
    hi = coords_A.max(axis=0) + margin_A
    hi[2] += z_extra_A
    step_B = step_A / ANG
    origin_B = lo / ANG
    span_B = (hi - lo) / ANG
    ngrid = np.ceil(span_B / step_B).astype(np.int32)
    ngrid = ((ngrid + 7) // 8) * 8
    return make_grid_spec(origin_B, step_B, ngrid), step_B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mol', default='H2O', choices=['H2O', 'pentacene', 'PTCDA', 'benzene'])
    ap.add_argument('--basis', default='def2-SVP')
    ap.add_argument('--step-A', type=float, default=None, help='grid step in Å (default: 0.4 Bohr≈0.21Å for H2O; 0.1Å for large)')
    ap.add_argument('--margin-A', type=float, default=None)
    ap.add_argument('--z-extra-A', type=float, default=None)
    ap.add_argument('--scf', action='store_true', help='converge RKS (else minao DM)')
    ap.add_argument('--skip-ref', action='store_true', help='skip full-grid numint (sample parity only)')
    ap.add_argument('--parity-npts', type=int, default=2000, help='random points for fast parity if --skip-ref')
    args = ap.parse_args()

    large = args.mol != 'H2O'
    step_A = args.step_A if args.step_A is not None else (0.1 if large else 0.4 * ANG)
    margin_A = args.margin_A if args.margin_A is not None else (5.0 if large else 1.5)
    z_extra_A = args.z_extra_A if args.z_extra_A is not None else (6.0 if large else 0.0)

    os.makedirs(OUT, exist_ok=True)
    mol = make_mol(args.mol, args.basis)
    mf = dft.RKS(mol)
    mf.xc = 'PBE'
    if args.scf:
        print('SCF …')
        t0 = time.perf_counter()
        mf.kernel()
        dm = mf.make_rdm1()
        print(f'SCF done in {time.perf_counter()-t0:.2f}s')
    else:
        dm = mf.get_init_guess(mol, 'minao')
        print('DM: minao init guess (use --scf for converged)')

    ranks = shell_zeta_ranks(mol)
    print(f'mol={args.mol} basis={args.basis} nao={mol.nao} nbas={mol.nbas} natm={mol.natm}')
    print(f'zeta rank counts: { {int(r): int(np.sum(ranks==r)) for r in sorted(set(ranks))} }')

    grid_spec, step_B = build_fdbm_grid(mol, step_A, margin_A, z_extra_A)
    ngrid = grid_spec['ngrid']
    npts = int(np.prod(ngrid))
    print(f'grid n={tuple(int(x) for x in ngrid)} step={step_A:.3f} Å ({step_B:.4f} Bohr) '
          f'margin={margin_A} z_extra={z_extra_A}  npts={npts}')

    coords = grid_coords(grid_spec)
    vol = step_B ** 3

    if args.skip_ref:
        rng = np.random.default_rng(0)
        idx = rng.choice(npts, size=min(args.parity_npts, npts), replace=False)
        t0 = time.perf_counter()
        rho_ref_s = rho_numint_ref(mol, dm, coords[idx])
        t_ref = time.perf_counter() - t0
        print(f'ref numint sample {len(idx)} pts: {t_ref*1e3:.1f} ms')
        rho_ref = None
    else:
        print('ref numint full grid …')
        t0 = time.perf_counter()
        rho_ref = rho_numint_ref(mol, dm, coords).reshape(ngrid)
        t_ref = time.perf_counter() - t0
        print(f'ref numint: {t_ref:.3f} s  ∫ρ≈{rho_ref.sum()*vol:.4f}  Ne={mol.nelectron}')

    print('compile / upload Hermite …')
    proj = GTOGridProjector(mol, verbosity=0)
    # warmup
    proj.project_multizeta(dm, grid_spec)

    print('multizeta …')
    t0 = time.perf_counter()
    rho_mz, info_mz = proj.project_multizeta(dm, grid_spec)
    t_mz = time.perf_counter() - t0

    print('split_zeta …')
    t0 = time.perf_counter()
    rho_sz, info_sz = proj.project_split_zeta(dm, grid_spec)
    t_sz = time.perf_counter() - t0

    def report(name, rho, info, wall):
        integ = float(rho.sum()) * vol
        msg = (f'{name}: wall={wall:.3f}s  tasks={info.get("tasks_s",0)*1e3:.1f}ms  '
               f'h2d={info.get("h2d_s",0)*1e3:.1f}ms  ker={info.get("kernel_s", info.get("time_s",0))*1e3:.1f}ms  '
               f'∫ρ={integ:.4f}')
        if rho_ref is not None:
            err = rho.astype(np.float64) - rho_ref
            mae = float(np.mean(np.abs(err)))
            mx = float(np.max(np.abs(err)))
            rel = mx / (float(np.max(np.abs(rho_ref))) + 1e-30)
            msg += f'  MAE={mae:.3e}  max|Δ|={mx:.3e}  rel={rel:.3e}'
            if not args.skip_ref:
                msg += f'  vs_ref×={t_ref/max(wall,1e-9):.1f}'
        print(msg)
        return err if rho_ref is not None else None

    err_mz = report('multizeta', rho_mz, info_mz, t_mz)
    err_sz = report('split_zeta', rho_sz, info_sz, t_sz)
    if not args.skip_ref:
        print(f'numint ref wall={t_ref:.3f}s')
    d_modes = rho_mz.astype(np.float64) - rho_sz.astype(np.float64)
    print(f'multizeta vs split: max|Δ|={np.max(np.abs(d_modes)):.3e}  MAE={np.mean(np.abs(d_modes)):.3e}')
    print(f'split passes ({len(info_sz.get("passes", []))}):')
    for p in info_sz.get('passes', []):
        print(f'  {p}')

    if args.skip_ref:
        # sample parity
        rho_mz_s = rho_mz.ravel()[idx]
        rho_sz_s = rho_sz.ravel()[idx]
        print(f'sample parity vs numint: multi max|Δ|={np.max(np.abs(rho_mz_s-rho_ref_s)):.3e}  '
              f'split max|Δ|={np.max(np.abs(rho_sz_s-rho_ref_s)):.3e}')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        iz = int(ngrid[2] // 2) if large else int(ngrid[1] // 2)
        if large:
            # xy slice at mid z (molecule in xy plane)
            sl = np.s_[:, :, iz]
            ylab = 'y'
        else:
            sl = np.s_[:, ngrid[1] // 2, :]
            ylab = 'z'
        fig, axs = plt.subplots(2, 3, figsize=(11, 6))
        ref_show = rho_ref[sl] if rho_ref is not None else rho_mz[sl]
        panels = [
            (axs[0, 0], ref_show, 'numint ref' if rho_ref is not None else 'multizeta (no ref)'),
            (axs[0, 1], rho_mz[sl], 'multizeta'),
            (axs[0, 2], rho_sz[sl], 'split_zeta'),
            (axs[1, 0], (err_mz[sl] if err_mz is not None else d_modes[sl]), 'multizeta − ref' if err_mz is not None else 'multi−split'),
            (axs[1, 1], (err_sz[sl] if err_sz is not None else np.zeros_like(rho_mz[sl])), 'split − ref'),
            (axs[1, 2], d_modes[sl], 'multi − split'),
        ]
        for ax, data, title in panels:
            im = ax.imshow(np.asarray(data, dtype=float).T, origin='lower', aspect='equal')
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f'{args.mol} {args.basis} ρ  step={step_A} Å  npts={npts}')
        fig.tight_layout()
        path = os.path.join(OUT, f'{args.mol}_rho_compare.png')
        fig.savefig(path, dpi=120)
        print(f'wrote {path}')
    except Exception as e:
        print(f'plot skipped: {e}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
