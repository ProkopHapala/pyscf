#!/usr/bin/env python3
'''SCF convergence curves: CPU vs GPU XC/DF paths (pentacene).

Plots E_tot(cycle) and |grad|(cycle) for the four-way isolation:
  A CPU-XC + CPU-DF
  B GPU-XC + CPU-DF
  C GPU-XC + GPU-DF full (f32)
  D GPU-XC + GPU-DF compact (f32)

Usage:
  PYTHONPATH=/home/prokop/git/pyscf OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \\
    python3 -u expamples_prokop/plot_gpu_df_scf_convergence.py

Output:
  doc/reports/figures/2026-07-gpu-df-scf-convergence.png
  doc/reports/figures/2026-07-gpu-df-scf-convergence.csv
'''
from __future__ import annotations

import csv
import os
import re
import time

import matplotlib.pyplot as plt
import numpy as np

from pyscf import dft, gto, lib
from pyscf.OpenCL import init_device
from pyscf.OpenCL.df_jk import clear_df_jk_plan_cache, GPU_DF_SCF_CONV_TOL_GRAD
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, prepare_df_for_scf

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_XYZ = os.path.join(_REPO, 'data', 'xyz', 'pentacene.xyz')
FIG_DIR = os.path.join(_REPO, 'doc', 'reports', 'figures')
MEM = 12000
TOL, GTOL, MAXC = 1e-8, 1e-5, 40
XC_PROFILE = 'production_otf_radial_vmat_splitk'

CASES = [
    ('A CPU-XC + CPU-DF', dict(cpu_xc=True, df_backend=1, build_mode='full', color='#444444', ls='-')),
    ('B GPU-XC + CPU-DF', dict(cpu_xc=False, df_backend=1, build_mode='full', color='#2f5597', ls='-')),
    ('C GPU-XC + GPU-DF full', dict(cpu_xc=False, df_backend=2, build_mode='full', color='#c00000', ls='--')),
    ('D GPU-XC + GPU-DF compact', dict(cpu_xc=False, df_backend=2, build_mode='compact_gpu', color='#ed7d31', ls='-.')),
]


def read_xyz():
    lines = open(_XYZ).readlines()
    n = int(lines[0])
    return '; '.join(' '.join(x.split()[:4]) for x in lines[2:2 + n] if re.match(r'^[A-Z][a-z]?\s', x))


def make_mf():
    mol = gto.M(atom=read_xyz(), basis='def2-svp', verbose=0, max_memory=MEM)
    mf = dft.RKS(mol, xc='PBE').density_fit(auxbasis='def2-universal-jfit')
    mf.grids.level = 3
    mf.max_memory = MEM
    mf.with_df.max_memory = MEM
    mf.with_df.storage = 'incore'
    mf.conv_tol = TOL
    mf.conv_tol_grad = GTOL
    mf.max_cycle = MAXC
    return mf


def attach_history(mf):
    hist = []

    def cb(envs):
        hist.append(dict(
            cycle=int(envs.get('cycle', -1)),
            e=float(envs['e_tot']),
            g=float(envs.get('norm_gorb', np.nan)),
        ))
    mf.callback = cb
    return hist


def run_case(label, *, cpu_xc, df_backend, build_mode):
    clear_df_jk_plan_cache()
    mf = make_mf()
    hist = attach_history(mf)
    t0 = time.perf_counter()
    if cpu_xc:
        mf.backend = 1
        mf.with_df.backend = df_backend
        prepare_df_for_scf(mf, storage='incore', require_incore=True, build_mode='full')
    else:
        apply_gpu_profile(mf, XC_PROFILE, setup=True, df_storage='incore',
                          require_df_incore=True, df_build_mode=build_mode)
        mf.with_df.backend = df_backend
        mf.overlap_j_xc = False
        if build_mode == 'compact_gpu':
            from pyscf.OpenCL.df_jk import prepare_df_jk_plan
            mf.with_df._cderi = None
            mf.with_df._df_build_mode = 'compact_gpu'
            mf.with_df.backend = 2
            mf._gpu_df_jk_plan = prepare_df_jk_plan(mf.with_df, mf.mol.nao_nr(), build_mode='compact_gpu')
        elif df_backend == 2:
            prepare_df_for_scf(mf, storage='incore', require_incore=True, build_mode='full')
        else:
            if mf.with_df._cderi is None:
                prepare_df_for_scf(mf, storage='incore', require_incore=True, build_mode='full')
            mf.with_df.backend = 1
    # C/D: keep tight tol for isolation plot (prepare_df auto-raises for production)
    if df_backend == 2:
        mf.conv_tol, mf.conv_tol_grad = TOL, GTOL
    setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    e = mf.kernel()
    scf = time.perf_counter() - t0
    print(f'{label}: setup={setup:.2f}s scf={scf:.2f}s cycles={mf.cycles} conv={mf.cycles and mf.converged} '
          f'E={e:.10f} conv_tol={mf.conv_tol:.0e} grad_tol={mf.conv_tol_grad:.0e}')
    return dict(label=label, hist=hist, converged=bool(mf.converged), cycles=mf.cycles,
                e=float(e), setup=setup, scf=scf)


def plot_results(rows, png_path):
    e_ref = rows[0]['hist'][-1]['e'] if rows[0]['hist'] else 0.0
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    ax = axes[0]
    for (label, style), row in zip(CASES, rows):
        h = row['hist']
        if not h:
            continue
        cyc = [x['cycle'] for x in h]
        de = [(x['e'] - e_ref) * 1e3 for x in h]  # mHa vs A
        ax.plot(cyc, de, color=style['color'], ls=style['ls'], lw=2,
                label=f"{label.split(' ', 1)[0]} {row['cycles']}cyc conv={row['converged']}")
    ax.axhline(0, color='k', lw=.6, alpha=.4)
    ax.axhline(8, color='#c00000', lw=.8, ls=':', alpha=.7, label='~8 mHa GPU-DF offset')
    ax.axhline(-8, color='#c00000', lw=.8, ls=':', alpha=.7)
    ax.set_xlabel('SCF cycle')
    ax.set_ylabel('ΔE vs CPU-XC+CPU-DF final (mHa)')
    ax.set_title('Total energy drift (tight conv_tol=1e-8)')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, frameon=False, loc='best')

    ax = axes[1]
    for (label, style), row in zip(CASES, rows):
        h = row['hist']
        if not h:
            continue
        cyc = [x['cycle'] for x in h]
        gs = [x['g'] for x in h]
        ax.semilogy(cyc, gs, color=style['color'], ls=style['ls'], lw=2,
                    label=label.split(' ', 1)[0])
    ax.axhline(1e-5, color='k', lw=.8, ls='--', alpha=.6, label='conv_tol_grad=1e-5 (A/B target)')
    ax.axhline(GPU_DF_SCF_CONV_TOL_GRAD, color='#c00000', lw=.8, ls=':', alpha=.7,
               label=f'GPU-DF floor {GPU_DF_SCF_CONV_TOL_GRAD:.0e} (auto-raised)')
    ax.set_xlabel('SCF cycle')
    ax.set_ylabel('‖grad‖')
    ax.set_title('Gradient norm (log)')
    ax.grid(alpha=.25, which='both')
    ax.legend(fontsize=8, frameon=False, loc='best')

    fig.suptitle('Pentacene PBE/def2-SVP — SCF convergence by XC/DF path', fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(png_path, dpi=170, bbox_inches='tight')
    print('wrote', png_path)


def load_rows_from_csv(csv_path):
    '''Rebuild rows list from a prior run (for annotation-only refresh).'''
    by_case = {}
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            case = row['case']
            by_case.setdefault(case, dict(label=case, hist=[], converged=row['converged'] == 'True',
                                          cycles=int(row['cycles_total'])))
            by_case[case]['hist'].append(dict(
                cycle=int(row['cycle']), e=float(row['e_tot']), g=float(row['norm_gorb'])))
    order = [c[0] for c in CASES]
    return [by_case[k] for k in order if k in by_case]


def main():
    import sys
    os.makedirs(FIG_DIR, exist_ok=True)
    png_path = os.path.join(FIG_DIR, '2026-07-gpu-df-scf-convergence.png')
    csv_path = os.path.join(FIG_DIR, '2026-07-gpu-df-scf-convergence.csv')
    if '--plot-only' in sys.argv and os.path.isfile(csv_path):
        plot_results(load_rows_from_csv(csv_path), png_path)
        print('replotted from', csv_path)
        return
    lib.num_threads(8)
    init_device(quiet=True)
    rows = []
    for label, kw in CASES:
        print('running', label, '...')
        rows.append(run_case(label, **{k: kw[k] for k in ('cpu_xc', 'df_backend', 'build_mode')}))
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'cycle', 'e_tot', 'norm_gorb', 'converged', 'cycles_total'])
        for row in rows:
            for h in row['hist']:
                w.writerow([row['label'], h['cycle'], h['e'], h['g'], row['converged'], row['cycles']])
    plot_results(rows, png_path)
    print('wrote', csv_path)


if __name__ == '__main__':
    main()
