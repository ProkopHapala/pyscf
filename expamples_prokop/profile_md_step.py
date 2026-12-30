#!/usr/bin/env python3
"""Where the time of one MD step (new geometry, SCF, forces) goes: wall time, GPU kernels, copies and host work of every stage.

  PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 expamples_prokop/profile_md_step.py benzene|PTCDA|file.xyz [--xc PBE] [--basis def2-svp] [--k 2|3] [--coarse 0] [--py]

wall: exclusive time of the stage, queue.finish() at its borders; GPU, copy: event times of the device; host = wall - GPU - copy = Python, NumPy, C libraries, starting and waiting.
Coulomb runs beside XC normally, but one after the other in the profiled steps. The normal step time is printed too. --py: Python functions with the largest own time.
Method as in ~/git/gpaw/prokop_tests/profile_shadow_md.py. Results: doc/reports/2026-12-24-MD-step-budget.md
"""
import argparse
import cProfile
import os
import pstats
import sys
import time
from collections import defaultdict

import numpy as np
import pyopencl as cl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_md_scf_cycle import read_xyz

import pyscf.df.grad.rhf as dfg
import pyscf.grad.rhf as grhf
import pyscf.OpenCL.box_gemm as box
import pyscf.OpenCL.cosx as cosx
import pyscf.OpenCL.df_k as df_k
import pyscf.OpenCL.gpu_profiles as gp
import pyscf.OpenCL.gpw as gpw_mod
import pyscf.OpenCL.gpw_grid as gpw_grid
import pyscf.OpenCL.gpw_proj as gpw_proj
import pyscf.OpenCL.j_engine as je
from pyscf.gto import pp_int
import pyscf.OpenCL.two_grid as two_grid
import pyscf.OpenCL.vv10 as vv10
import pyscf.OpenCL.xc_grid as xg
from pyscf import dft, gto
from pyscf.OpenCL import get_queue
from pyscf.scf import dm_extrapolate, hf, orbital_update, shadow
from pyscf.OpenCL.wb97 import func_id

ap = argparse.ArgumentParser()
ap.add_argument('mol'); ap.add_argument('--xc', default='PBE'); ap.add_argument('--basis', default='def2-svp'); ap.add_argument('--grid', type=int, default=2); ap.add_argument('--k', type=int, default=3, help='exchange: 2 density fitting, 3 COSX')
ap.add_argument('--coarse', type=int); ap.add_argument('--steps', type=int, default=3); ap.add_argument('--warm', type=int, default=4); ap.add_argument('--dt', type=float, default=.5); ap.add_argument('--py', action='store_true'); ap.add_argument('--shadow', action='store_true', help='one SCF cycle per geometry, scf/shadow.py'); ap.add_argument('--carry', type=float, default=0, help='with_df.cosx_carry'); ap.add_argument('--scale', type=float, default=1, help='factor of the displacements')
ap.add_argument('--gpw', action='store_true', help='2-level uniform-grid GPW with GTH pseudopotential'); ap.add_argument('--pseudo', default='gth-pbe'); ap.add_argument('--h', type=float, default=0.18, help='GPW coarse grid spacing [Ang]'); ap.add_argument('--vac', type=float, default=3.5, help='GPW vacuum [Ang]')
a = ap.parse_args()
wall, ncalls, events, stack, on = defaultdict(float), defaultdict(int), [], [], [False]


def wrap(owner, name, label):
    f = getattr(owner, name)

    def g(*args, **kw):
        if not on[0]:
            return f(*args, **kw)
        get_queue().finish()
        t = time.perf_counter()
        if stack:
            wall[stack[-1][0]] += t - stack[-1][1]
        stack.append([label, t])
        ncalls[label] += 1
        try:
            return f(*args, **kw)
        finally:
            get_queue().finish()
            t = time.perf_counter()
            wall[label] += t - stack.pop()[1]
            if stack:
                stack[-1][1] = t
    setattr(owner, name, g)


def record(owner, name, kind):
    f = getattr(owner, name)

    def g(*args, **kw):
        ev = f(*args, **kw)
        if on[0] and stack:
            what = {'nd': lambda: args[1].function_name, 'call': lambda: args[0].function_name}.get(kind, lambda: kind)()
            events.append((stack[-1][0], what, ev))
        return ev
    setattr(owner, name, g)


record(cl, 'enqueue_nd_range_kernel', 'nd')
record(cl.Kernel, '__call__', 'call')
record(cl, 'enqueue_copy', '(copy)')
record(cl, 'enqueue_fill_buffer', '(fill)')
P = xg.XCGridPlan
for owner, name, label in [
        (gp, 'apply_gpu_profile', 'setup: other'), (box, 'build_grids_gpu', 'setup: grids'), (box, 'group_sort', 'setup: grid sort'), (P, 'setup_onthefly', 'setup: XC plan, buffers'), (P, 'setup_nlc', 'setup: XC plan, buffers'),
        (box, 'build_species_gto', 'setup: AO tables'), (box, 'build_box_ao_mask_64', 'setup: active AOs of the boxes'), (box, 'build_vmat_superbox_plan', 'setup: potential matrix tasks'),
        (gp, 'prepare_df_for_scf', 'setup: J (DF) other'), (je.DirectJ, '__init__', 'setup: J pair maps'), (df_k.DFKPlan, '__init__', 'setup: DF-K upload'),
        (cosx.CosxPlan, '__init__', 'setup: COSX pairs'), (cosx._Grid, '__init__', 'setup: COSX boxes, chunks'), (cosx.CosxPlan, 'grid', 'setup: COSX overlap fit'),
        (hf.RHF, 'get_hcore', 'SCF: one-electron integrals'), (hf.SCF, 'get_ovlp', 'SCF: one-electron integrals'), (dm_extrapolate.DMExtrapolator, 'guess', 'SCF: density extrapolation'), (dm_extrapolate.DMExtrapolator, 'push', 'SCF: density extrapolation'),
        (hf, 'kernel', 'SCF: loop, energy, gradient'), (hf.SCF, 'eig', 'SCF: diagonalization'), (orbital_update.OrbitalUpdate, 'eig', 'SCF: orbital update'), (orbital_update.OrbitalUpdate, 'start', 'SCF: orbital update'), (orbital_update.OrbitalUpdate, 'canonicalize', 'SCF: canonical orbitals'), (hf.SCF, 'get_fock', 'SCF: Fock, DIIS'), (hf.SCF, 'dump_chk', 'SCF: checkpoint file'),
        (dft.rks.RKS, 'get_veff', 'SCF: veff other'), (dft.rks.RKS, 'get_j', 'SCF: J'), (cosx.CosxPlan, 'get_k', 'SCF: K'), (df_k, 'get_k_rsh', 'SCF: K'), (P, 'nr_rks_hermite_onthefly', 'SCF: XC density, matrix'), (two_grid.TwoGridXC, '_get', 'SCF: two-grid XC other'),
        (P, '_xc_after_rho', 'XC functional'), (vv10, 'exc_vxc', 'VV10'),
        (shadow.ShadowScanner, 'energy', 'SCF: loop, energy, gradient'), (shadow.ShadowScanner, 'improved', 'SCF: next density'), (shadow.ShadowScanner, 'project', 'SCF: density to orbitals'),
        (cosx.CosxPlan, 'force', 'force: K'), (grhf, 'grad_elec', 'force: other'), (dfg, 'get_j_force', 'force: J + nuclei'), (je, 'ao_pair_dists', 'force: J pair densities'), (je, 'aux_dists', 'force: J pair densities'), (P, 'nr_rks_xc_force', 'force: XC'), (dfg, 'get_k_force', 'force: K'), (hf.SCF, 'reset', 'other'),
        (gpw_mod.GPWPlan, 'set_geometry', 'setup: GPW geometry'), (gpw_proj.GPWProjectorGPU, 'set_positions', 'setup: GPW skin/tasks'), (pp_int, 'get_hcore_short', 'setup: GTH hcore_short'), (pp_int, 'get_hcore_vnl', 'setup: GTH T+V_nl'),
        (gpw_proj.GPWProjectorGPU, 'project_density', 'SCF: GPW density'), (gpw_grid.GPWGridChainGPU, 'solve_from_rho_f', 'SCF: GPW grid chain (Poisson+XC)'), (gpw_proj.GPWProjectorGPU, 'assemble_vmat', 'SCF: GPW Vmat'),
        (gpw_proj.GPWProjectorGPU, 'compute_pot_force', 'force: GPW grid pot'), (gpw_grid.GPWGridChainGPU, 'force_rho_ion', 'force: GPW rho_ion+vbar'), (pp_int, 'hcore_short_grad', 'force: GTH hcore_short'), (pp_int, 'hcore_vnl_grad', 'force: GTH T+V_nl')]:
    wrap(owner, name, label)
for f in ('build_species_gto', 'build_box_ao_mask_64', 'build_grids_gpu'):  # names imported by value
    setattr(cosx, f, getattr(box, f))

if a.gpw:
    basis = 'gth-dzvp-molopt-sr' if a.basis == 'def2-svp' else a.basis
    mol = gto.M(atom=a.mol if os.path.isfile(a.mol) else read_xyz(a.mol), basis=basis, pseudo=a.pseudo, verbose=0)
    mf = dft.RKS(mol, xc=a.xc)
    gp.apply_gpu_profile(mf, 'gpw', h=a.h, vacuum=a.vac, k_backend=a.k, cosx_carry=a.carry)
    mf.conv_tol_grad = 1e-5
else:
    mol = gto.M(atom=a.mol if os.path.isfile(a.mol) else read_xyz(a.mol), basis=a.basis, verbose=0)
    mf = dft.RKS(mol, xc=a.xc).density_fit()
    mf.grids.level, mf.nlcgrids.level, mf.with_df.cosx_carry = a.grid, 1, a.carry
    gp.apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval=None if a.xc in ('PBE', 'PBE0') or func_id(a.xc) else 'cpu', k_backend=a.k, xc_coarse_level=a.coarse)
    mf.conv_tol_grad = 1e-5
g = shadow.ShadowScanner(mf) if a.shadow else mf.nuc_grad_method().as_scanner()
base = mf if a.shadow else g.base


class Top:
    @staticmethod
    def step(m):
        return g(m)


wrap(Top, 'step', 'other')
x, m = mol.atom_coords(), mol.atom_mass_list(isotope_avg=True)[:, None] * 1822.888
v, dt, F = np.random.default_rng(1).normal(size=x.shape) * np.sqrt(300 * 3.1668e-6 / m), a.dt * 41.341, None
T, cyc, prof = [[], []], [], cProfile.Profile()
n = a.warm, a.warm + a.steps, a.warm + 2 * a.steps, a.warm + (3 if a.py else 2) * a.steps
for i in range(n[3]):
    on[0] = n[1] <= i < n[2]
    base.overlap_j_xc = not on[0]
    if i == n[2]:
        prof.enable()
    t = time.perf_counter()
    F = Top.step(mol.set_geom_(x, unit='Bohr', inplace=False))[1]
    if n[0] <= i < n[2]:
        T[on[0]].append(1e3 * (time.perf_counter() - t))
        cyc.append(base.cycles)
    v = v - (.5 if i == 0 else 1.) * dt * F / m
    x = x + a.scale * dt * v
prof.disable()
gpu, cop, ker, nk = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(int)
for label, what, ev in events:
    d = 1e-6 * (ev.profile.end - ev.profile.start)
    (cop if what == '(copy)' else gpu)[label] += d
    ker[what] += d
    nk[what] += 1
N = a.steps
W, G, C = 1e3 * sum(wall.values()) / N, sum(gpu.values()) / N, sum(cop.values()) / N
npts = int(np.prod(base._gpw_plan.grid.Nf)) if a.gpw else base.grids.weights.size
mode_tag = f'GPW h={a.h} vac={a.vac}' if a.gpw else f'grid {a.grid} coarse {a.coarse}'
print(f'== {a.mol} {a.xc}/{mol.basis} {mode_tag} K {a.k}: {mol.nao} AOs, {npts} points, {np.mean(cyc):.1f} cycles | normal {np.median(T[0]):.0f} ms per MD step, profiled {np.median(T[1]):.0f} ms = GPU {G:.0f} + copies {C:.0f} + host {W-G-C:.0f} | load {os.getloadavg()[0]:.1f}')
print(f'{"stage":36s}{"calls":>6s}{"wall":>8s}{"GPU":>8s}{"copy":>7s}{"host":>8s}  [ms per MD step]')
rows = [(k, ncalls[k] / N, 1e3 * t / N, gpu[k] / N, cop[k] / N) for k, t in wall.items()]
for k, c, t, u, p in sorted(rows, key=lambda r: -r[2]):
    if t > .3:
        print(f'{k:36s}{c:6.1f}{t:8.1f}{u:8.1f}{p:7.1f}{t-u-p:8.1f}')
for grp in ('setup', 'SCF', 'force'):
    r = [x for x in rows if x[0].startswith(grp)]
    print(f'   sum {grp}: wall {sum(x[2] for x in r):.0f}, host {sum(x[2]-x[3]-x[4] for x in r):.0f}')
print('kernels: ' + ', '.join(f'{k} {t/N:.1f} ({nk[k]/N:.0f}x)' for k, t in sorted(ker.items(), key=lambda x: -x[1])[:14]))
if a.py:
    st = pstats.Stats(prof).stats
    print('largest own times (cProfile, ms per step; includes waiting for the GPU):')
    for (fn, ln, name), s in sorted(st.items(), key=lambda x: -x[1][2])[:28]:
        print(f'  {1e3*s[2]/N:7.1f}  {s[1]/N:7.0f}x  {os.path.basename(fn)}:{ln} {name[:90]}')
