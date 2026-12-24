---
type: Task
title: Shadow dynamics (one SCF step per geometry)
description: Carry the density as a dynamical variable and use the energy and forces of a shadow functional instead of a converged SCF; inventory of DFTB+, rust_dftb and GPAW, expected gain, plan
tags: [MD, relaxation, SCF, XL-BOMD, shadow, forces]
timestamp: 2026-12-24
---

# Shadow dynamics: one SCF step per geometry

Status: **idea and inventory; nothing implemented in PySCF.**

## Idea

The density P is not converged at each geometry. It follows the ground state by its own time-reversible, weakly damped equation (extended Lagrangian, XL-BOMD; Niklasson et al., J. Chem. Phys. 130, 214109 (2009)):

    P(t+dt) = 2 P(t) - P(t-dt) + kappa K (D_out - P) + alpha sum_k c_k P(t - k dt),   kappa = 1.82, alpha = 0.018, c = (-6, 14, -8, -3, 4, -1)

D_out comes from one diagonalization of F[P]; K is a scalar (0.3-0.6 worked) or an approximate inverse Jacobian. Energy and forces must be those of the **shadow functional**

    E = E[P] + tr F[P] (D_out - P)          (Harris-Foulkes form)

Ordinary forces at an unconverged density make the total energy drift.

## Inventory

| code | what exists | result |
|---|---|---|
| DFTB+ (Fortran) | `~/git/dftbplus/src/dftbp/md/{xlbomd,extlagrangian}.F90` | upstream XL-BOMD of the charges for MD, force correction included (`addForceDcXlbomd`) |
| rust_dftb | `qmqm/xl_charges.rs`, `gpu_shadow*.cl`, `methods/sparse/shadow_solid.rs`; report `~/git/dftbplus/doc/prokop/reports/2026-12-23_shadow_md_carried_orbitals_gpu.md` | MD step with one diagonalization 2.2-5.4x faster than warm SCC, with carried orbitals 17-28x (batches, GTX 1650); 750 fs stable, drift 1.0 meV/atom/ps |
| GPAW LCAO | `~/git/gpaw/prokop_tests/shadow_md.py`; task `~/git/gpaw/doc_prokop/Task_lcao_gpu_next_steps.md`, step 4 | CPU prototype, **no speedup yet**: carrying S^1/2 D S^1/2 follows the converged MD of H2O to 0.04 meV over 9 fs. Needs 2 SCF steps per MD step, so at most 1.5-2x |
| PySCF (here) | `pyscf/scf/dm_extrapolate.py`: density extrapolated from 6 geometries, then a normal SCF | 3.6-4.5 cycles per MD step; not a shadow method |

The gains above are for **MD**. For relaxation nothing was measured; the GPAW task expects it to help "only partly": optimizer steps are neither small nor uniform in time.

Lessons to reuse:
- Failures show up after 100-1500 steps. Watch the residual D_out - P, not only the energy.
- A plain "one mixing step, then ordinary forces" ("bold") drifts by +24 to +54 meV/atom/ps: not usable for MD.
- A scalar K becomes unstable when the density response is large (849 Si atoms); then K must approximate the inverse Jacobian.
- A gap and integer occupations are needed.

## Expected gain in PySCF

DFTB gains so much because almost its whole step is SCF. Here setup and forces are done once per geometry in any case. Benzene/def2-SVP, grid 2, 300 K, 0.5 fs, `conv_tol_grad=1e-5`, 4 threads (`expamples_prokop/bench_md_split.py`), ms:

| | step | cycles | setup + 1st cycle | further cycle | after SCF (forces) | bound, 1 Fock build | bound, 2 builds |
|---|---|---|---|---|---|---|---|
| PBE | 140 | 4.5 | 59 | 9 | 47 | 1.31x | 1.21x |
| PBE0, COSX | 268 | 3.8 | 141 | 15 | 83 | 1.19x | 1.12x |
| wB97M-V, COSX | 725 | 3.8 | 306 | 79 | 186 | 1.47x | 1.27x |
| wB97M-V, COSX, coarse XC | 517 | 3.6 | 273 | 20 | 187 | 1.13x | 1.08x |

Larger systems, **estimated** from earlier timings, not measured: PTCDA PBE/6-31G (~1.4 s per step, 5.4 cycles of ~60 ms) 1.2x; 7-ring anion PBE0 (setup 0.4 s, cycle 1.2 s, force 3.6 s, assuming 5 cycles) 1.5-1.9x.

So it pays for **MD of large hybrids**, not for small molecules. A second benefit, independent of speed: no energy drift from incomplete convergence. The method can never reduce setup and forces, which are the larger part for small molecules.

## Forces

With P = S^1/2 D S^1/2 (Loewdin) held fixed and D_in = S^-1/2 P S^-1/2:
- J, K and XC terms: ordinary force with D_out; the error is second order in D_out - D_in.
- Pulay term: energy-weighted matrix from the eigenvalues of F[D_in].
- Extra term: derivative of S^-1/2 contracted with F[D_out] - F[D_in] (`overlap_term` in the GPAW prototype). It needs a second Fock build. The difference of two Fock matrices is small, so a coarse grid (`two_grid.py`, `cosx.py` level 0) should be enough: to be tested.

## Plan

1. CPU prototype, H2O, FP64: force = -dE/dR by finite differences at an unconverged density. Accept: error falls with the square of the residual.
2. NVE of H2O and benzene against converged MD. Accept: drift not above 3x that of the reference, residual flat. ~1 ps is needed; ask the user before that run.
3. Go / no-go: measure the split above for a molecule of 3-7 rings (ask first). Continue only if the bound is above 1.5x.
4. GPU path in the scanner: `mf.nuc_grad_method().as_scanner()`, opt-in.
5. Relaxation, separately and simpler: loose SCF while forces are large (`conv_tol_grad` tied to the current max force), tight at the end; compare total time and final geometry. Shadow forces may allow an even looser SCF, because their error is second order.

Not usable for: single energies, small gaps, fractional occupations, degenerate radicals.
