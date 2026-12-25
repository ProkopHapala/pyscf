---
type: Task
title: Shadow dynamics (one SCF step per geometry)
description: Carry the density as a dynamical variable and use the energy and forces of a shadow functional instead of a converged SCF; inventory of DFTB+, rust_dftb and GPAW, expected gain, plan
tags: [MD, relaxation, SCF, XL-BOMD, shadow, forces]
timestamp: 2026-12-24
---

# Shadow dynamics: one SCF step per geometry

Status: **in the library for relaxation**, `pyscf/scf/shadow.py:ShadowScanner(mf)` (RKS/RHF and UKS/UHF, CPU and GPU, tests `tests/test_shadow.py`): `e, de = scan(mol)` with about one SCF cycle per geometry, `scan(mol, max_residual=1e-4)` for final energies. 2.6-3.3x fewer Fock builds than BFGS with converged SCF; PTCDA wB97X 2x faster, same minimum (`MD_step_plan.md`). **MD:** `ShadowMD(mf)` in the same file, see "MD" below. The prototype `expamples_prokop/shadow_relax.py` uses the library class and adds the second Fock build and the finite difference test.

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

The gains above are for **MD**. It works for relaxation as well, see "Relaxation" below: FIRE is damped dynamics and uses only forces, energy need not be conserved, and the shadow error vanishes when the atoms come to rest.

Lessons to reuse:
- Failures show up after 100-1500 steps. Watch the residual D_out - P, not only the energy.
- A plain "one mixing step, then ordinary forces" ("bold") drifts by +24 to +54 meV/atom/ps: not usable for MD.
- A scalar K becomes unstable when the density response is large (849 Si atoms); then K must approximate the inverse Jacobian.
- A gap and integer occupations are needed.

## Relaxation (measured 2026-12-24)

Malonaldehyde from the start geometry `malonaldehyde_stateA.mol` to fmax 0.01 eV/A, grid 3, 4 threads. All runs were checked with a converged SCF at the end: same energy to 2 uHa, max |F| 0.005-0.010 eV/A.

| | geometries | Fock builds | time |
|---|---|---|---|
| PBE/SVP, BFGS, converged SCF | 21 | 120 | 3.2 s |
| PBE/SVP, BFGS, shadow | 23 | 42 | 3.0 s |
| PBE/SVP, FIRE, converged SCF | 56 | 248 | 7.4 s |
| PBE/SVP, FIRE, shadow (strictly 1 build per geometry after the first) | 65 | 75 | 7.7 s |
| PBE0/TZVP, BFGS, converged SCF | 20 | 99 | 12.5 s |
| PBE0/TZVP, BFGS, shadow | 19 | 33 | 9.4 s |
| wB97M-V/TZVP, BFGS, converged SCF, coarse XC grid | 18 | 84 | 17.8 s |
| wB97M-V/TZVP, BFGS, shadow, fine XC grid only | 19 | 32 | 16.2 s |

Single runs, +-20 % (the wB97M-V one took 22 s in an earlier version). About 10 of the shadow builds are the first SCF. BFGS runs repeat the SCF step while max |D_out - D_in| > 0.03.
**Fock builds fall 3x, time only 1.0-1.3x: setup and forces dominate.** BFGS needs 3x fewer geometries than FIRE here; it uses only forces too (its Hessian is a guess improved from forces).

What decided it:
- **Kernel.** Simple mixing of 0.5-0.6 diverges for this molecule even at a fixed geometry; 0.4 shrinks the residual 1.5x per step, the kernel 2-3x. It is a multisecant inverse Jacobian from the (D_in, D_out - D_in) pairs of the first SCF, in the Loewdin basis, kept for the whole run. It costs no Fock builds.
- **Project the carried density onto nocc orbitals.** Otherwise GPU exchange rejects it or needs all orbitals instead of the occupied ones.
- Predict from 1-2 previous densities, not 6: weights up to 130 amplify the errors of unconverged densities.
- First SCF with Fock DIIS (CDIIS). DIIS of the density did not converge for PBE.

## MD (measured 2026-12-25)

NVE, start 300 K (falls to about half by equipartition), 0.5 fs, def2-SVP, grid 2, same start velocities. Benzene:

| | fs | ms per step | drift, meV/atom/ps | rms of E_tot, uHa |
|---|---|---|---|---|
| PBE0, converged (`conv_tol_grad` 1e-5) | 100 | 231 | -0.3 | 30 |
| PBE0, `ShadowScanner` (relaxation class) | 100 | 193 | **-46** | 39 |
| the same + second Fock build | 100 | 208 | -50 | 37 |
| PBE0, `ShadowMD` | 200 | 203 | -0.03 | 42 |
| wB97X COSX, converged | 100 | 317 | -1.2 | 29 |
| wB97X COSX, `ShadowMD` | 100 | 217 | -1.8 | 69 |
| the same, `cosx_carry = 0.1` | 100 | 155 | -1.7 | 69 |

- The drift comes from carrying the density in a way that is not time-reversible, not from the missing second Fock build. `ShadowMD` uses the propagation of "Idea" above with 6 coefficients and K = 0.4 (scalar).
- The multisecant kernel of the relaxation is **unstable** in this propagation (E_tot explodes within 100 steps). 4 coefficients (alpha 0.15) drift by -39 meV/atom/ps, 8 are as good as 6. K = 0.15-0.25 is stable with a 3-4x larger residual.
- (`cosx_carry` meant the medium grid in these runs; it is the coarse one now, not repeated for MD.)
- PTCDA wB97X, `cosx_carry = 0.1`, 30 fs: 1.57 s per step, E_tot within -0.40/+0.19 mHa (E_kin 39 mHa), residual constant at 1-2e-2, no visible drift; too short for a number.
- Not tested: more than 200 fs, radicals except H2O+ (75 fs), time steps other than 0.5 fs, small gaps. Drifts below ~1 meV/atom/ps are not resolved in runs this short.

## Why forces cost more than in DFTB or GPAW

Benzene/def2-SVP, grid 2, one force, ms: PBE 53 (Coulomb + nuclei 34, XC 16); PBE0 79 (33, XC 10, exchange 23); wB97M-V 173 (35, XC 98, exchange 27).

- DFTB: two-center tables and a minimal basis, no grid, no three-center integrals. Times in the DFTB reports are per molecule in batches of 100-500.
- GPAW LCAO: local potentials on a uniform grid and two-center splines; no exchange (PBE). Forces there were not timed for this comparison.
- Here: Gaussian three-center derivative integrals for J and K, and second derivatives of the AOs on an atom-centered grid for XC.

Done the same evening (numbers above and in the next section are from before):
1. The XC force reuses the potential of the last SCF cycle if it belongs to the same density (`XCGridPlan._has_wv`); before, density, functional and VV10 were computed twice. Exact, not an approximation. No effect with `xc_coarse_level`, whose last cycle does not use the fine grid.
2. The Coulomb force runs on the worker thread beside XC and exchange (`df/grad/rks.py:j_force_async`; off with `mf.overlap_j_xc = False`).
3. Nuclear attraction forces on the GPU also for hybrids and open shells.

MD step of benzene, old and new code in alternating runs, ms:

| | forces old | forces new | step old | step new |
|---|---|---|---|---|
| PBE | 54-55 | 38 | 160-166 | 137 |
| PBE0, COSX | 93-97 | 67 | 289-306 | 270 |
| wB97M-V, COSX | 199-203 | 97 | 785-793 | 696-698 |

(One of the two new runs of PBE and PBE0 was disturbed by other programs, 178 and 387 ms per step, and is left out.)

Largest part now: setup + first cycle, 340 of 697 ms for wB97M-V. In it: COSX grids on the CPU (~40 ms), XC and VV10 plans (~50 ms), both COSX grids evaluated in the first cycle.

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
2. NVE of benzene against converged MD: done over 100-200 fs, accepted. ~1 ps still to do; ask the user before that run.
3. Go / no-go: measure the split above for a molecule of 3-7 rings (ask first). Continue only if the bound is above 1.5x.
4. GPU path in the scanner: `mf.nuc_grad_method().as_scanner()`, opt-in.
5. Relaxation: done, in the library, also open shells.

Not usable for: single energies, small gaps, fractional occupations, degenerate radicals.
