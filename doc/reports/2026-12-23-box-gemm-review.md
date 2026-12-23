---
type: ReviewReport
title: Review of the box-GEMM GPU XC path (GTX 1650)
description: Independent re-measurement of box_gemm / box_gemm_gto, defects found, fixes, and speedup experiments
tags: [opencl, dft, xc, gpu, gtx1650, review, box_gemm]
timestamp: 2026-12-23
---

# Review of the box-GEMM GPU XC path

**Reviews:** commit `0177b3136` and [2026-12-12-GTX1650-XC-MD-optimization-report.md](2026-12-12-GTX1650-XC-MD-optimization-report.md).
**Hardware:** GTX 1650 laptop, driver 530.41.03. PBE, grid level 2, `minao` density matrix, reference = CPU `NumInt` FP64 on the same grid.

## 1. Re-measured performance (before any fix)

Wall time per XC call, minimum of 10 after 5 warm-up calls, run sequentially.

| System | `radial_screened_splitk` | `box_gemm` | `box_gemm_gto` | speedup (GTO) | dExc Hermite / GTO [Ha] |
|---|---:|---:|---:|---:|---:|
| benzene 6-31g | 20.59 ms | 3.14 ms | 3.29 ms | 6.3x | -2.1e-5 / +5.4e-7 |
| benzene cc-pVDZ | 32.88 ms | 10.11 ms | 10.59 ms | 3.1x | -1.4e-5 / +9.8e-7 |
| PTCDA 6-31g | 389.55 ms | 50.85 ms | 52.57 ms | 7.4x | -1.0e-4 / +4.5e-6 |

- The baseline here is the radial path *after* its Tier-1 fixes. The 11.6x in the 2026-12-12 report is against the kernels before that commit; that baseline was not re-timed.
- f-shells work in the box kernels: H2O, H2S and benzene in cc-pVTZ give max|dVxc| 7e-6 to 1.1e-5.
- PTCDA SCF energies: |dE| 4.1e-6 Ha (step 1) and 7.2e-6 Ha (MD2) at `conv_tol=1e-6`. The CPU reference takes the same 20 / 13 cycles at 1e-6 and 1e-8, so comparing GPU 1e-6 with CPU 1e-8 is fair.

## 2. Defects found

| # | Defect | Evidence | Origin |
|---|---|---|---|
| 1 | `box_gemm.cl`, `box_gemm.py` were not in git | clean checkout: `ModuleNotFoundError: pyscf.OpenCL.box_gemm` | `0177b3136` |
| 2 | `_xc_plan_cache` never evicts, so VRAM grows with each new geometry | PTCDA 545 -> 1542 MiB in 8 steps (~140 MiB/step) | older |
| 3 | box profiles set `conv_tol=1e-8`, below the FP32 noise floor, yet claim `converges_default_scf` | PTCDA step 1: not converged in 50 cycles; 21 cycles at 1e-6 | `0177b3136` |
| 4 | radial screened kernels kill the OpenCL context when an atom exceeds `MAX_AO_ATOM=16` | cc-pVTZ: `INVALID_COMMAND_QUEUE`; same with the `bf41d654f` kernels | older |
| 5 | GPU XC silently falls back to CPU libxc for anything but PBE | BLYP, B3LYP: `xc_eval_mode == 'cpu'`, no message | older |
| 6 | `mol.cart=True` fails | shapes (25,24) vs (25,25) in all 3 profiles tested | older |
| 7 | no automated parity test; `bench_ab.py` cited in the report is missing; `bench_md_scf_cycle.py` hard-codes `conv_tol=1e-8` while the headline rows use 1e-6 | - | `0177b3136` |

## 3. Redundant work (operation counts, not measured speedups)

| System | active AO/box (mean) | phi re-evaluation in rho | exp per-AO / per-shell | off-diagonal vmat tasks |
|---|---:|---:|---:|---:|
| benzene cc-pVDZ | 91 / 120 | 1.95x | 1.61x | 49% |
| PTCDA 6-31g | 106 / 286 | 2.36x | 1.79x | 61% |
| PTCDA cc-pVDZ | 168 / 490 | 3.36x | 1.71x | 73% |

k-d tree grid ordering is not worth it: on PTCDA it cuts estimated rho GEMM work by 10% but raises vmat block-tiles by 6%.

Sections 1-3 describe the state *before* the changes below.

## 4. Fixes

| # | Fix |
|---|---|
| 1 | Missing files committed. |
| 2 | `MAX_CACHED_PLANS = 2`. Old plans are dropped, not released, so a plan still held by an `mf` stays valid. PTCDA VRAM is flat at 636 MiB over 8 geometries (~960 MiB with the phi cache of section 5). |
| 3 | `conv_tol=1e-6` in the three `box_gemm*` profiles. PTCDA converges in 21 cycles with profile defaults. Other FP32 profiles still use 1e-8. |
| 4 | `setup_onthefly` raises `NotImplementedError` when an atom exceeds `MAX_AO_ATOM` / `MAX_SHELL`. |
| 5 | Non-PBE raises unless `xc_eval='cpu'` is given: `apply_gpu_profile(mf, name, xc_eval='cpu')`. **Behaviour change** for scripts that relied on the silent fallback. |
| 6 | `mol_c2s()` returns the identity for `mol.cart`. |
| 7 | `tests/test_box_gemm_parity.py` (29 tests, ~5 s), `expamples_prokop/bench_xc_ab.py`, `bench_md_scf_cycle.py --conv-tol`. |

The older `fused='gemm'` crash is fixed in section 6.

## 5. Speedup experiments

Commands: `bench_xc_ab.py --rounds 1`, one process at a time. Minimum times, `box_gemm_gto`; "before" = commit `79c931366`.

| System | wall before -> after | rho CL | vmat CL |
|---|---:|---:|---:|
| benzene 6-31g | 2.96 -> 2.72 ms (-8%) | 1.32 -> 1.10 | 1.28 -> 1.23 |
| benzene cc-pVDZ | 10.52 -> 8.73 ms (-17%) | 4.18 -> 3.49 | 5.59 -> 4.76 |
| PTCDA 6-31g | 50.12 -> 44.47 ms (-11%) | 20.16 -> 16.66 | 27.12 -> 24.83 |

Errors against CPU are unchanged. PTCDA SCF (step 1): 21 cycles, 1.63 s, |dE| = 6.0e-6 Ha.

1. **Fuse vmat blocks (i,j) and (j,i): adopted.** An off-diagonal task computes `A_i^T Phi_j + Phi_i^T A_j` as one 16-wide GEMM (8 points x 2 sides). Registers and local memory are unchanged, and each AO is evaluated once instead of twice.
2. **Reuse phi in rho: adopted.** AO values of the active AOs are cached in VRAM once per geometry (`phi_cache_mb=512`; 154 MiB and ~3 ms for PTCDA 6-31g, 243 MiB for cc-pVDZ). Above the budget they are evaluated on the fly. The switch must be compile-time: a runtime `use_phi` argument gained only 6% on rho instead of ~17%.
3. **Radials per shell: not implemented.** Making *all* remaining exponentials free would take PTCDA from 44.5 to 40.9 ms (-8%). Per-shell evaluation removes only ~44% of them, so at most ~3-4%.
4. **k-d tree grid order: rejected** (section 3).

What remains is mostly GEMM, local/global memory traffic and barriers, so further AO-evaluation tricks will not help much. In the 2026-12-12 report `DF.build` is 58% of the PTCDA MD step; that is the larger target.

## 6. Old precomputed paths: two crashes fixed

- `fused='gemm'` and the blocked path: `setup_precomputed_gto` left `buf_vmat = None`, so the GPU wrote through a null pointer. The error surfaced later as `INVALID_COMMAND_QUEUE`. The buffer is now allocated; `test_opencl_xc_scf.py` runs to the end.
- `fused='tiled'` with LDA: `INVALID_ARG_SIZE`, because the GGA argument positions were used for the shorter LDA kernel.

`test_precomputed_paths` covers gemm / blocked / tiled for PBE and LDA.

## 7. MD step: `DF.build` and setup

`DF.build` on PTCDA 6-31g (nao 286, naux 2284, 8 threads): 1357 ms, of which int3c2e 434 ms and metric + Cholesky 66 ms. The rest is mostly the whitening TRSM and the transposes and copies around it. Only exchange needs the whitened tensor. For J alone, `J = I^T (V^-1 (I D))` with the raw integrals `I` gives the same matrix.

Changes, default in the three `box_gemm*` profiles:

1. `DF.build_j_only()` / `df_build_mode='j_only'`: keeps raw int3c2e and the Cholesky factor. J differs from the whitened one by 3.6e-13 (PTCDA). Cost per cycle is ~29 ms, hidden behind GPU XC. Hybrids, `storage='outcore'`, `_cderi_to_save` and an existing `_cderi` use `full`. If the tensor does not fit `max_memory` it raises instead of spilling to disk.
2. `apply_gpu_profile` runs these CPU integrals in a thread while the GPU builds grids and the XC plan.
3. `apply_gpu_profile` builds grids on the GPU if the caller has not built them and the grid scheme is supported.

`bench_md_steps.py`, idle machine, median of 4 warm steps with projected MOs as the guess:

| System | setup | SCF | whole step |
|---|---:|---:|---:|
| PTCDA 6-31g | 1894 -> 708 ms | 976 -> 1019 ms | 2882 -> 1738 ms (-40%) |
| benzene cc-pVDZ | 99 -> 59 ms | 143 -> 149 ms | 242 -> 206 ms (-15%) |

The "before" column already uses GPU grids. "Step" is setup + SCF, **without forces**. Timings are very sensitive to background load.

Tried or measured, not adopted:

- **Smaller auxiliary basis** (`def2-universal-jfit`, naux 1558 vs 2284): int3c2e only 479 -> 437 ms, and max|dJ| against exact J grows from 9e-6 to 1.4e-4.
- **Schwarz-screened int3c2e**: 73-74% of pairs survive at 1e-11..1e-12. At 12 threads 387 -> ~320 ms, plus ~100 ms of Python pair tables, so no net gain yet.
- **Precomputed orthogonalisation for `eigh`**: not faster (6.1 vs 5.5 ms).
- **CPU-GPU traffic**: all `enqueue_copy` calls together take 9 ms of a 1641 ms SCF. Not a bottleneck.

Profiled PTCDA SCF (1641 ms, 27 XC calls): GPU computing rho and the potential matrix 1081 ms (the CPU blocks in `queue.finish()` meanwhile; this is GPU work, not idle time), `eigh` 324 ms, DIIS 103 ms, chkfile 37 ms. What is left is the number of cycles (11-14 warm), the XC kernels, `eigh` (12 ms per call here vs 6 ms in isolation, cause unknown) and int3c2e.

## 8. Libraries: repo only

Sections 1-7 were measured with the C libraries of a pip-installed PySCF **2.11.0** under the Python code of this repo (2.13.1), through a silent fallback. All libraries are now built from `pyscf/lib` (commands in `AGENTS.md`), and `pyscf/__init__.py` no longer adds a pip-installed pyscf to the package path; a missing library raises.

This fixed two crashes, forces and plain (non-DF) `RKS` SCF: `libccsdt` and `CVHFgrad_{j,k}_prescreen` were missing in 2.11.0. All 6 failures in the four `pyscf/df/test` files run are gone (41/41), plus 114/114 in `test_rks` (grad), `test_rhf`, `test_numint`, `test_libxc`. `compact_gpu`'s `GTOnr3c_compact_drv` is available again.

PTCDA 6-31g with the repo libraries (`bench_md_steps.py`): setup 1984 -> 805 ms, step without forces 2975 -> 1855 ms.

GPU time in one PTCDA XC call: 46.1 ms wall, of which 43.7 ms are kernels executing (OpenCL events): potential matrix 26.0, density 16.8, functional ~1.0. Host work and transfers ~0.3 ms.

`eigh` stays at 13-16 ms per call inside the SCF with and without the MKL `LD_PRELOAD` of the shell, so the preload is not the cause of the slowdown.

**Forces dominate the real MD step.** One PTCDA force evaluation takes 12-13 s at 4 threads (11.5 s at 12): `df/grad/rhf.py:get_j` 6.6 s (6.2 s of it derivative int3c2e) and `grad/rks.py:get_vxc` 6.1 s, all on the CPU. GPU-built grids carry no AO screening table; adding one brings `get_vxc` from 5.7 to 4.9 s, so screening alone does not solve it. Benzene cc-pVDZ forces from the GPU SCF match the CPU to 4.4e-6 Ha/Bohr.

## 9. Forces

**XC force on the GPU** (`XCGridPlan.nr_rks_xc_force`, kernel `force_gga_box_gemm_gto`). The CPU code builds a (3,nao,nao) matrix and contracts it afterwards. The kernel forms the force directly:

    F_A = -2 sum_g sum_{i in A} [ Z_i grad(phi_i) + X_i grad(w.grad(phi_i)) ],   X = D phi,   Z = D (2 w0 phi + w.grad(phi))

so it needs two GEMMs per box and only per-AO sums return to the host, which adds them per atom in FP64. All three `box_gemm*` profiles use it, with the GTO evaluator (second derivatives). No grid response, same as the CPU default.

**Coulomb force on the CPU, not GPU** (`df/grad/rhf.py:get_j_force`, C routine `GTOdf_j_ip1_force`). Screened `int3c2e_ip1` is contracted on the fly. The auxiliary-basis response follows from translational invariance, so `int3c2e_ip2` is not computed, and the SCF's raw int3c2e is reused. Differs from the old code by 2.4e-10 Ha/bohr (PTCDA, cutoff 1e-12).

`df/grad/rks.py:get_veff` uses both when the SCF holds a box_gemm plan for the same `mol` and `grids`. The per-atom result is in the `exc1_atom` tag; **the returned matrix then holds only the hybrid J/K part**. Hybrids use the GPU XC force and the old CPU J/K. Everything else (UKS, `grid_response`, NLC, no density fitting, other profiles) uses the CPU code as before.

| PTCDA 6-31g | CPU before | now |
|---|---:|---:|
| XC force, 4 threads | 4570 ms | 82 ms (force kernel 39 ms, density 18 ms) |
| J force, 4 threads | 5786 ms | 2362 ms |
| J force, 8 / 12 threads | - | 1.6-1.8 s / 1.3-1.5 s |

Whole step, `bench_md_steps.py`, median of 3 warm steps, SCF 4 threads, forces 8 threads. Run-to-run spread is about 20%:

| System | setup | SCF | forces | total |
|---|---:|---:|---:|---:|
| PTCDA 6-31g | 1944 -> 869 | 1078 -> 1315 | 11754 -> 2951 | 14.9 -> 5.1 s |
| benzene cc-pVDZ | 135 -> 86 | 200 -> 152 | 803 -> 177 | 1138 -> 395 ms |

**Split coordinates.** The first version was off by 5.7e-5 Ha/bohr on PTCDA. An FP64 CPU run with only the coordinates rounded to FP32 gave the same error, so the kernels were not at fault: at |x| ~ 10 bohr FP32 is off by ~5e-7. All box kernels now use hi + lo coordinates. XC force error: 1.5e-6 (PTCDA), 7e-7 (benzene). Cost: ~5% per SCF XC call on PTCDA (44.2 -> 46.5 ms), ~8% on benzene cc-pVDZ.

**Fixed: stale geometry.** `mf.reset(mol)` kept the GPU plan of the previous geometry, so `as_scanner()` (geometry optimisation, MD) silently used the old grid and AOs: 26 mHa error for H2O with O moved by 0.1 A. `reset()` now drops the plan and `get_veff` rebuilds it with the same profile, keeping the user's `conv_tol`. Earlier results from scanners with a GPU profile should be recomputed.

The J force has since moved to the GPU, see section 10.

## 10. Coulomb force on the GPU (`pyscf/OpenCL/j_engine.py`)

McMurchie-Davidson J engine. AO primitive pairs contracted with D, and auxiliary primitives contracted with c, are expanded in Hermite Gaussians. One generated kernel per (target order, source order) computes the potential of one set at the centres of the other. Running it both ways gives all atomic forces, including the auxiliary response and the metric term. No integrals are stored.

- Sources and targets are sorted by Schwarz bound. Bound > 1e-4: FP64; 1e-10 to 1e-4: FP32; below: skipped. Sums are FP64.
- `get_j_force(..., engine='cpu'|'gpu'|'auto')`. The GPU gradient path uses `auto`: GPU if `nao^2 * naux > 2e6` and the Hermite order is <= 14, else the C routine of section 9. Small molecules are faster on the CPU.
- Kernels compile on first use (1.6 s for 32 kernels with 8 threads, uncached), then come from the driver / pyopencl cache.

| J force, 8 CPU threads | CPU (section 9) | GPU | GPU error (Ha/bohr) |
|---|---:|---:|---:|
| PTCDA 6-31g | 1602 ms | 190-210 ms | 1.8e-8 (minao D), 4.5e-8 (converged D) |
| benzene cc-pVDZ | 125 ms | 69 ms | 4.2e-9 |

Precision on PTCDA (minao D): all FP64 383 ms, 9.6e-9; FP64 above 1e-4 194 ms, 1.8e-8; all FP32 147 ms, 1.5e-6.

**Bug found on the way:** hi/lo coordinates must be converted to FP64 *before* `hi - hi`. In FP32 that subtraction rounds for distant centres and limited even the FP64 pass to 1e-8 relative (3e-7 Ha/bohr on benzene). Finite differences showed libcint was right. The box kernels work in FP32 anyway and are not affected in this way. Test: `test_j_engine_fp64_far_centers`.

Whole step (`bench_md_steps.py`, median of 3 warm steps, SCF 4 threads, forces 8 threads; `full` = serial DF setup + CPU forces, same GPU XC in the SCF):

| System | setup | SCF | forces | total |
|---|---:|---:|---:|---:|
| PTCDA 6-31g | 2198 -> 761 | 1202 -> 1354 | 12667 -> 770 | 15.8 -> 2.9 s |
| benzene cc-pVDZ | 85 -> 47 | 179 -> 143 | 645 -> 117 | 920 -> 309 ms |

Total PTCDA force vs the CPU code at the same density: 1.1e-6 Ha/bohr.

Next target: the SCF, now about half of the step.

## 11. Fewer SCF cycles, nuclear attraction forces on the GPU

**Stopping at the noise floor.** With `conv_tol=1e-6`, `conv_tol_grad=1e-5` the last 5-8 cycles on PTCDA only followed FP32 noise (E jitters by ~1e-6 Ha; the GPU Fock matrix differs from FP64 by 5.7e-5 in |g|). The box profiles now share `BOX_SCF_KW`: `conv_tol=1e-5`, `conv_tol_grad=5e-5`, `conv_check=False`. `conv_check` is one extra undamped diagonalization; on PTCDA it raised the force error from 8e-6 to 3e-5 Ha/bohr.

**Initial density** (`pyscf/scf/dm_extrapolate.py`, `mf.dm_extrapolation = 6`, on in the box profiles, off elsewhere). The new overlap matrix is fitted as a combination of the last 6; the same weights combine the Loewdin densities, then McWeeny purification. No constant time step is needed. If the result is far from idempotent (geometry jump) the last density is used, and this is logged. **Only scanners use it** (`mf.as_scanner()`, `mf.nuc_grad_method().as_scanner()`, `pyscf.md`, geometry optimizers).

Replay of a 300 K, 1 fs PTCDA trajectory, mean cycles over the last 5 of 10 steps, errors vs tight convergence:

| Setting | cycles | max dF (Ha/bohr) |
|---|---:|---:|
| before | 12.8 | 3.1e-6 |
| extrapolation, old thresholds | 9.0 | 2.9e-6 |
| extrapolation, new thresholds, `conv_check=True` | 5.4 | 2.9e-5 |
| **extrapolation, new thresholds, `conv_check=False`** | **5.0** | **8.4e-6** |

**Energy drift** (benzene, 250 fs NVE, identical start): -1.8 uHa/atom/ps relative to tight convergence, ~0.2 K/ps; old settings -0.15. For long NVE runs set `mf.conv_tol_grad = 1e-5` after the profile (6.5 cycles at 7e-6, vs 9.1 before). PTCDA drift was not measured: the runs were too short.

**Nuclear attraction force.** 38 `int1e_iprinv` calls took ~260 ms per PTCDA step. The J engine now treats nuclei as s Gaussians of exponent 1e13 (error <= 1e-8 on PTCDA). Used inside `grad_elec` only, together with the GPU J force; ECP, X2C, finite nuclei, hybrids and classes that override `get_hcore` (QM/MM) keep the CPU code.

`bench_md_nve.py`, 4 CPU threads for everything, median of steps 8+:

| System | after section 10 | now |
|---|---:|---:|
| PTCDA 6-31g | 2616 ms, 12.9 cycles | 1590-1670 ms, 5.4 cycles |
| benzene cc-pVDZ | 331 ms, 9.1 cycles | 269 ms, 5.0 cycles |

Total PTCDA force vs CPU code at the same density: 1.2e-6 Ha/bohr.

**Timing caveat.** The GPU sometimes runs the same XC call in ~110 ms instead of ~48 ms for several seconds, at unchanged reported clocks. Seen three times, not reproduced on demand, cause unknown. Repeat a benchmark that looks 2x slow.

**Upstream quirk.** `md.set_seed()` does not affect `MaxwellBoltzmannVelocity` (its default `rng` is bound at import); pass `rng=` for reproducible velocities.

Remaining PTCDA step: CPU int3c2e in the setup ~460 ms, SCF ~400 ms, forces ~500 ms.

## 12. Coulomb matrix on the GPU without stored three-center integrals

Density fitting needs (ij|P) for J = (ij|P) (P|Q)^-1 (Q|kl) D_kl. Until now they were computed on the CPU at every geometry and kept in RAM (`j_only`). `DirectJ` (`pyscf/OpenCL/j_engine.py`, `DF.build_j_direct`) never forms them: rho_P is the potential of the AO pair density at the auxiliary functions, J_ij the potential of the fitted density at the AO pairs, both from the kernels of section 10.

- Density matrix -> Hermite coefficients and back are sparse matrices, built once per geometry (~1e5 nonzeros for PTCDA).
- J is linear in D: each SCF cycle computes only the change since the last one (restart after 20 increments).
- Forces reuse the fitting coefficients of the SCF.
- The metric (P|Q) and its factor stay on the CPU in FP64, with the same treatment of linear dependencies as `j_only`.

`df_build_mode`: `j_direct`, `j_only`, or `j_auto` (default of the box profiles): direct if `nao^2 naux > 5e7` and the Hermite order is <= 14. Hybrids still need `_cderi` and use `full`.

`bench_md_stages.py`, whole step with forces, 4 threads, both modes interleaved in one process, two repeats each:

| System | nao^2 naux | (ij\|P) in RAM | `j_only` | `j_direct` |
|---|---:|---:|---:|---:|
| guanine cc-pVDZ | 2.8e7 | 114 MB | **535 ms** | 650-711 ms |
| C-G pair 6-31g | 5.7e7 | 229 MB | 785-794 ms | **686-705 ms** |
| C-G pair cc-pVDZ | 1.6e8 | 625 MB | 1119-1462 ms | **994-1053 ms** |
| PTCDA 6-31g | 1.9e8 | 750 MB | 1562-1588 ms | **1241-1264 ms** |
| PTCDA cc-pVDZ | 4.8e8 | 1937 MB | 2894-2897 ms | **2172-2216 ms** |

`bench_md_nve.py`, PTCDA 6-31g: 1788-1801 -> 1350-1425 ms, same cycles and energy drift. **With the CPU busy (two rustc processes) the gain disappeared** (2117 vs 2156, 1725 vs 1773 ms).

PTCDA 6-31g setup 680 -> 230 ms; J per cycle ~85 ms beside XC (45 ms), ~50 ms alone.

Accuracy: J vs stored integrals <= 1.7e-9 in FP64 (PTCDA), 3.8e-9 mixed (up to 7.5e-8 for H2S cc-pVTZ cart); E and forces vs a converged FP64 CPU run, PTCDA: 6.6e-6 Ha, 1.4e-5 Ha/bohr (`j_only`: 8.6e-6, 1.4e-5).

Tried, no gain: a separate OpenCL queue for J.

## 13. PBE polish; Gaussians vs radial splines

**Host overhead of the J engine.** One J increment (PTCDA) spent 13 ms in GPU kernels but 34 ms in total. Now: all sources add up in one device buffer (one read per target instead of one per launch), all kernels are launched before the first read, and the primitive-to-AO map is built sparse (aux map 28 -> 5 ms). J increment 34 -> 23 ms, XC + J per cycle 75 -> 64 ms, forces ~450 -> ~255 ms.

`bench_md_nve.py`, 4 threads, old (b7f347078) and new code alternating, idle CPU:

| System | before | now |
|---|---|---|
| PTCDA 6-31g (3 runs each) | 1543 / 1554 / 1608 ms | 1277 / 1354 / 1388 ms |
| benzene cc-pVDZ (2 runs each) | 253 / 261 ms | 226 / 233 ms |

Tried, no gain: J after XC instead of beside it (69 ms per cycle); submitting the first J stage before XC (70 ms). FP64 threshold 1e-3 instead of 1e-4: not faster, and 8e-7 error in J for H2S cc-pVTZ.

**Gaussians vs splines.** Evaluating AO values alone (`fill_box_phi*`) takes the same time within a few percent: PTCDA 2.2 ms both, benzene cc-pVDZ 0.77 ms both. Whole XC call: PTCDA spline 45-51 ms, GTO 44-47 ms; benzene spline 7.4-8.7 ms, GTO 8.2-9.5 ms. Reasons to prefer GTO are accuracy (PTCDA dExc 5-9e-6 vs 1.0e-4 Ha) and no table setup, not speed. The mean contraction is short (2.42 primitives per Cartesian AO in PTCDA 6-31g); a long contraction would favour the spline, whose cost does not depend on it.

## 14. Incremental XC matrix

V_xc is linear in the grid potential `wv`; only the functional itself is not. `wv_increment` (`box_gemm.cl`) compares `wv` with the values already contained in V, tile by tile (64 points), and the vmat kernel integrates only the changed tiles; the host adds the change to V in FP64. Skipped changes stay in the comparison, so they cannot add up. Full integration on a new geometry, every 30 calls and with `profile=True`. Threshold `XCGridPlan.vmat_inc_eps = 1e-7`, 0 switches it off. GGA only.

- Skip score: sum over the tile of |change of wv| sqrt(rho). At equal error in the orbital gradient (1e-5, PTCDA) it leaves 37% of the work; max|change| leaves 73%.
- PTCDA 6-31g, both settings alternating in one process (4 steps each): XC + J per later cycle 70 -> 48 ms, step 1105 -> 970 ms. XC call alone 47 -> 32 ms; benzene cc-pVDZ 9.3 -> 7.2 ms. In separate `bench_md_nve.py` runs the gain was within the noise (+-100 ms).
- Force error vs tight SCF unchanged: PTCDA 7.0e-6 (full: 8.4e-6), benzene 4.8e-6 (4.7e-6) Ha/bohr. Energy drift, benzene 250 fs: -1.7 vs -1.3 uHa/atom/ps.
- 3e-7 is slightly faster per cycle (44 ms); from 1e-6 on, extra SCF cycles appear.
- The density step is not incremental: 43-76% of its work would remain even at a loose threshold, and the skip decision would need a bound before the evaluation.
