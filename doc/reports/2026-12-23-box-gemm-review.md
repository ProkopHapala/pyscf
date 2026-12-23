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
