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
