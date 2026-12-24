---
type: Task
title: GPU exact exchange (DF-K) for PBE0, closed and open shell
description: Occupied-orbital DF-K in FP32 with a register-tiled GEMM; the existing GPU K runs out of memory and its GEMM is too slow
tags: [df, exchange, hybrid, PBE0, UKS, GPU, GEMM]
timestamp: 2026-12-24
---

# GPU exact exchange (DF-K)

Status: **implemented 2026-12-24, waiting for review by the user** (steps 1-7).

## Result

| | before (table below) | now |
|---|---|---|
| 3 rings, grid 1: SCF | 13.5 s | 5.8 s (K on GPU, libxc on CPU) |
| 5 rings, grid 3: SCF | 54.5 s | 20.5 s (16 cycles) |
| 5 rings: J+K per cycle | 2.37 s | 0.63 s (K 0.63 s on GPU, J 0.10 s in parallel on CPU) |
| 7 rings (nao 595, naux 3009), grid 1 | - | converges; K 1.76 s per cycle, B 2.13 GB resident |

- Files: `pyscf/OpenCL/df_k.cl`, `df_k.py`; hook `pyscf/df/df_jk.py:get_jk` (`with_df.k_backend = 2`); tests `tests/test_df_k_gpu.py`; benchmarks `expamples_prokop/bench_df_k_gemm.py`, `bench_pbe0_ribbon.py`.
- GEMM: X 560-770, K 410-430 GFlop/s (only the triangle counted), tile (8,8,8,8,16).
- **FP32 sums must be short.** Long all-positive sums lose their small terms, which biases K always in the same direction: 73 uHa for 8448 terms per sum, 4 uHa for 512 (`K_SUM`), at the same speed. With the bias PBE0 also needed 3 more cycles.
- No orbitals (initial guess, extrapolated or difference density): the density matrix is factorized, negative eigenvalues included; no CPU K. The log says which source was used.
- Forces: `df/grad/rhf.py:get_k_force` contracts screened int3c2e_ip1 on the fly from D_Pij (FP64 on the CPU, 1e-9 from the old code); UKS hybrids now also use the GPU XC force. 3 rings: 33 s -> 6 s, measured on a busy machine.
- E(A) = -780.37616 Ha, E(B)-E(A) = 0.3167 eV (anion), 1.4385 eV (neutral), as required.
- CPU timings vary by 2x with other jobs on this machine. Largest remaining setup cost: the CPU build of `_cderi` (5 s for 5 rings).

### Range-separated hybrids (step 7)

K = hyb K_full + (alpha-hyb) K_LR is fitted with the single operator v = [hyb + (alpha-hyb) erf(w r)]/r in metric and integrals (`df_k.py:RSHExchangeDF`), so there is one tensor on the card, the same kernels and the same time per cycle as PBE0. J uses its usual path without `_cderi` (`j_only` / `j_direct`).

- Error of Ex against four-center integrals (H2O, H2O-, benzene; SVP, TZVP): the same as PySCF's two separate fits within 0.5 uHa, 5 uHa for H2O-/TZVP. Energies therefore differ from CPU PySCF by a few uHa beyond FP32.
- 3-ring anion, wB97X, grid 1, loaded machine: SCF 40.5 s (K on CPU) -> 9.2 s, energies 7 uHa apart; K 0.20 s per cycle.
- **The metric of erf(w r)/r alone (LC-wPBE, wB97) is singular to rounding.** Its Cholesky factorization succeeds or fails by luck and is not unique; factorizing again in the force code gave forces wrong by 0.1 Ha/Bohr. Now eigenvalues decide the method, the factor is kept with the tensor, and `get_k_force` checks that factor and tensor belong together.
- With VV10 (wB97X-V) SCF works with K on the GPU and VV10 on the CPU; forces take the old CPU path. Meta-GGA (wB97M-V) needs tau in the grid kernels.

---

Original task description. Written for an agent who starts from zero. Read first: `AGENTS.md`, `doc/topical_audit.md`, `doc/reports/2026-07-SCF_setup_breakdown.md`.

## Why

PBE runs on the GPU. With PBE0 only the density, grid and Vxc matrix do; the exchange matrix K does not, and it takes most of the time.

UKS anion of H-bonded ribbons, PBE0/def2-SVP, `apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval='cpu')`, conv_tol 1e-6, GTX 1650 and 8 CPU cores, measured 2026-12-24:

| | 3 rings, grid 1 | 5 rings, grid 3 |
|---|---|---|
| nao / naux / occupied (a, b) | 331 / 1665 / 66, 65 | 463 / 2337 / 92, 91 |
| SCF total | 13.5 s (14 cycles) | 54.5 s (16 cycles) |
| **J+K on the CPU** | **11.2 s (83 %)** | **46.9 s (86 %)** |
| XC (GPU, with libxc on the CPU) | 1.4 s | 5.6 s |
| of which libxc | 0.2 s | 1.0 s |
| setup (DF tensor, grid, GPU) | 1.1 s | 3.7 s |
| one J+K call | 0.64 s | 2.37 s (J alone: 0.38 s) |

## What exists and why it is not enough

`pyscf/OpenCL/df_jk.py: DFJKPlan.get_jk(with_k=True)`, switched on by `with_df.backend & 2`:

- **Memory.** It stores B unpacked and two buffers of `naux*nao*nao` per spin. For this UKS case with 3 rings it already fails with `MEM_OBJECT_ALLOCATION_FAILURE`. The card has 4.1 GB, and the driver reports 1.02 GB as the largest single buffer.
- **Work.** It multiplies by the full density matrix. Occupied orbitals need `nocc/nao`, about 1/5, of that.
- **Speed.** `matmul_tiled*` reaches only 40-50 GFlop/s here. At that rate even the occupied-orbital algorithm would be slower than the CPU.

The kernel `gemm_regtile` in `~/git/dftbplus/rust_dftb/src/qmqm/gpu_gemm.cl` was measured from pyopencl on the same card, 32 matrices of 320 x 320, FP32:

| TX, TY, RTX, RTY, TK | SPLIT_M | GFlop/s |
|---|---|---|
| 8, 8, 8, 8, 16 | 5 | **559** |
| 16, 8, 4, 8, 16 | 5 | 500 |
| 8, 8, 8, 8, 16 | 1 | 383 |

It handles square matrices only; here it must become rectangular.

## Algorithm

For each spin, `B` = `_cderi` (lower triangle, `naux x nao(nao+1)/2`) and `C` = occupied orbitals times sqrt(occupation):

    X[P,i,m] = sum_n B[P,mn] C[n,i]        2 naux nao^2 nocc flop
    K[m,n]   = sum_Pi X[P,i,m] X[P,i,n]    the same; half with symmetry

- Process `naux` in blocks. The unpacked block and X exist for one block only, and K accumulates over blocks.
- Keep B on the card as a triangle in FP32: 0.37 / 1.00 / 2.13 GB for 3 / 5 / 7 rings. Split it into several buffers because of the 1.02 GB limit. If it does not fit, stream blocks from the host; do not silently change the method.
- Work: 5 rings, both spins, 183 + 91 = 274 GFlop per cycle.

**Expected gain (estimate, not measured).** At 500 GFlop/s, 274 GFlop take 0.55 s against about 2.0 s for K on the CPU now. The 5-ring SCF would drop from 54 s to about 30 s. Moving J to the GPU as well saves up to 6 s more. On a larger card the gain grows with its FP32 speed.

## Precision

- FP32 for K is good enough: occupied-orbital K for 3 rings in FP32 (NumPy) against FP64 gives `max|dK| = 3.5e-6` and an energy error of 8 uHa (0.2 meV) with the 0.25 PBE0 factor. We need about 1 meV in energy differences.
- Accumulate K over blocks in FP64 or with compensated summation; blocks are few, so it is cheap.
- **Do not** use the FP32 J of `DFJKPlan` for energies: it has a mHa offset. Keep J on the CPU, or use the existing `j_direct` route.

## Steps

1. Rectangular `gemm_regtile` (M x K times K x N) plus a symmetric variant that computes one triangle (see `GEMM_TRI`). Benchmark it in the real shapes: `(block*nao, nao) x (nao, nocc)` and `(nao, block*nocc) x (block*nocc, nao)`. **Stop and report if it stays below 200 GFlop/s**, since the gain over the CPU would then be small.
2. A new plan class or mode beside `DFJKPlan` (do not rewrite the old path) with blocks, preallocated buffers and `nset` = 1 or 2.
3. Hook into `pyscf/df/df_jk.py`. SCF passes the orbitals as `dm.mo_coeff`, `dm.mo_occ`; the **first call (initial guess) has no orbitals**. Use the CPU K for that call, or factorize the density matrix. Log which one was used.
4. Allow it in `production_box_gemm_gto` for hybrids, so that J and K can have different backends. K needs `_cderi`, i.e. `df_build_mode='full'`.
5. PBE0 functional on the GPU: exchange times 0.75 in `pbe.cl` and `pbe_pol.cl`, and the `_is_pbe_xc` gate. It saves only 0.2-1.0 s, so do it after K.
6. K part of the forces, closed and open shell (`pyscf/df/grad/rhf.py`, `uhf.py`, `uks.py`). Profile first.
7. Range-separated hybrids need a second DF tensor. Out of scope; raise an error.

**Available now without new code:** start PBE0 from a converged GPU PBE density (`mf.kernel(dm0=dm_pbe)`). For the 3-ring anion this lowers PBE0 from 13.4 s (14 cycles) to 9.6 s (11 cycles) and gives the same energy within 0.5 uHa, but the PBE run itself costs 2.2 s.

## Tests

`tests/test_df_k_gpu.py`, in the style of `tests/test_uks_gpu.py`:

- K against the CPU for the same orbitals: H2O and benzene, closed shell, cation and anion. Target `max|dK| < 1e-5`, exchange energy error < 2e-5 Ha.
- The result does not depend on the block size.
- PBE0 SCF energies against the CPU, RKS and UKS, error < 2e-5 Ha.
- 3-ring ribbon anion, PBE0/def2-SVP, grid 1: E(A) = -780.37617 Ha; E(B)-E(A) = 0.3167 eV for the anion and 1.4385 eV for the neutral. Geometries: `~/git/SPAMMM/ERC2026/edge_junction_models/3_rings_state{A,B}.xyz`.
- 5-ring timing table as above, before and after.
- All existing parity tests still pass.

Warning: the working tree contains uncommitted UKS work (`pbe_pol.cl`, `xc_grid.py`, `dft/uks.py`, `df/grad/uks.py`, `grad/uks.py`, `tests/test_uks_gpu.py`). Do not revert or overwrite it. Do not commit unless the user asks; only the user marks the task as done.
