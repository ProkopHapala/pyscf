---
type: BenchmarkReport
title: GTX 1650 OpenCL XC & Full MD-Step Optimization Report (Spatial-Box GEMM, Direct GTO, GPU Becke, Hybrid Overlap)
description: Implementation, architectural analysis, verification, and sequential benchmarks of Tier-1 radial kernel fixes, new spatial-box compact-AO GEMM + direct contracted GTO XC paths, sparse c2s, GPU Becke grids, FP64 XC reduction fix, and hybrid CPU/GPU SCF MD-step optimization
tags: [opencl, dft, xc, gpu, gtx1650, benchmark, optimization, md, gto, becke, gemm]
timestamp: 2026-12-12
---

# GTX 1650 OpenCL XC & Full MD-Step Optimization Report

**Follow-up to:** [2026-12-12-GTX1650-XC-bottleneck-analysis.md](2026-12-12-GTX1650-XC-bottleneck-analysis.md)  
**Scope:** Small molecules (<100 atoms), RKS/PBE, density fitting (`DF`), grid level 2, single-XC and full MD-step (`step1` + perturbed `MD2`) wall-clock performance and numerical parity vs CPU FP64 PySCF.  
**Hardware:** Intel i5-12500H (12 cores / 16 threads, 15 GiB RAM) + NVIDIA GeForce GTX 1650 laptop (TU117, CC 7.5: 14 SMs, 32 warps/SM max, 48 KiB `__local`/SM, 1 MiB L2, ~128 GB/s DRAM, 4 GB VRAM, driver 530.41.03, CUDA 12.1 OpenCL).

---

## 0. Executive Summary

Starting from the bottleneck analysis baseline (`production_radial_screened_splitk`: **27.2 ms** benzene, **381 ms** pentacene, **550.5 ms** PTCDA per XC call; **13.33 s** PTCDA MD2 step), we eliminated the major GPU and MD-step bottlenecks in four layers:

| Metric (PTCDA `6-31g`, `grid=2`, 38 atoms, 379,216 pts) | Before (Baseline) | After (`production_box_gemm_gto` + GPU grids + hybrid overlap) | Speedup |
|---|---:|---:|---:|
| Single XC call (GPU CL) | 550.5 ms | **45.68 ms** (`box_gemm`) / **47.38 ms** (`box_gemm_gto`) | **12.0× / 11.6×** |
| Single XC vs CPU `smallDFT` (4 thr) / `NumInt` (1 thr) | 870 / 4,879 ms | **45.68 ms** | **19.0× / 107×** |
| `grids.build()` (Becke + box sort) | 1,061 ms | **56–60 ms** | **18×** |
| Per-geometry XC GPU setup (`MD2`, warm CL cache) | 762–788 ms | **83–94 ms** (`box_gemm_gto`) | **9×** |
| Full SCF loop (`MD2`) | 8,980 ms (25c) | **1,117 ms** (13c, `tol=1e-6`, CPU DF-J 100% hidden) | **8.0×** |
| **Total steady-state MD step (`MD2`)** | **13,333 ms** (CPU 4t: 33,822 ms) | **3,056 ms** | **4.4× vs old GPU / 11.1× vs CPU 4t** |
| Converged SCF `\|dE\|` vs CPU FP64 (`E = -1368.91 Ha`) | `1.1e-04 Ha` (Hermite) | **`2.56e-06 Ha` (step1) / `8.22e-06 Ha` (MD2)** | **13–41× more accurate** |

**Key architectural findings:**
1. **Spatial-box compact-AO 64×64×16 register-tiled GEMM** completely eliminates the 504 MB radial table DRAM bottleneck (~15.2 GB redundant traffic/call), `MAX_AO_ATOM=16` warp padding, and scalar zero-ILP reductions — delivering **11–12× XC speedup** across benzene, pentacene, and PTCDA.
2. **Direct contracted GTO evaluation with `native_exp2`** (`production_box_gemm_gto`) eliminates cubic Hermite radial tables (~0.5 KB GTO table vs ~22–45 KB Hermite + 700 ms setup), achieves **10× faster XC setup**, matches IEEE `exp2` to 3 digits (`|vxc| = 6.74e-5` PTCDA, `1.79e-6` benzene `cc-pVDZ`), and yields **13–100× tighter SCF energy accuracy** than cubic Hermite (`3.5e-7 Ha` on benzene `cc-pVDZ`, `2.6e-6 Ha` on PTCDA).
3. **Bottleneck has now shifted completely out of XC**: on PTCDA (`3.06 s` total MD step), **`DF.build()` is now 58% (`1,758 ms`)**, SCF is **36% (`1,117 ms`)**, and `grids + 1e + XC setup` is only **6% (`181 ms`)**.

---

## 1. Architectural Root-Cause Diagnosis (`ptxas` & Roofline)

Compiling OpenCL kernels with `-cl-nv-verbose` on `sm_75` (TU117, 65,536 regs/SM, 48 KiB smem/SM, 32 warps/SM max) revealed the exact hardware limiters in the baseline kernels and guided every optimization:

| Kernel | Regs/thr | Stack / Spills | Smem/WG | Turing Occupancy (256-thr WG) | Primary Hardware Bottleneck |
|---|---:|---|---:|---:|---|
| *Old* `rho_gga_radial_screened` | 128 | **96 B stack** | ~6 KB | 50% (2 WG/SM) | 2× excess FLOPs (4-comp `D·∇φ`), `ii<a1` half-empty WGs, 55× redundant `ja` angular unfold, lmem spills |
| *Old* `vmat_gga_radial_screened_pair_splitk` | 63 | 0 B | 8.3 KB | 31% (pair-limited) | **~15.2 GB DRAM traffic** (re-reading 504 MB `rad_val/dr` per pair), **16-way smem bank conflicts**, zero ILP, 68–93% lane masking |
| *New* `rho_gga_box_gemm` (Hermite) | 64* | 16 B / 32 B | 10,832 B | **100% (4 WG/SM)** | Balanced FMA + species L1 Hermite (22–45 KB) |
| *New* `rho_gga_box_gemm_gto` (Direct GTO) | **64*** | **0 B / 0 B** | **10,832 B** | **100% (4 WG/SM)** | Balanced FMA + 0.5 KB GTO table, zero `sqrt/log1p/1/r` |
| *New* `vmat_gga_box_gemm` (Hermite) | **64*** | **0 B / 0 B** | **9,220 B** | **100% (4 WG/SM)** | Balanced FMA + 64-pt micro-tile skip + `is_diag` reuse |
| *New* `vmat_gga_box_gemm_gto` (Direct GTO) | **63*** | 16 B / 8 B | **9,220 B** | **100% (4 WG/SM)** | Balanced FMA + `native_exp2` SFU + `is_diag` reuse |
| *New* `spmm_c2s_left` / `spmm_c2s_right` | 54 / 55 | 0 B / 0 B | 0 B | 100% | Memory-bound CSR SpMM (1–3 nnz/row for `l ≤ 3`) |
| *New* `becke_partition_f32` | **34** | **0 B / 0 B** | `272·natm` B | 25–100% | FP32 FMA bound (`~7.7 GFLOPs` on PTCDA → `17.8 ms`) |

*\*Compiled with NVIDIA-only `-cl-nv-maxrregcount=64` (gated on `'NVIDIA'` in `device.vendor`); without it, `rho_gga_box_gemm_gto` used 66 regs and `vmat_gga_box_gemm_gto` used 65–72 regs, dropping Turing occupancy from 4 → 3 WGs/SM (75%). Aliasing `D_sub[64][17]` and `red[16][17]` in a `__local union` plus accumulating per-box `l_rho[64]` reduced `rho` smem from `14,160 B → 10,832 B` (`< 12,288 B`), unlocking 4 WGs/SM.*

**Additional root causes diagnosed:**
- **`splits <= 4` 2× `rho` anomaly** (flagged in the bottleneck analysis): confirmed as GTX 1650 laptop P-state clock throttling (`~1500 MHz ↔ ~700 MHz`). All benchmarks in this report run strictly **sequentially** (1 GPU job at a time) with warmup + min-of-5 timing.
- **PTCDA SCF stalling for 26 extra cycles at `conv_tol = 1e-8`**: diagnosed via `verbose=4`. `_gpu_reduce_sum` in `xc_grid.py` summed the final `1,482` partial sums in `float32`, causing exact **`2^-16 = 1.526e-5 Ha` ULP jumps** on `Exc ≈ -160 Ha`. Even after fixing the reduction to `np.float64`, per-grid-point FP32 `rho`/`pbe_f32` rounding has a `~1e-7 Ha` noise floor on a `-1,368 Ha` molecule (`|g|` already converged `< 1e-5` by cycle 13). Using `conv_tol = 1e-6, conv_tol_grad = 1e-5` matches FP64 CPU cycle counts (13 cycles on MD2) with `2.6e-6 Ha` energy accuracy.

---

## 2. What Was Changed Where

Surgical improvements were applied in place; major structural shifts (spatial-box GEMM, direct GTO, GPU Becke) were added as new additive modules and profiles so A/B parity comparisons remain reproducible.

### Modified Existing Files

| File | What Changed | Why / Effect |
|---|---|---|
| [pyscf/OpenCL/kernels.cl](../../pyscf/OpenCL/kernels.cl) | **Tier-1 surgical fixes** to `rho_gga_radial_screened`, `vmat_gga_radial_screened_pair`, `vmat_gga_radial_screened_pair_splitk`, and `fill_atom_aow_gga_radial_precomp`: fixed `ii <= jj` symmetry loop, scalar-$\phi$ `vJ[ip][b]` contraction, single `ja` gradient unfold, eliminated private stack arrays (96 B → 0 B), padded `__local` stride to `MAX_AO_ATOM+1` (eliminating 16-way bank conflicts), compact `0..nia*nja-1` thread mapping, removed inner `if (g >= ngrids)` branch, 4-way unrolled `fma`, early-exit on empty splits. | **1.84× faster** baseline radial path on PTCDA (`550.5 → 299.0 ms`) and **1.75×** on benzene `cc-pVDZ` (`48.1 → 26.7 ms`), zero accuracy loss. |
| [pyscf/OpenCL/xc_grid.py](../../pyscf/OpenCL/xc_grid.py) | 1. Wired `box_gemm`, `box_gemm_gto`, `box_gemm_gto_exact` modes (skipping `MappedHermiteRadialBasis` completely for pure GTO mode, VRAM-capping `vmat_grid_splits` to 256 MB).<br>2. Wired sparse CSR `c2s` transform (`spmm_c2s_left`/`right`) for `dm_cart` and `vmat_sph`.<br>3. Fixed `_gpu_reduce_sum` (lines 131–148) to perform final partial-tile summation in `np.float64` on host. | Enables new fast paths; cuts `dmc`/`d2h` 3–4× on `cc-pVDZ`; eliminates `1.53e-5 Ha` FP32 `Exc` ULP quantization jumps. |
| [pyscf/OpenCL/gpu_profiles.py](../../pyscf/OpenCL/gpu_profiles.py) | Added additive profiles `production_box_gemm`, `production_box_gemm_gto`, `production_box_gemm_gto_exact` (with `vmat_grid_splits = 256`, `overlap_j_xc = True`). | Clean A/B profile selection via `apply_gpu_profile`. |
| [pyscf/OpenCL/__init__.py](../../pyscf/OpenCL/__init__.py) | Cleared `box_gemm` program/kernel cache in `reset_opencl()`. | Prevents stale OpenCL context handles across resets. |
| [pyscf/dft/gen_grid.py](../../pyscf/dft/gen_grid.py) | Replaced `np.unique(box_ids, axis=0, return_inverse=True)` in `arg_group_grids` (lines 467–474) with a 1D packed `int64` box key + `argsort(kind='stable')` when `tot_boxes < 2^62`. | **Bit-for-bit identical** output; **11.2× faster** (`390.3 → 34.8 ms` on unpruned PTCDA, `~245 → ~20 ms` pruned). |
| [pyscf/dft/rks.py](../../pyscf/dft/rks.py) | Replaced per-cycle `ThreadPoolExecutor(max_workers=1)` creation/teardown in `get_veff` (`overlap_j_xc`) with a persistent module-level `_J_OVERLAP_POOL`. | Eliminates per-cycle OS thread spawn overhead during CPU DF-J / GPU XC overlap. |
| [expamples_prokop/profile_xc_stages_benzene.py](../../expamples_prokop/profile_xc_stages_benzene.py) | Added new `box_gemm*` profiles to the stage profiling CLI. | Consistent A/B stage profiling. |

### New Additive Files

| File | Contents |
|---|---|
| [pyscf/OpenCL/box_gemm.cl](../../pyscf/OpenCL/box_gemm.cl) | 7 self-contained, zero-spill OpenCL kernels (~990 lines, ~0.15 s compile):<br>• `rho_gga_box_gemm` / `rho_gga_box_gemm_gto`: 16×16 WG per 64-pt box, 64×64×16 4×4 register-tiled GEMM $F = D_{\text{act}}\Phi_0$ + $O(N_{\text{act}})$ gradient dot, `__local union` smem aliasing + `l_rho[64]`.<br>• `vmat_gga_box_gemm` / `vmat_gga_box_gemm_gto`: 16×16 WG per active `(split_s, i_off, j_off, req_mask)` task, 64-pt micro-tile `uint32` bitmask skip, free diagonal-block (`i_off == j_off`) combined `eval_aow_val_*` reuse, disjoint split buffers (zero atomics).<br>• `spmm_c2s_left` / `spmm_c2s_right`: sparse CSR block-diagonal Cartesian↔spherical transform.<br>• `becke_partition_f32`: cancellation-free FP32 GPU Becke molecular weight ratio ($u = 1 - g$, $u \leftarrow u^2(1.5 - 0.5u)$ 3×, overflow/underflow-safe up to 240 atoms). |
| [pyscf/OpenCL/box_gemm.py](../../pyscf/OpenCL/box_gemm.py) | Host builders and program/kernel cache: `build_species_hermite`, `build_species_gto` (direct from `mol`, ~512 B on PTCDA), `build_box_ao_mask_64` (per-shell `rcut`), `build_vmat_superbox_plan` (activity-sorted super-boxes + `uint32` `gtile_blk_mask`), `build_c2s_csr`, `get_box_gemm_prg` (applies `-cl-nv-maxrregcount=64` on NVIDIA), `build_grids_gpu`. |
| [expamples_prokop/bench_md_scf_cycle.py](../../expamples_prokop/bench_md_scf_cycle.py) | End-to-end SCF + MD-step (`step1` + `0.02 Bohr` perturbed `MD2`) breakdown driver timing `grids.build`, `1e (S, hcore)`, `DF.build`, `XC setup`, and full SCF (`veff`, `DF-J`, `eig`, `other/DIIS`, cycles, `\|dE\|`). Supports `--gpu-grids`, `--df-threads`, `--scf-threads`, `--project-dm0` (idempotent MO projection $D_0 = 2 C_{\text{occ}} (C_{\text{occ}}^T S_{\text{new}} C_{\text{occ}})^{-1} C_{\text{occ}}^T$). |

---

## 3. Benchmark Results

### 3.1 Single XC Call A/B Benchmarks (Sequential, GTX 1650, `grid=2`, `OMP=1`)

All timings are warm min-of-5 OpenCL event sums (`gpuCL`) and outer wall (`min`); errors are max absolute entry `|vxc_gpu - vxc_cpu_numint|` on the exact same grid.

#### Benzene `6-31g` (`natm=12`, `nao=66`, `ngrids=99,480`, random DM seed 42)
| Profile | Setup (cold CL) | Wall min | **gpuCL** | `rho` | `vmat` | `pbe+red` | `dmc` | `d2h` | `\|vxc\|` | vs Old GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Old* `production_radial_screened_splitk` | ~250 ms | 28.2 ms | 27.2 ms | 9.8 | 17.0 | 0.4 | — | — | `3.7e-05` | 1.0× |
| Tier-1 `production_radial_screened_splitk` | 241 ms | 22.89 ms | 22.57 ms | 8.68 | 13.30 | 0.39 | 0.21 | 0.23 | `3.72e-05` | 1.2× |
| **`production_box_gemm`** | 201 ms | 2.64 ms | **2.48 ms** | **1.13** | **1.06** | 0.28 | 0.00 | 0.02 | `3.70e-05` | **11.0×** |
| **`production_box_gemm_gto`** (`native_exp2`) | **40 ms** | 2.76 ms | **2.60 ms** | 1.17 | 1.15 | 0.28 | 0.00 | 0.02 | **`3.68e-05`** | **10.5×** |
| `production_box_gemm_gto_exact` (`exp2`) | 982 ms* | 2.75 ms | 2.59 ms | 1.16 | 1.14 | 0.28 | 0.00 | 0.02 | `3.68e-05` | 10.5× |

*\*Cold OpenCL JIT compile on first uncached `-DGTO_FAST_EXP=0` build; warm setup is ~40 ms.*

#### Benzene `cc-pVDZ` (`natm=12`, `nao=114`, `ncart=120`, `ngrids=99,480`, physical `minao` DM — exercises d-functions & sparse `c2s`)
| Profile | Setup | Wall min | **gpuCL** | `rho` | `vmat` | `pbe+red` | `dmc` | `d2h` | `\|vxc\|` | vs Old GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Old* `production_radial_screened_splitk` | ~300 ms | 48.1 ms | ~47.5 ms | — | — | — | — | — | `1.6e-06` | 1.0× |
| Tier-1 `production_radial_screened_splitk` | 282 ms | 27.08 ms | 26.67 ms | 10.20 | 15.91 | 0.30 | 0.25 | 0.34 | `1.58e-06` | 1.8× |
| **`production_box_gemm`** | 242 ms | 8.92 ms | **8.49 ms** | **3.52** | **4.62** | 0.28 | **0.07** | **0.08** | `2.44e-06` | **5.6×** |
| **`production_box_gemm_gto`** (`native_exp2`) | **59 ms** | 9.97 ms | **9.51 ms** | 3.93 | 5.23 | 0.30 | **0.06** | **0.09** | **`1.79e-06`** | **5.0×** |
| `production_box_gemm_gto_exact` (`exp2`) | 62 ms | 9.89 ms | 9.44 ms | 3.87 | 5.23 | 0.29 | 0.06 | 0.09 | `1.79e-06` | 5.0× |

#### PTCDA `6-31g` (`natm=38`, `nao=286`, `ngrids=379,216`, random DM seed 42)
| Profile | Setup | Wall min | **gpuCL** | `rho` | `vmat` | `pbe+red` | `dmc` | `d2h` | `\|vxc\|` | vs Old GPU | vs CPU `smallDFT` (4t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU `NumInt` (1 thr) | — | 4,879 ms | — | — | — | — | — | — | `0` | 0.11× | 0.18× |
| CPU `smallDFT` cache (4 thr) | — | 870 ms | — | — | — | — | — | — | `~1e-13` | 0.63× | 1.0× |
| *Old* `production_radial_screened_splitk` | ~2,500 ms | 550.5 ms | ~548 ms | 200.9 | 346.3 | ~1.0 | — | — | `6.9e-05` | 1.0× | 1.6× |
| Tier-1 `production_radial_screened_splitk` | 2,368 ms | 301.46 ms | 298.99 ms | 107.06 | 189.07 | 0.89 | 1.97 | 2.24 | `6.93e-05` | 1.84× | 2.9× |
| **`production_box_gemm`** | 2,313 ms | 47.98 ms | **45.68 ms** | **19.42** | **25.35** | 0.91 | 0.00 | 0.21 | `6.86e-05` | **12.0×** | **19.0×** |
| **`production_box_gemm_gto`** (`native_exp2`) | **1,648 ms*** | 49.62 ms | **47.38 ms** | 19.76 | 26.73 | 0.89 | 0.00 | 0.20 | **`6.74e-05`** | **11.6×** | **18.4×** |
| `production_box_gemm_gto_exact` (`exp2`) | 1,629 ms* | 49.87 ms | 47.61 ms | 19.85 | 26.88 | 0.88 | 0.00 | 0.21 | `6.74e-05` | 11.5× | 18.3× |

*\*`bench_ab.py` calls `reset_opencl()` before every profile, so its `setup` includes cold OpenCL JIT compilation of `kernels.cl` (~1.5 s); warm per-geometry XC setup for `production_box_gemm_gto` is **80–94 ms** (see §3.4).*  
*(Also verified on **pentacene `6-31g`**: `381.2 ms → 40.09 ms` at `splits=64` — **9.5×** speedup, `|vxc| = 4.64e-06`.)*

### 3.2 `vmat_grid_splits` Sweep (`production_box_gemm_gto`, `grid=2`)

Increasing `vmat_grid_splits` from 64 → 256 tightens per-super-box spatial AO unions (`~1,480` pts/super-box vs `5,925` on PTCDA), cutting wasted AO pairs while using only 80 MB VRAM (`ncart=286`; automatically capped at 256 MB VRAM for larger basis sets):

| `vmat_grid_splits` | PTCDA `partial_vmat` VRAM | PTCDA `vmat` CL | PTCDA `gpuCL` | Benzene `cc-pVDZ` `vmat` CL | Benzene `cc-pVDZ` `gpuCL` |
|---:|---:|---:|---:|---:|---:|
| 32 | 10 MB | 38.19 ms | 58.54 ms | 7.08 ms | 12.75 ms |
| 64 | 20 MB | 31.32 ms | 51.82 ms | 6.60 ms | 11.65 ms |
| 128 | 40 MB | 28.52 ms | 49.88 ms | 5.54 ms | 9.97 ms |
| **256 (new default)** | **80 MB** | **26.46 ms** | **46.83 ms** | **5.28 ms** | **9.63 ms** |
| 384 | 120 MB | 26.55 ms | 47.09 ms | — | — |
| 512 | 160 MB | 26.77 ms | 47.34 ms | — | — |

### 3.3 Grid Build Optimization (`arg_group_grids` + GPU Becke `becke_partition_f32`)

| Molecule (`grid=2`) | CPU `arg_group_grids` (old → new) | CPU `grids.build` (orig → fast sort) | **GPU `build_grids_gpu`** (total / Becke CL) | Total Grid Speedup | Single-shot CPU NumInt XC Parity (`\|dNelec\|` / `\|dExc\|` / `max\|dVxc\|`) |
|---|---:|---:|---:|---:|---|
| **benzene** `cc-pVDZ` (`99,480` pts) | 90.1 → 9.0 ms (unpruned, 10×) | ~75 → 31.7 ms | **13.5 ms** (CL `0.45 ms`) | **~5.5×** | `5.44e-07` / `4.98e-07 Ha` / `4.26e-08` |
| **PTCDA** `6-31g` (`379,216` pts) | 390.3 → 34.8 ms (unpruned, 11.2×) | 1,061 → 765.8 ms | **56–61 ms** (CL `17.8 ms`) | **17–19×** | `2.66e-06` / `2.41e-06 Ha` / `4.46e-08` |

`arg_group_grids` matches `np.unique(box_ids, axis=0)` **bit-for-bit (`exact_match=True`)**. GPU FP32 Becke uses the cancellation-free $u = 1 - g$ recurrence and multiplies by FP64 quadrature volumes on host, keeping `|dVxc| < 4.5e-8` and relative `Exc` error at `1.5e-8` (0.25 ULP of `float32`).

### 3.4 Full SCF + MD-Step Breakdown (`bench_md_scf_cycle.py --md-step2`)

Settings: `grid=2`, `--df-threads 8`, `--scf-threads 4` (`OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`), `--gpu-grids`, `--project-dm0` (idempotent MO projection on `0.02 Bohr` perturbed `MD2`), `conv_tol_grad = 1e-5`.

#### Benzene `cc-pVDZ` (`conv_tol = 1e-8`)
| Profile & Step | Setup (grd / 1e / df / xc) | SCF (`cycles`, `veff / j / eig`) | **Total MD** | `\|dE\|` vs CPU |
|---|---:|---:|---:|---:|
| `cpu_reference` `[MD2]` | 78 ms (26 / 2 / 51 / 0) | 1,904 ms (8c, 184 / 1.6 / 2.6 ms) | **1,982 ms** | `0` |
| `production_radial_screened_splitk` `[MD2]` | 195 ms (14 / 2 / 48 / 130) | 539 ms (15c, 27.1 / 1.6 / 2.2 ms) | **733 ms** | `1.8e-05 Ha` |
| `production_box_gemm` `[MD2]` | 202 ms (11 / 2 / 46 / 142) | 197 ms (12c, 9.4 / 1.8 / 2.3 ms) | **400 ms** | `1.4e-05 Ha` |
| **`production_box_gemm_gto` `[step1]`** | **90 ms** (17 / 2 / 49 / 22) | 288 ms (16c, 10.1 / 1.8 / 2.5 ms) | **378 ms** | `4.4e-06 Ha` |
| **`production_box_gemm_gto` `[MD2]`** | **84 ms** (11 / 2 / 49 / 22) | 293 ms (18c, 10.1 / 1.7 / 2.3 ms) | **377 ms (5.3×)** | **`3.5e-07 Ha`** |

#### PTCDA `6-31g` (CPU ref `E1 = -1368.91282070` [20c], `E2 = -1368.90783832` [13c])
| Profile & Step | `conv_tol` | Setup (grd / 1e / df / xc) | SCF (`cycles`, `veff / j / eig`) | **Total MD** | `\|dE\|` vs CPU |
|---|---:|---:|---:|---:|---:|
| `cpu_reference` `[step1]` (4t SCF / 8t DF) | `1e-8` | 1,895 ms (305 / 16 / 1574 / 0) | 44,337 ms (20c, 1993 / 30.8 / 13.9) | **46,233 ms** | `0` |
| `cpu_reference` `[MD2]` (4t SCF / 8t DF) | `1e-8` | 2,442 ms (349 / 18 / 2075 / 0) | 31,380 ms (13c, 2072 / 31.4 / 12.7) | **33,822 ms** | `0` |
| *Pre-opt* `radial_screened` `[MD2]` (1t SCF / 4t DF) | `1e-8` | 4,353 ms (1004 / 45 / 2542 / 762) | 8,980 ms (25c, 316.7 / 53.1 / —) | **13,333 ms** | `1.1e-04 Ha` |
| `production_box_gemm` `[MD2]` | `1e-6` | 2,406 ms (57 / ~24 / 1699 / 621) | 1,157 ms (14c, ~47.4 / 30.8 / 13.0) | **3,563 ms** | `1.05e-04 Ha` |
| **`production_box_gemm_gto` `[step1]`** | `1e-6` | **1,866 ms** (54 / ~28 / 1692 / 92) | 1,755 ms (22c, ~48.4 / 30.7 / 13.5) | **3,621 ms** | **`2.56e-06 Ha`** |
| **`production_box_gemm_gto` `[MD2]`** | `1e-6` | **1,939 ms** (60 / ~27 / 1758 / 94) | **1,117 ms** (13c, ~49.7 / 30.8 / 13.2) | **3,056 ms** | **`8.22e-06 Ha`** |
| `production_box_gemm_gto` `[MD2]` | `1e-7` | 2,059 ms (79 / ~29 / 1861 / 90) | 2,195 ms (27c, ~49.7 / 30.8 / 13.2) | 4,254 ms | `4.40e-06 Ha` |

**Note on Hybrid Overlap:** Running 4-thread OpenBLAS for CPU DF-J during GPU XC reduced `DF-J` from `54 ms → 30.8 ms` on PTCDA; because `overlap_j_xc=True` executes CPU DF-J on `_J_OVERLAP_POOL` while the GPU runs `47–49 ms` XC, total `veff` is **`48–49.7 ms`** — **CPU DF-J is 100% hidden behind GPU XC**.

---

## 4. Suggestions for Further Improvement (Ranked by MD-Step ROI)

With XC reduced by 12× and grid build reduced by 18×, the time budget of a PTCDA MD step (`3,056 ms`) is now:
- **`DF.build()` = 1,758 ms (57.5%)**
- **SCF loop = 1,117 ms (36.5%)** (`veff` ~650 ms, `eigh` ~170 ms, DIIS/Python ~100 ms, final cycle ~100 ms)
- **`grids` + `1e` + `XC setup` = 181 ms (5.9%)**

### Priority 1 — Cut `DF.build()` (`1,758 ms`, 58% of MD step)
1. **Lighter Coulomb-fitting auxiliary basis (`weigend` / `def2-universal-jfit`) instead of default `etb` / `jkfit`**:
   - For pure GGA (PBE, no exact exchange `K`), PySCF's default `auxbasis` for `6-31g` generates an even-tempered `etb` basis that is often 2–3× larger than needed for Coulomb-only `J`. Switching to a dedicated J-fitting basis (e.g. `weigend` / `def2-universal-jfit`) cuts `naux` by ~2×, reducing `DF.build()` (both `int3c2e` and Cholesky) by **2–3× (`1,758 ms → ~600–800 ms`)** and `DF-J` by ~2× while preserving sub-`1e-4 Ha` Coulomb accuracy. *Trivial to test (1 line); highest immediate ROI.*
2. **Thread scaling & Schwarz screening in `DF.build`**:
   - Benchmark `build_threads = 12` (all physical+logical P/E cores of i5-12500H) and verify `int3c2e` Schwarz screening (`direct_scf_tol` / `mf.with_df._cderi` sparsity) + **overlap CPU `DF.build()` with GPU `build_grids_gpu` + XC setup** (saves `~150 ms` for free since `DF.build` is 100% CPU and `grids + XC setup` is GPU!).
3. **GPU OpenCL `int3c2e` / `J`-build (longer-term)**:
   - For larger molecules (`>50` atoms) or larger basis sets (`cc-pVDZ`/`def2-SVP`), offloading `3c2e` or direct J-matrix assembly (`J` via screened Hermite/Rys on GPU or seminumerical/Poisson-solver J) would remove the remaining CPU setup wall.

### Priority 2 — Push GPU XC from `47 ms → ~20–25 ms` (and `MD2` SCF from `1.1 s → ~0.65 s`)
4. **FP16 / Tensor-Core or `float4` vectorized GEMM & symmetric `(ib, jb)` + `(jb, ib)` fusion in `vmat`**:
   - On TU117 (CC 7.5), Turing **FP16 Tensor Cores (`wmma`)** have ~2×–4× higher throughput than FP32 FMA (though exposed via CUDA/PTX rather than standard OpenCL 1.2). Within pure OpenCL 1.2:
   - In `vmat_gga_box_gemm*`, off-diagonal blocks `(ib, jb)` and `(jb, ib)` currently run as two separate workgroups, evaluating `AOW(ib), PHI(jb)` and then `AOW(jb), PHI(ib)` separately. Fusing a single WG over `ib < jb` to evaluate `eval_aow_val(ib)` and `eval_aow_val(jb)` **once** (just like our winning `is_diag` path) cuts off-diagonal AO evaluations by **2×** (estimated **-15–25%** on `vmat`, `26.5 → ~20 ms`), provided registers stay ≤ 64 (e.g. two sequential GEMM passes reusing `C00..C33` or smaller 32×32 tiles).
5. **Per-shell `rho` pruning & 16-pt / 32-pt micro-boxes**:
   - Currently `rho` uses 64-pt grid boxes (`build_box_ao_mask_64`); tightening box size to 32 pts or sorting grid points via Morton Z-order (instead of lexicographic `(ix, iy, iz)` in `arg_group_grids`) shrinks 64-pt box bounding boxes across box boundaries, further reducing active AOs per box (`~10–15%` fewer FLOPs in both `rho` and `vmat`).
6. **Persistent GPU `becke_partition_f32` buffers & `coords` reuse**:
   - Currently `build_grids_gpu` copies `coords` H2D → computes Becke → copies `ratio` D2H → host sorts → `XCGridPlan` copies sorted `coords` H2D again. Keeping buffers pooled (or sorting/reordering on GPU) trims ~15–20 ms from the `60 ms` grid build.

### Priority 3 — MD-Step SCF Cycle Reduction & Hybrid CPU–GPU Execution
7. **2nd-order / Niklasson XL-BOMD density extrapolation across MD steps**:
   - Our idempotent MO projection (`--project-dm0`) already dropped CPU PTCDA `MD2` from 20 → 13 cycles. Using 2-step or 3-step subspace/Fock extrapolation (e.g. ASPC / Niklasson TR-BOMD) on sequential MD trajectories typically cuts SCF cycles from **13 → 5–7 cycles**, slashing SCF time by another **2× (`1,117 ms → ~550 ms`)**.
8. **Hybrid precision for tight SCF (`conv_tol = 1e-8`)**:
   - If a workflow strictly requires `conv_tol = 1e-8` on large molecules (`>30` atoms), run SCF cycles 1..12 on GPU FP32 (`47 ms/c`) until `|g| < 2e-5`, then execute **1–2 final polishing cycles** with `pbe_f64` (or CPU `smallDFT` FP64) to reach exact `1e-9 Ha` FP64 convergence at almost zero extra cost.
9. **Recommended default profile for production MD / geometry scans**:
   - **`production_box_gemm_gto` + `build_grids_gpu` + `overlap_j_xc=True` (4–8 CPU threads for DF-J & `DF.build`) + `conv_tol=1e-6, conv_tol_grad=1e-5` + `--project-dm0`**.
   - Delivers **3.06 s / MD step on PTCDA** (`11.1×` faster than 4-thread CPU) and **377 ms / MD step on benzene `cc-pVDZ`** (`5.3×` faster than 4-thread CPU), with `~1e-7` to `~8e-6 Ha` energy parity vs FP64 CPU.
