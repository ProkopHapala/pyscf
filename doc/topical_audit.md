---
type: TopicalAudit
title: OpenCL DFT XC Grid and DF J/K
tags: [opencl, dft, xc, gpu]
---

## Summary

GPU offload of the RKS exchange–correlation grid integral (ρ projection → PBE vxc → vmat) and density-fitting Coulomb J is implemented in `pyscf/OpenCL/`, integrated into `pyscf/dft/rks.py` via `mf.backend` and `mf.setup_gpu()`. Profile setup now hoists static grid/DF/GPU-plan work before `mf.kernel()`; only density-dependent XC/J/K work remains per SCF cycle. **Best per-cycle XC path (benzene cc-pVDZ, RTX 3090):** `production_radial_screened_splitk` — screened radial ρ + split-K screened vmat (~8 ms gpu CL vs ~13 ms OTF splitK vs ~25 ms full OTF). **Best for PTCDA (6-31g, RTX 3090):** same profile at ~77 ms gpu CL (vs ~354 ms OTF splitK, ~110 ms screened without splitK). Non-split `production_radial_screened` and `production_otf_radial_vmat_splitk` remain valid. Default general path: `production_otf` (no radial setup). Stage timing: `gpu_timing.py` (wall+`queue.finish()` and `clGetEventProfilingInfo`). PBE on GPU verified vs libxc; max |vxc| ~3e-5 on benzene (f32 ρ). Screened split-K session: `doc/reports/GPU_screened_splitk_2026-07-17.md`. **Setup e2e (PTCDA def2-SVP, 2026-07-29):** screened A0 8.85 → A1 screen/rmax 3.17 → A2 compact-DF prototype 2.09 s — [`doc/reports/2026-07-SCF_setup_breakdown.md`](reports/2026-07-SCF_setup_breakdown.md).

## Implementations

| Location | Status | Notes |
|----------|--------|-------|
| `pyscf/OpenCL/xc_grid.py` — `XCGridPlan`, setup/run API | active | ρ/PBE/vmat; `vmat_mode='radial_precomp'` + `'radial_screened'`; `vmat_grid_splits` split-K for both; `plan.last_timing` |
| `pyscf/OpenCL/gpu_timing.py` — kernel profiling helpers | active | `profile_kernel` (wall+CL events), `profile_call`; requires `PROFILING_ENABLE` queue |
| `pyscf/OpenCL/kernels.cl` — tiled ρ/vmat, pair kernels | active | OTF tiled/pair, quintic Hermite, radial precomp, **split-K vmat + reduce**, **screened radial ρ/vmat + split-K screened vmat**, PBE, reductions |
| `pyscf/OpenCL/pbe.cl` — GPU PBE vxc | active | f32 default; f64 path with D2H for high precision; unpolarized PBE only |
| `pyscf/OpenCL/hermite_spline.py` + `radial_hermite.py` | active | Host radial table build; mapped u-grid, cubic/quintic |
| `pyscf/OpenCL/ao_hermite.py` — GPU Hermite AO setup | active | Optional pre-SCF AO materialization (`ao_proj='hermite_gpu'`) |
| `pyscf/OpenCL/grid_screen.py` — atom tile screening | active | Rcut from Hermite tails; sparse pair atom lists |
| `pyscf/OpenCL/df_jk.py` — RI J/K on GPU | active | Cycle J on device; `df_whiten_f32` + compact unpack **landed**; production still CPU `_cderi` + upload — wire resident B (`doc/reports/2026-07-SCF_setup_breakdown.md`) |
| `pyscf/OpenCL/gpu_profiles.py` | active | profiles + `prepare_df_for_scf` / `with_df_build_threads`; how-to `doc/reports/DF_cderi_setup_and_hygiene.md` |
| `pyscf/gto/moleintor.py` + `lib/gto/fill_nr_3c.c` — compact int3c | experimental | `getints3c_compact` / `GTOnr3c_compact_drv`; Schwarz `q_ij×q_aux`; not in `prepare_df_for_scf` yet |
| `pyscf/df/df.py` — `DF.storage` | active | `'auto'\|'incore'\|'outcore'`; `describe_cderi()`; fail-loud incore |
| `expamples_prokop/profile_df_setup_speedup.py` | active | DF-only staged vs compact+GPU whiten |
| `expamples_prokop/profile_amdahl_budget.py` | active | setup vs cycle vs full-job budget; `--df-storage` default `incore` |
| `expamples_prokop/profile_xc_stages_benzene.py` | active | Per-stage wall vs CL timing; benzene benchmark driver for `doc/reports/GPU_benchmark.md` |
| `expamples_prokop/profile_gpu_amdahl_strict.py` | active | Same-input, additive CPU/GPU full-cycle profile; strict reference for large-molecule Amdahl claims |
| `expamples_prokop/sweep_splitk_tiles.py` | active | `--neighbor` tile/WGS/splits sweep for split-K profile |
| `pyscf/dft/rks.py` — `backend`, `setup_gpu`, `get_veff` | active | Entry point for SCF; backend 3 = CPU/GPU compare |
| CPU reference — `pyscf/dft/numint.py` | active | libxc + CPU `eval_ao`; parity baseline |

## Parity Status

| Pair | Tolerance / result | Test reference |
|------|-------------------|----------------|
| GPU ρ (OTF / precomp) vs CPU `NumInt` | max rel ~1e-5 (f32) | `test_opencl_xc_rho_precomp.py`, `test_opencl_xc_e2e_mols.py` |
| GPU PBE wv vs CPU libxc | max abs ~1e-4–1e-3 on ρ components | `test_opencl_xc_full_gpu_parity.py` |
| GPU vmat vs CPU (given same wv) | max rel ~1e-5 | `test_opencl_xc_vmat_precomp.py` |
| Full path ρ→PBE→vmat vs CPU vxc | max ~3e-5 (benzene cc-pVDZ, f32) | `test_opencl_xc_onthefly.py`, `test_opencl_xc_full_gpu_parity.py` |
| Hybrid OTF ρ + radial vmat vs CPU vxc | max ~3.15e-5 | `profile_xc_stages_benzene.py`, `production_otf_radial_vmat` |
| Split-K OTF ρ + radial vmat vs CPU vxc | max ~3.16e-5 | `profile_xc_stages_benzene.py`, `production_otf_radial_vmat_splitk` |
| Screened radial ρ + split-K screened vmat vs CPU vxc | max ~3.18e-5 (benzene), ~1.64e-3 (PTCDA) | `profile_xc_stages_benzene.py`, `production_radial_screened_splitk` |
| Tile sweep for screened split-K | NPTILE=128/WGS=128/splits=16 (benzene), NPTILE=64/WGS=64/splits=8–16 (PTCDA) | `sweep_screened_splitk.py`, `debug/sweep_screened/*.csv` |
| Quintic OTF ρ vs cubic OTF | shell-dependent; memory-equivalent du | `test_quintic_rho_otf.py` |
| SCF energy convergence | matches CPU at conv_tol 1e-8 | `profile_gpu_scf.py`, `test_opencl_xc_scf.py` |
| Hermite AO vs exact GTO | shell-dependent; see quintic report | `test_opencl_hermite_ao.py`, `hermite_radial_study.py` |
| Compact GPU B vs CPU `L⁻¹G` (PTCDA) | B rel ~8e-5; J rel ~5e-6 vs CPU DF-J | `doc/reports/2026-07-SCF_setup_breakdown.md` §7c; `test_incore.py` compact |
| GPU f32 DF-J SCF (pentacene) | E offset ~8 mHa vs CPU; ‖g‖ plateaus ~1e-3; do not use conv_tol<1e-3 | `plot_gpu_df_scf_convergence.py`; `apply_gpu_df_scf_tolerances` |
| Screen `fast` vs `ref` / `rmax` bbox vs exact | CSR parity + rmax Δ≪Å on PTCDA | `grid_screen.py`, setup task |

## Open Issues

- XC limited to **LDA + GGA PBE** on GPU eval path; other functionals fall back to CPU libxc (`xc_eval='cpu'`)
- **Meta-GGA / hybrid / range-separated** not ported
- Large molecules (nao≈300+): precomp χ can exceed GPU memory; OTF path required
- Tile defaults tuned on **benzene / RTX 3090** — re-validate on other GPUs (`doc/reports/GPU_benchmark_1650.md` for GTX 1650; `sweep_splitk_tiles.py --quick`)
- `WGS_VMAT` optimal value is **profile-specific** (128 for split-K; 256 default for OTF tiled)
- On **GTX 1650**, OTF often beats split-K; local mem 48 KiB blocks `NATILE=4` / large tiles; PTCDA SCF prefers CPU `smallDFT` cache over GPU XC
- `MAX_ITILE` / `MAX_AO_ATOM` compile-time caps — molecules with many atoms per tile need tile reconfig or kernel extension
- K matrix on GPU via DF exists but PBE RKS production profile uses J only
- `generate_pbe_cl.py` must be re-run when updating libxc PBE source
- **DF `storage='auto'`** can silently spill `_cderi` to HDF5 when AO/GPU buffers compete for `max_memory` — always check `describe_cderi()` in large-mol benches (`doc/df_storage_and_benchmark_hygiene.md`)
- **SCF setup e2e (PTCDA screened):** A0 **8.85 s** → A1 **3.17 s** → A2 **2.09 s** — [`doc/reports/2026-07-SCF_setup_breakdown.md`](reports/2026-07-SCF_setup_breakdown.md). **GPU f32 DF-J:** J rel ~5e-6 but E offset ~8 mHa; `conv_tol≥1e-3` required; SCF oscillates if tighter — figure `doc/reports/figures/2026-07-gpu-df-scf-convergence.png`. Production: CPU DF (`with_df.backend=1`).
- Selective OMP bump during `df.build` is only ~5% vs ambient OMP=4 (**unsatisfactory** as sole fix) — `doc/reports/DF_cderi_setup_and_hygiene.md`
- **AO modes:** `ao_mode='cache'` (full χ) or `'stream'` (`stream_grid.c`, no full χ; GGA local OK) via `prepare_smalldft_for_scf`
- **`get_veff` overlap:** GPU XC ∥ CPU DF-J when `overlap_j_xc=True` (`pyscf/dft/rks.py`); NVIDIA OpenCL + host f64 J

---

## CPU smallDFT — grid-parallel XC (nao ≲ 200)

### Summary

CPU fast path for RKS grid XC on small molecules: OpenMP ρ and vmat in `libsmalldft.so`, libcint F-contiguous AO layout, drop-in `pyscf.smallDFT.nr_rks`. Complements the OpenCL GPU path for systems where GPU offload is unavailable or AO is cached on CPU. Python `ThreadPoolExecutor` grid tiles are legacy fallback only.

### Implementations

| Location | Status | Notes |
|----------|--------|-------|
| `pyscf/smallDFT/nr_rks.py` — drop-in `nr_rks` | active | C dispatch when `libsmalldft` built; `GridWorkspace` AO cache |
| `pyscf/lib/smalldft/small_grid.c` — `SMALL_rho_*`, `SMALL_vmat_*` | active | TILE=512, strided BLAS, private vmat + hermi fix |
| `pyscf/smallDFT/rho.py`, `vmat.py` | active | `use_c=True` → ctypes; Python threads deprecated |
| `pyscf/smallDFT/workspace.py` — `GridWorkspace` | active | prealloc ρ/vmat plus raw AO buffer filled directly by libcint |
| `pyscf/smallDFT/patch.py` — `enable()` | experimental | monkey-patch `NumInt.nr_rks` |
| `pyscf/dft/numint.py` — reference CPU | active | parity baseline; OMP in libcint/libdft |
| OpenCL `pyscf/OpenCL/xc_grid.py` | active | GPU analogue; see OpenCL topical section above |

### Parity Status

| Pair | Tolerance / result | Test reference |
|------|-------------------|----------------|
| C ρ_gga vs Python `rho_gga` | ~1e-12 | `expamples_prokop/test_small_dft.py --rho` |
| C vmat_gga vs Python | ~1e-14 | same |
| `smallDFT.nr_rks` vs `numint.nr_rks` (PBE) | vmat ~1e-14 | `expamples_prokop/test_small_dft.py` |
| benzene scaling ρ @8 CPU | 5.94× (sub-task) | `doc/reports/CPU_benchmark.md` |

### Open Issues

- **RI-J / DF J** becomes the largest converged-cycle cost after cached XC is accelerated
- **Tiled rho → libxc → vmat** is not implemented — current GGA path makes two χ passes per `get_veff`
- **vmat scales 3.9×** on 8 CPU (memory-bound GEMM vs ρ 5.9×)
- **Python thread path** — do not extend; C-only policy
- **MGGA / UKS / sparse screening** — not ported; LDA+GGA RKS only

Doc: `/home/prokop/git/pyscf/doc/smallDFT_cpu_path.md` · Benchmarks: `/home/prokop/git/pyscf/doc/reports/CPU_benchmark.md`

---

## Dimer scan XC path benchmarks

### Summary

Inter-fragment distance scans (E_bind vs separation) are the acceptance test for GPU XC paths on non-covalent interactions: each geometry runs full PBE/DF SCF with dm warm-start, comparing CPU libxc to all six OpenCL profiles on the same rigid trajectory. Documented in `/home/prokop/git/pyscf/doc/reports/dimer_scan_benchmarks.md`.

### Implementations

| Location | Status | Notes |
|----------|--------|-------|
| `expamples_prokop/profile_dimer_scan.py` | active | General driver; `--n0` = first atom of fragment 2 |
| `expamples_prokop/dimer_scan_frames.py` | active | Rigid shift from relaxed XYZ + distance grid |
| `expamples_prokop/xc_path_modes.py` | active | SSOT path keys → `gpu_profiles.py` presets |
| `expamples_prokop/plot_scan_ez.py` | active | Primary E(z) plot — all paths on one figure |
| `expamples_prokop/plot_h2o_dimer_scan_energy.py` | active | 4-panel diagnostic + text analysis |
| `expamples_prokop/profile_xc_paths_single.py` | active | Single-point ΔE bar chart only (not scan) |
| `debug/profile_h2o_dimer_scan/` | active | H₂O results (39 pt DFTB grid, Jul 2026) |
| `debug/profile_formic_dimer_scan/` | active | Formic results (rigid shift, n0=5, Jul 2026) |

### Parity Status

| Pair | Tolerance / result | Test reference |
|------|-------------------|----------------|
| gpu_otf / gpu_coalesced / gpu_radial vs CPU E_bind(z) | RMS ≤ 0.005 kcal/mol (H₂O, formic) | `debug/profile_*_dimer_scan/scan_scf_profile.csv` |
| gpu_gto vs CPU E_bind(z) | H₂O outlier ~0.09 kcal/mol RMS; formic OK ~0.002 | same CSVs |
| gpu_full vs CPU E_bind(z) | ~0.015–0.03 kcal/mol RMS (relaxed SCF tol 1e-6) | same CSVs |
| gpu_coalesced multi-frame scan | no MEM_OBJECT_ALLOCATION_FAILURE | requires `release_gpu_between_frames` in scan driver |

### Open Issues

- **gpu_gto** H₂O scan deviation (~0.1 kcal/mol) — investigate; formic within spec
- DFTB reference overlay is not a parity target (qualitative shape only)

---

## FDBM GTO density on uniform Cartesian grid

### Summary

GPU projector for pySCF density matrices onto FDBM AFM real-space cubes (uniform Å lattice). Tiled 8³ Hermite Cartesian AOs + dense DM contraction; multi-ζ shell lists; GPU task build borrowed from DFTB LCAO. Distinct from XC `rho_gga_*` (Becke grids). Report: `doc/reports/GTO_FDBM_grid_projection.md`.

### Implementations

| Location | Status | Notes |
|----------|--------|-------|
| `pyscf/OpenCL/grid_gto.py` — `GTOGridProjector` | experimental | `project_multizeta` / `project_split_zeta`; Hermite tables; Bohr grid_spec |
| `pyscf/OpenCL/gto_grid.cl` | experimental | density + cross + count/fill/compact tasks |
| `pyscf/OpenCL/radial_hermite.py` / `hermite_spline.py` | active | Shared contracted radial tables (also XC) |
| `pyscf/OpenCL/LCAO_grid.cl` + `Grid_dftb.py` | reference | DFTB STO path / spammm import — **not** wired in-fork |
| `pyscf/dft/numint.py` `eval_ao`+`eval_rho` | active | CPU FDBM fallback / parity baseline |
| `expamples_prokop/test_gto_grid_rho.py` | active | H2O / pentacene / PTCDA CLI; `--skip-ref` |

### Parity Status

| Pair | Tolerance / result | Test reference |
|------|-------------------|----------------|
| multizeta / split vs `numint` (H₂O) | max\|Δ\| ~1e-5 | `debug/gto_grid_rho/h2o_rho_compare.png` |
| multizeta vs split | ~1e-6 | same |
| pentacene FDBM box vs `numint` | ∫ρ≈Ne; max\|Δ\|~5e-4 full grid; sample ~1e-5 | `test_gto_grid_rho.py --mol pentacene` |
| wall vs CPU numint (pentacene 5.8M pts) | **~0.10 s vs 17.7 s** (~170×) after GPU boxes | `doc/reports/GTO_FDBM_grid_projection.md` |

### Open Issues

- Not yet hooked into spammm `get_density_from_pyscf` / AFM pipeline
- PTCDA full-grid bench pending
- Persistent buffers + reuse SCF Hermite tables
- Per-shell rcut (atom max rcut over-screens diffuse shells)
