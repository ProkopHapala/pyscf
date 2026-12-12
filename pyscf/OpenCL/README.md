# pyscf/OpenCL

OpenCL GPU backend for DFT grid XC (ρ, PBE vxc, vmat) and density-fitting J/K. Integrated via `mf.backend=2` and `mf.setup_gpu()` in `pyscf/dft/rks.py`.

- **xc_grid.py** — `XCGridPlan` orchestrator: OTF and precomputed ρ/vmat paths, GPU PBE, stage timing (`last_timing`), hybrid `vmat_mode`
- **gpu_timing.py** — accurate GPU profiling: `queue.finish()` wall times + `clGetEventProfilingInfo` kernel events
- **gpu_profiles.py** — named production presets plus `prepare_df_for_scf` / `assert_df_incore` / `with_df_build_threads`; `df_storage='incore'` for deterministic benches (`doc/df_storage_and_benchmark_hygiene.md`, report `doc/reports/DF_cderi_setup_and_hygiene.md`)
- **rks.get_veff** — GPU XC (NVIDIA OpenCL) can overlap CPU f64 DF-J when `mf.overlap_j_xc=True` (default for `production_otf`-style CPU DF); 2026-12: persistent `_J_OVERLAP_POOL` thread + FP64 Kahan-free tile-sum fix for FP32 reduction ULP error
- **box_gemm.py** / **box_gemm.cl** — **current best XC path (2026-12)**: spatial-box compact-AO register-tiled GEMM; `rho_gga_box_gemm` / `vmat_gga_box_gemm` (Hermite species, L1-resident) and `*_box_gemm_gto` (direct contracted GTO with `native_exp2`, no radial tables, most accurate); `becke_partition_f32` GPU Becke grid weights. Profiles `production_box_gemm` / `production_box_gemm_gto[_exact]` — PTCDA XC 550→47 ms vs screened split-K, 100% Turing occupancy, 0 spills. Report `doc/reports/2026-12-12-GTX1650-XC-MD-optimization-report.md`
- **kernels.cl** — tiled/pair ρ and vmat kernels, radial precomp gather, **split-K vmat + reduce**, quintic Hermite, PBE wv, reductions
- **pbe.cl** — generated PBE vxc (from libxc via `generate_pbe_cl.py`)
- **ao_hermite.py** — GPU Hermite AO evaluator; `build_radial_on_grid_gpu` for hybrid/radial vmat
- **hermite_spline.py** / **radial_hermite.py** — host radial table build; cubic/quintic, memory-equivalent `du`
- **tile_config.py** — compile-time `NPTILE`, `NATILE`, `WGS_VMAT`; env overrides; **split-K profile may recompile with different WGS** (`_ensure_splitk_tile_config`)
- **df_jk.py** — RI density-fitting J/K on GPU; `build_mode=full|compact_gpu`; `GPU_DF_*` accuracy constants; `apply_gpu_df_scf_tolerances()` auto-raises conv_tol when f32 DF-J active
- **grid_screen.py** — atom-tile screening from Hermite radial tails
- **grid_gto.py** / **gto_grid.cl** — FDBM uniform-grid GTO ρ (tiled Hermite, multi-ζ + split-ζ, GPU box build); report `doc/reports/GTO_FDBM_grid_projection.md`; test `expamples_prokop/test_gto_grid_rho.py`
- **LCAO_grid.cl** / **Grid_dftb.py** — DFTB STO projector reference (spammm `OpenCLBase`; not production in-fork)
- **buffers.py** — shared OpenCL buffer helpers
- **__init__.py** — device init, `PROFILING_ENABLE` queue, kernel program cache

Cookbook: `/home/prokop/git/pyscf/doc/opencl_gpu_paths_cookbook.md`  
FDBM ρ: `/home/prokop/git/pyscf/doc/reports/GTO_FDBM_grid_projection.md`  
Benchmarks: `/home/prokop/git/pyscf/doc/reports/GPU_benchmark.md` · Full-cycle Amdahl: `/home/prokop/git/pyscf/doc/reports/acceptance_2026-07-11.md` · Experience: `/home/prokop/git/pyscf/doc/reports/GPU_optimixation_experience.md`

**Profiling:** queue must use `PROFILING_ENABLE`; stage times in `plan.last_timing` when `profile=True`. See `gpu_timing.py`.

**Tile tuning:** `expamples_prokop/sweep_splitk_tiles.py --neighbor` (1-neighborhood coordinate descent); legacy `sweep_opencl_tiles.py` for brute-force exploration.
