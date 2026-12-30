We develop rigorous scientific software where debuggability, physical consistency, numerical correctness and stability, as well as performance and simplicity are paramount. Follow these principles:

## Core Principles

- **KISS** (Keep It Simple), Simplest solution that works. One-liner > ten-liner.
- **AHA** (Avoid Hasty Abstractions), avoid boilerplate
- **YAGNI** : **Surgical Edits** — Touch only what's needed. No unrelated cleanup. Comment out, don't delete. Ask if ambiguous.
- **DRY** : Inventory existing code before writing new. Generalize rather than duplicate. See `reusable-architecture/SKILL.md`.
- **SoC** (Separation of Concerns), separate module for Compute, plotting, Backend, CLI, GUI. Thin test scripts call general workhorse function from shared modules.
- **SSOT** : Authoritative single source of truth must be defined to avoid ambiguity and confusion
- **TDD** : Define verification before coding. Parity checks vs reference/analytical/physical invariants. Run tests after every change. See `numerical-parity/SKILL.md`, `forcefield-validation/SKILL.md`.
- **Testing** : Tests in `tests/`, reference data in `tests/ref_data/` (git-tracked), debug output in `debug/<script_name>/` (gitignored). See `running-tests/SKILL.md`.
- **Fail Fast** : No silent fallbacks (try-catch). Crashes with stack traces > masked bugs. Look for root cause, not symptoms. See `visual-debugging/SKILL.md`, `gpu-debugging/SKILL.md`.
- **Performance** : preallocate, minimize python orchestration; to C/C++/OpenCL kernels. Data-oriented-desing: Flat arrays, cache-aware, usel local memory in OpenCL. See `port-to-opencl/SKILL.md`, `python-performance/SKILL.md`.
- Compact code, unlimited line lengh (function call must be one line).  Short names for math symbols (`E_tot`, `T_ij`).
- **Never pipe long job output** (grep/tail/head/pipe) — user sees empty screen and kills it. Always show full stdout.

## Running repo version (not pip-installed)

- **Never use anything from the pip-installed pyscf** (`~/.local/lib/python3.10/site-packages/pyscf/`, v2.11.0, older than this repo): no `.so`, no headers, no fallback. `pyscf/__init__.py` drops it from the package path, so a missing library fails loudly.
- Run repo code with: `PYTHONPATH=/home/prokop/git/pyscf python3 script.py`
- Build all C libraries from this repo (output `pyscf/lib/*.so` + `pyscf/lib/deps/`, gitignored; first configure downloads libcint, libxc, xcfun). Rerun the 2nd command after editing any `.c`:
  - `cmake -S pyscf/lib -B pyscf/lib/build -DBUILD_MARCH_NATIVE=ON -DBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so`
  - `cmake --build pyscf/lib/build -j8`
- Control threads: `OMP_NUM_THREADS=1` (or 4). Or in code: `lib.num_threads(n)`
- Verify which pyscf: `python3 -c "import pyscf; print(pyscf.__file__)"`

## Our examples and docs

- Custom examples/tests go in `expamples_prokop/` (not `examples/` which is upstream)
- Notes and profiling results go in `doc/`
- **GPU status, settings, open issues, plans:** `doc/reports/2026-12-24-GPU-hybrids-status.md` · shadow dynamics (one SCF step per geometry, prototype `expamples_prokop/shadow_relax.py`) `doc/tasks/Shadow_dynamics.md`
- **GPU path cookbook:** `doc/opencl_gpu_paths_cookbook.md` · profiles `pyscf/OpenCL/gpu_profiles.py`
- **GPU benchmarks / lessons:** `doc/reports/GPU_benchmark.md` · `doc/reports/GPU_optimixation_experience.md`
- **Best per-cycle GPU XC (2026-12):** `production_box_gemm_gto` — spatial-box compact-AO GEMM + direct GTO `native_exp2` (PTCDA XC ~47 ms, 11.6× vs old best; SCF thresholds come from `BOX_SCF_KW`: `conv_tol_grad=5e-5`, `conv_tol=1e-5`; tighter only chases FP32 noise, except long NVE: `conv_tol_grad=1e-5`); report `doc/reports/2026-12-12-GTX1650-XC-MD-optimization-report.md`; stage driver `expamples_prokop/profile_xc_stages_benzene.py`. Review, fixes and later speedups: `doc/reports/2026-12-23-box-gemm-review.md`; parity `tests/test_box_gemm_parity.py`; A/B timing `expamples_prokop/bench_xc_ab.py`, whole MD step `expamples_prokop/bench_md_steps.py`, NVE run with energy drift `expamples_prokop/bench_md_nve.py`. Use `mf.as_scanner()` / `mf.nuc_grad_method().as_scanner()` for MD and optimization: only scanners extrapolate the initial density (`mf.dm_extrapolation`, `pyscf/scf/dm_extrapolate.py`). Forces: `mf.nuc_grad_method().kernel()` runs XC and J on the GPU (`pyscf/OpenCL/j_engine.py`; small molecules use a screened CPU J force). These profiles use `df_build_mode='j_auto'`: large molecules compute J directly on the GPU without storing int3c2e (`j_direct`, `DirectJ` in `j_engine.py`), small ones keep raw int3c2e in RAM (`j_only`), and build DF + GPU grids inside `apply_gpu_profile`. PBE0 (any a*HF + (1-a)*PBE_X + PBE_C) runs on the GPU incl. exact exchange (`pyscf/OpenCL/df_k.py`, `with_df.k_backend=2`, J on the CPU in parallel; tests `tests/test_df_k_gpu.py`, timing `expamples_prokop/bench_pbe0_ribbon.py`). The wB97 family (wB97, wB97X, -D, -D3, -V) runs on the GPU in FP64 (`pyscf/OpenCL/wb97.cl`, tests `tests/test_wb97_gpu.py`). Other functionals need explicit `xc_eval='cpu'` (B3LYP and range-separated GGA hybrids such as HSE06, CAM-B3LYP then still get GPU K; range-separated ones fit the combined operator in one tensor, `df_k.py:RSHExchangeDF`). Meta-GGAs and VV10 (wB97M-V, B97M-V, TPSS, r2SCAN) run on the GPU with `production_box_gemm_gto` and `xc_eval='cpu'` (only libxc stays on the CPU; `pyscf/OpenCL/vv10.py`, tests `tests/test_mgga_vv10_gpu.py`, notes `doc/reports/2026-12-24-wB97M-V-GPU.md`; set `mf.nlcgrids.level = 1` before the profile: 2-3x faster SCF, same barriers to 0.05 meV). K forces of large enough molecules run on the GPU (`pyscf/OpenCL/k_force.py`, `get_k_force(engine='auto')`, tests `tests/test_k_force_gpu.py`). Large hybrids (about 5+ rings): `apply_gpu_profile(..., k_backend=3)` computes K and its force seminumerically without a tensor (`pyscf/OpenCL/cosx.py`, tests `tests/test_cosx_gpu.py`, notes `doc/reports/2026-12-24-COSX-GPU.md`; NVE of benzene as good as DF over 44 fs). wB97M-V and other meta-GGAs: add `xc_coarse_level=0` (XC on a coarse grid + fine grid correction, `pyscf/OpenCL/two_grid.py`, ~2.5x faster SCF, no gain for MD of small molecules; tests `tests/test_two_grid_xc.py`, notes `doc/reports/2026-12-24-two-grid-XC.md`). Open shell: the same profiles accept `dft.UKS` (`pbe_pol.cl`, `XCGridPlan.nr_uks_hermite_onthefly`, tests `tests/test_uks_gpu.py`). Older best (benzene-tuned): `production_otf_radial_vmat_splitk` (~12 ms benzene)
- **Orbital update instead of diagonalization in scanners:** `mf.orbital_update` (`pyscf/scf/orbital_update.py`), 1 in the box profiles, 2 for MD and relaxation (empty orbitals approximate) · plan `doc/tasks/MD_step_plan.md`
- **Relaxation with ~1 SCF cycle per geometry:** `pyscf/scf/shadow.py:ShadowScanner(mf)` instead of `mf.nuc_grad_method().as_scanner()`; **MD with 1 cycle per step:** `ShadowMD(mf)` in the same file, e.g. `md.NVE(ShadowMD(mf), dt=20, steps=1000)`; no `xc_coarse_level`; notes `doc/tasks/Shadow_dynamics.md`
- **Faster K of COSX for relaxation:** `mf.with_df.cosx_carry = 0.05` before the profile (`k_backend=3`): coarse grid + correction of an earlier geometry, kept longer while the forces are large (`ShadowScanner`)
- **Time budget of an MD step** (wall/GPU/copy/host per stage, tool for each part): `doc/reports/2026-12-24-MD-step-budget.md` · profiler `expamples_prokop/profile_md_step.py benzene|PTCDA`. The box kernels need `libsmalldft.so` (`lib/smalldft/box_plan.c`)
- **2-level uniform-grid GPW + GTH PP on GPU (PBE, B3LYP, wB97X, wB97X-V, PBE0):** `apply_gpu_profile(mf, 'gpw', h=0.18, vacuum=3.5)` (`pyscf/OpenCL/gpw.py`, `gpw_grid.py`, `gpw_proj.py`, `gpw_ref.py`; use `basis='gth-dzvp-molopt-sr', pseudo='gth-pbe'`; supports `as_scanner()`, `ShadowScanner`, `ShadowMD`; PTCDA PBE shadow MD 335-423 ms vs 662 ms AE); design `doc/tasks/Uniform_grid_GPW_GPU.md`, report `doc/reports/2026-12-30-GPW-GPU-report.md`, tests `tests/test_gth_pp_grad.py`, `tests/test_gpw_grid_gpu.py`, `tests/test_gpw_proj_gpu.py`, `tests/test_gpw_gpu.py`
- **CPU smallDFT path:** `doc/smallDFT_cpu_path.md` · experience `doc/reports/CPU_optimixation_experience.md` · benchmarks `doc/reports/CPU_benchmark.md`
- Profiling scripts: `expamples_prokop/profile_dft.py` (CPU baseline), `expamples_prokop/profile_scf_cycle.py` (one SCF cycle, init vs cycle), `expamples_prokop/profile_xc_stages_benzene.py` (XC stage wall+CL), `expamples_prokop/sweep_splitk_tiles.py` (`--neighbor` tile tune), `expamples_prokop/test_small_dft.py` (parity + ρ/vmat scaling)
- **Dimer scan benchmarks:** `doc/reports/dimer_scan_benchmarks.md` · driver `expamples_prokop/profile_dimer_scan.py` (`--n0` = first atom of fragment 2)

## CPU smallDFT (grid-parallel XC)

- Entry: `pyscf.smallDFT.nr_rks` (drop-in for `numint.nr_rks`) or `pyscf.smallDFT.patch.enable()`
- C kernels: `pyscf/lib/smalldft/small_grid.c` — build with `pyscf/lib/smalldft/build.sh`
- AO cache: `GridWorkspace.eval_ao()` once per geometry; reuse χ across SCF cycles
- Threading: `lib.num_threads(N)` for grid OpenMP + libcint; **`OPENBLAS_NUM_THREADS=1`** (avoid nested OMP + threaded BLAS)
- Layout: keep libcint F-contiguous `(ngrids, nao)`; inner C loops stride-1 over grid `g`
- Profiling: use real `mf.kernel()` in `profile_scf_cycle.py` (not `--manual`); patch **`RHF.get_jk`** for J timing (RKS inherits RHF, not `SCF.get_jk` alone)

## DFT execution path (for profiling/debugging)

- Entry: `mf.kernel()` → `pyscf/scf/hf.py:kernel()` (SCF loop at line 170)
- DFT-specific: `pyscf/dft/rks.py:get_veff()` (line 37) → calls `NumInt.nr_rks()` + `get_j()`
- XC integration: `pyscf/dft/numint.py:nr_rks()` (line 1074) → `block_loop()` (line 2887) → `eval_ao()` → `eval_xc_eff()`; **smallDFT** replaces ρ/vmat with OpenMP grid tiles when `libsmalldft` is built
- Grid build: `pyscf/dft/gen_grid.py:Grids.build()` (line 647)
- Built-in timing: `logger.timer(rec, msg, cpu0, wall0)` in `pyscf/lib/logger.py:167`. Enable with `mol.verbose = 5`
- GPU XC stage timing: `plan.nr_rks_hermite_onthefly(dm, profile=True)` → `plan.last_timing` (`gpu_timing.py`; requires `PROFILING_ENABLE` queue)
- cProfile: `python3 -m cProfile -s tottime -o /tmp/prof.out script.py`

## Repo navigation

- SCF core: `pyscf/scf/hf.py` (2563 lines, `kernel`, `get_jk`, `get_veff`, `SCF` class)
- DFT: `pyscf/dft/rks.py` (RKS class, `get_veff`), `pyscf/dft/numint.py` (XC integration), `pyscf/dft/gen_grid.py` (grids)
- Examples: `examples/scf/`, `examples/dft/` (upstream, don't modify)
- Tests: `pyscf/scf/test/`, `pyscf/dft/test/`


