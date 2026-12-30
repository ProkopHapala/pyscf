# OpenCL GPU/CPU execution paths — cookbook

**Purpose:** map every sub-step knob, which combinations are valid, which paths work well together, and named **profiles** for production use.

**Python profiles:** `pyscf/OpenCL/gpu_profiles.py` — `GPU_PROFILES`, `apply_gpu_profile(mf, name)`.

**Long-form benchmarks:** `doc/reports/rho_vmat_vxc_GPU_optimization.report.md` (Parts 6–10).

---

## 1. SCF integration overview

```
mf.kernel()
  └─ get_veff()  [per SCF cycle]
       ├─ get_j()     ← DF Coulomb (J); PBE has no K
       └─ nr_rks_*()  ← XC: ρ → PBE/libxc → vmat
```

Two independent backend switches:

| Switch | Attribute | Values | Meaning |
|--------|-----------|--------|---------|
| XC backend | `mf.backend` | `1` CPU, `2` GPU, `3` both (compare) | ρ/vmat/XC path |
| DF J backend | `mf.with_df.backend` | `1` CPU, `2` GPU, `3` both | RI Coulomb GEMM |

Setup (once, before SCF):

```python
from pyscf import gto, dft
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, list_profiles

mol = gto.M(atom='...', basis='cc-pVDZ')
mf = dft.RKS(mol, xc='PBE').density_fit()
apply_gpu_profile(mf, 'production_otf')   # prepares grids, DF tensor, GPU XC state before mf.kernel()
mf.kernel()
```

Or shorthand:

```python
mf = dft.RKS(mol, xc='PBE').density_fit()
mf.backend = 2
mf.setup_gpu(profile='production_otf')
mf.kernel()
```

`setup=True` performs only geometry/basis/grid-invariant work: grid build, DF
three-center tensor build, GPU XC tables/buffers, and (for GPU DF) the resident
DF-J plan. These are once per geometry/setup, never once per SCF cycle. The
cycle still recomputes density-dependent rho, PBE, vmat, and J/K.

**DF storage (benchmark hygiene):** default PySCF may spill `_cderi` to HDF5 when
RAM is tight (`storage='auto'`). For deterministic timings set
`mf.with_df.storage='incore'` or `apply_gpu_profile(..., df_storage='incore',
require_df_incore=True)`. Full note: `doc/df_storage_and_benchmark_hygiene.md`.

**CPU DF-J ∥ GPU XC overlap:** for `backend==2` and CPU DF (`with_df.backend==1`),
pure DFT, `get_veff` runs NVIDIA OpenCL XC on the main thread and f64 DF-J on a
worker thread concurrently (`mf.overlap_j_xc=True` by default). Wall ≈
`max(t_XC, t_J)`. Disable with `mf.overlap_j_xc=False`. Global and range-separated hybrids with GPU K (`with_df.k_backend==2`, default of
the `production_box_gemm*` profiles, `OpenCL/df_k.py`) overlap J with XC + K. Not used for NLC
or GPU DF (`fast_full_gpu`).

---

## 2. Sub-step variant table

Each row is one **independent knob**. In principle any combination is *attempted*; rows marked **⚠** have constraints.

### 2.1 XC path (ρ + vmat)

| Variant | `xc_path` / entry | AO on GPU at setup? | Per-cycle ρ | Per-cycle vmat | Memory (GGA, benzene cc-pVDZ grid 3) |
|---------|-------------------|---------------------|-------------|----------------|--------------------------------------|
| **Hermite OTF** | `onthefly` | No (tables ~0.2 MB) | `rho_gga_pair` (Hermite in kernel) | `vmat_gga_pair` | negligible |
| **Precomp row-major** | `precomputed`, `fused='tiled'` | Yes χ[**iG**, iAO] | `rho_gga_precomp_pair` | `vmat_gga_precomp_pair` | ~262 MB χ |
| **Precomp coalesced** | `precomputed`, `fused='coalesced'` | Yes χ[**iAO**, iG] | `rho_gga_precomp_coalesced_pair` | `vmat_gga_precomp_coalesced_pair` | ~262 MB χ |
| **Precomp radial** | `precomputed`, `fused='radial_precomp'` | R,dR only (~62 MB) | `rho_gga_radial_precomp_pair` | `vmat_gga_precomp_coalesced_pair` † | ~62 MB + χ for vmat |
| **Precomp blocked (legacy)** | `precomputed`, `fused=False` | Yes | blocked host loops | blocked | same χ as tiled |

† Radial path: ρ uses R,dR; vmat still gathers from Hermite χ (built at setup via `ao_proj`).

### 2.2 AO setup (precomputed path only)

| `ao_proj` | How χ is filled | Accuracy vs CPU GTO | Setup cost |
|-----------|-----------------|---------------------|------------|
| `'auto'` | Hermite GPU if lmax≤3, else CPU `eval_ao` | ~1e-4 rel on ∇ρ; vxc ~3e-6 | fast GPU |
| `'hermite_gpu'` | `eval_ao_hermite_cart_deriv1_tiled` + c2s | same as auto Hermite | fast GPU |
| `'cpu'` | PySCF `eval_ao` on host, upload | best (~2.6e-6 vxc) | slow (CPU bound) |

**⚠** OTF path ignores `ao_proj` and `fused` — no χ upload.

### 2.3 XC functional evaluation (PBE wv)

| `xc_eval` | Where PBE runs | ρ/wv device residency |
|-----------|----------------|----------------------|
| `'gpu'` | OpenCL `pbe.cl` (f32 default) | stays on GPU |
| `'cpu'` | libxc on host | ρ D2H, wv H2D each cycle |

| `gpu_xc` | Precision (when `xc_eval='gpu'`) |
|----------|----------------------------------|
| `'auto'` / `'pbe_f32'` | float32 PBE (production) |
| `'pbe_f64'` | float64 PBE (slower, tighter wv) |

**⚠** GPU PBE path: PBE and its global hybrids (PBE0) only. Everything else, incl. meta-GGA and VV10 (wB97M-V): `production_box_gemm_gto` with `xc_eval='cpu'` (density, Vxc, K, VV10 on the GPU, libxc on the CPU), see `reports/2026-12-24-wB97M-V-GPU.md`.

### 2.4 DF Coulomb (J)

| `mf.with_df.backend` | Implementation | Typical benzene (per `get_j`) |
|----------------------|----------------|-------------------------------|
| `1` | CPU `df_jk` GEMM | ~32 ms |
| `2` | GPU `df_jk` OpenCL | ~2 ms |
| `3` | both + compare | debug only |

PBE RKS uses **J only** (K not needed for closed-shell).

### 2.5 Tile / launch config (all GPU kernels)

| Env / module | Effect |
|--------------|--------|
| `OPENCL_NPTILE`, `OPENCL_NATILE`, `OPENCL_WGS_VMAT` | grid/atom tile sizes in kernels |
| `pyscf/OpenCL/tile_config.py` | defaults and sweeps |
| `vmat_grid_splits` (`setup_kw`) | **split-K only** — grid shards for `vmat_gga_radial_precomp_pair_splitk` + `reduce_split_vmat` |

Not a separate “path” — applies on top of any variant above.

**Tile tuning (split-K):** prefer `expamples_prokop/sweep_splitk_tiles.py --neighbor` (1-neighborhood coordinate descent on power-of-2 lattice). Legacy brute-force: `sweep_opencl_tiles.py`. See `doc/reports/GPU_optimixation_experience.md` § sweep methodology.

**Profile-specific WGS:** `production_otf_radial_vmat_splitk` recompiles with `WGS_VMAT=128` via `_ensure_splitk_tile_config()` — do not set global `OPENCL_WGS_VMAT=128` (regresses OTF tiled vmat).

---

## 3. Compatibility matrix

**Legend:** ✓ arbitrary OK · **→** recommended together · **⚠** invalid or wasteful

|  | Hermite OTF | coalesced | radial | tiled (legacy) |
|--|-------------|-----------|--------|----------------|
| `ao_proj` none / N/A | ✓ | **⚠** need ao_proj | **⚠** need hermite_gpu | **⚠** need ao_proj |
| `ao_proj='cpu'` | **⚠** ignored | ✓ (small mol) | **⚠** wasteful | ✓ |
| `ao_proj='hermite_gpu'` | **⚠** ignored | ✓ **→** | ✓ **→** | ✓ |
| `xc_eval='gpu'` | ✓ **→** | ✓ **→** | ✓ **→** | ✓ |
| `xc_eval='cpu'` | ✓ (debug) | ✓ (debug) | ✓ (debug) | ✓ |
| `df_backend=2` (GPU J) | ✓ | ✓ | ✓ | ✓ |
| LDA functional | ✓ | **⚠** coalesced/radial N/I | **⚠** | tiled OK |
| Meta-GGA / non-PBE hybrid (exception: `box_gemm_gto` + `xc_eval='cpu'`, see reports/2026-12-24-wB97M-V-GPU.md) | CPU XC only | CPU XC only | CPU XC only | CPU XC only |

### Synergy rules (reasonable paths)

1. **Full GPU XC chain:** if ρ is on GPU, use `xc_eval='gpu'` so wv stays on device; vmat kernels expect GPU buffers.
2. **OTF:** no χ precomputation; best for **medium/large** systems where χ would exceed GPU RAM or setup dominates.
3. **Coalesced + Hermite AO:** χ[**iAO**, iG] matches vmat gather; prefer over row-major `tiled`.
4. **Radial:** low memory ρ; pair with `ao_proj='hermite_gpu'` for vmat χ at setup.
5. **Exact GTO χ:** `ao_proj='cpu'` only for **small** molecules (setup ∝ nao×ngrids on CPU).
6. **GPU DF J + tight `conv_tol` / `conv_tol_grad`:** **fails** — f32 DF offset ~8 mHa; ‖g‖ plateaus ~1e-3. Use `fast_full_gpu` (`conv_tol=conv_tol_grad=1e-3`) or **CPU DF** (`with_df.backend=1`). See `doc/reports/2026-07-SCF_setup_breakdown.md` §7c.

---

## 4. Named profiles (`GPU_PROFILES`)

| Profile | XC path | fused | ao_proj | xc_eval | DF J | conv_tol | conv_tol_grad | Typical vxc err | Energy / SCF |
|---------|---------|-------|---------|---------|------|----------|---------------|-----------------|--------------|
| `cpu_reference` | — | — | — | CPU | CPU | 1e-8 | 1e-5 | 0 (ref) | reference |
| **`production_box_gemm_gto`** | box_gemm | — | direct GTO | gpu | CPU | **1e-6** | 1e-5 | ~1.8e-6–6.9e-5 | **current best** — direct contracted GTO `native_exp2`, no radial tables; PTCDA XC ~47 ms (11.6× vs split-K), SCF \|dE\| 3.5e-7–8.2e-6 Ha; 2026-12 report |
| **`production_box_gemm`** | box_gemm | — | Hermite species | gpu | CPU | **1e-6** | 1e-5 | ~1e-4-class | marginally faster per cycle than `_gto` but less accurate in SCF energy; L1-resident species-deduplicated Hermite |
| `production_box_gemm_gto_exact` | box_gemm | — | direct GTO IEEE exp2 | gpu | CPU | **1e-6** | 1e-5 | ~1e-4 (slower) | debug/reference — IEEE `exp2` instead of `native_exp2`; parity identical to 3 digits |
| `debug_compare` | OTF | — | — | gpu | both | 1e-8 | 1e-5 | ~3e-6 | debug, max_cycle=5 |
| `debug_xc_libxc` | precomp | coalesced | auto | **cpu** | CPU | 1e-8 | 1e-5 | ~3e-6 | converges |
| **`production_otf`** | OTF | — | — | gpu | CPU | 1e-8 | 1e-5 | ~3e-5 | default OTF (ρ+vmat Hermite) |
| **`production_otf_radial_vmat`** | OTF | — | — | gpu | CPU | 1e-8 | 1e-5 | ~3e-5 | OTF ρ + radial vmat (~21 ms benzene) |
| **`production_otf_radial_vmat_splitk`** | OTF | — | — | gpu | CPU | 1e-8 | 1e-5 | ~3e-5 | split-K radial vmat (~14 ms benzene) |
| **`production_radial_screened`** | OTF | — | — | gpu | CPU | 1e-8 | 1e-5 | ~3e-5 | screened radial ρ+vmat (~16 ms benzene, ~94 ms PTCDA) |
| **`production_radial_screened_splitk`** | OTF | — | — | gpu | CPU | 1e-8 | 1e-5 | ~3e-5 | **fastest per-cycle** — split-K screened vmat (~8 ms benzene, ~77 ms PTCDA) |
| `production_otf_quintic` | OTF | — | — | gpu | CPU | 1e-8 | 1e-5 | ~3e-5 | quintic spline; half setup table |
| `production_coalesced` | precomp | coalesced | auto | gpu | CPU | 1e-8 | 1e-5 | ~3e-6 | small/fixed geom |
| `production_radial` | precomp | radial | hermite_gpu | gpu | CPU | 1e-8 | 1e-5 | ~3e-6 | low χ memory |
| `production_gto_exact` | precomp | coalesced | **cpu** | gpu | CPU | 1e-8 | 1e-5 | ~2.6e-6 | small mols only |
| **`fast_full_gpu`** | OTF | — | — | gpu | **GPU** | **1e-3** | **1e-3** | ~8e-6/veff | ~8 mHa offset vs CPU DF; not for tight energy |
| `legacy_tiled_rowmajor` | precomp | tiled | auto | gpu | CPU | 1e-8 | 1e-5 | ~3e-6 | use coalesced instead |

**Default:** `production_otf` (general). **Fastest XC per cycle (2026-12, GTX 1650 verified):** `production_box_gemm_gto` — spatial-box compact-AO GEMM, ~2.5 ms benzene / ~47 ms PTCDA; see `doc/reports/2026-12-12-GTX1650-XC-MD-optimization-report.md`. Note: FP32 noise floor ⇒ use `conv_tol=1e-6` (not 1e-8) for GPU XC production runs on large molecules. Former best: `production_radial_screened_splitk` — `doc/reports/GPU_screened_splitk_2026-07-17.md`.

### Hybrid OTF ρ + radial vmat

```python
apply_gpu_profile(mf, 'production_otf_radial_vmat')
# equivalent manual:
mf.setup_gpu(xc_path='onthefly', xc_eval='gpu', vmat_mode='radial_precomp')
```

- ρ: `rho_gga_tiled` (OTF Hermite, same as `production_otf`)
- vmat: `vmat_gga_radial_precomp_pair` (`R,dR` gathered at setup via `build_radial_on_grid_gpu`)
- Requires GGA; radial metadata buffers must stay alive in `plan.otf` (see topical audit)

### Split-K OTF ρ + radial vmat (production small-molecule default)

```python
apply_gpu_profile(mf, 'production_otf_radial_vmat_splitk')
# equivalent manual:
mf.setup_gpu(xc_path='onthefly', xc_eval='gpu', vmat_mode='radial_precomp', vmat_grid_splits=64)
```

- ρ: `rho_gga_tiled` (unchanged)
- vmat: `vmat_gga_radial_precomp_pair_splitk` → partial vmat per grid shard → `reduce_split_vmat`
- `apply_gpu_profile` triggers `WGS_VMAT=128` recompile for this profile only (`_ensure_splitk_tile_config`)
- Tune: `sweep_splitk_tiles.py --neighbor --seed 64,2,128,64`

### Accuracy notes (benzene cc-pVDZ, grid level 3, PBE, DF)

| Quantity | `production_otf` / coalesced / radial | `fast_full_gpu` |
|----------|---------------------------------------|-----------------|
| Single-shot ‖vxc_gpu − vxc_cpu‖∞ | ~2.6–3.3×10⁻⁶ | ~8×10⁻⁶ |
| SCF energy vs `cpu_reference` | ~10⁻⁶ Ha when converged | ~7×10⁻⁵ Ha |
| SCF convergence @ default tol | yes | yes @ relaxed tol |
| SCF @ conv_tol=1e-8 + GPU J | yes (CPU J) | **no** — use CPU DF or conv_tol≥1e-3 |

---

## 5. Decision flowchart

```mermaid
flowchart TD
    A[Start: RKS + DF + PBE] --> B{Molecule size / chi RAM?}
    B -->|large or unknown| C[production_otf]
    B -->|small, fixed geometry| D{Need exact GTO chi?}
    D -->|yes| E[production_gto_exact]
    D -->|no| F{chi fits in GPU RAM?}
    F -->|yes, want fastest precomp rho| G[production_coalesced]
    F -->|tight on RAM| H[production_radial]
    C --> I{Optimize veff XC speed?}
    G --> I
    H --> I
    I -->|yes, max veff XC speed (2026-12 best)| M2[production_box_gemm_gto]
    I -->|yes, radial-table fallback| M[production_radial_screened_splitk]
    I -->|yes, no screening (small mol)| N[production_otf_radial_vmat_splitk]
    I -->|yes, same accuracy| L[production_otf_radial_vmat]
    I -->|yes, relaxed SCF tol OK| J[fast_full_gpu]
    I -->|no| K[keep CPU DF J + default tol]
```

---

## 6. Manual configuration (without profiles)

```python
# Production OTF (equivalent to profile)
mf = dft.RKS(mol, xc='PBE').density_fit()
mf.backend = 2
mf.with_df.backend = 1
mf.conv_tol, mf.conv_tol_grad = 1e-8, 1e-5
mf.setup_gpu(xc_path='onthefly', xc_eval='gpu', gpu_xc='auto')
mf.kernel()

# Precomp coalesced
mf.setup_gpu(xc_path='precomputed', fused='coalesced', ao_proj='auto', xc_eval='gpu')

# Hybrid OTF rho + radial vmat
mf.setup_gpu(xc_path='onthefly', xc_eval='gpu', vmat_mode='radial_precomp')

# Split-K radial vmat (fastest per-cycle XC on benzene)
mf.setup_gpu(xc_path='onthefly', xc_eval='gpu', vmat_mode='radial_precomp', vmat_grid_splits=64)

# Full GPU with relaxed SCF
mf.with_df.backend = 2
mf.conv_tol, mf.conv_tol_grad = 1e-3, 1e-3  # GPU DF floor; auto-raised if tighter
mf.setup_gpu(profile='fast_full_gpu')
```

### Stage timing

Per-stage wall + OpenCL event times (`plan.last_timing`):

```python
plan = mf._xc_gpu_plan
_, _, vxc = plan.nr_rks_hermite_onthefly(dm, profile=True)
print(plan.last_timing)  # gpu_rho, gpu_rho_cl, gpu_vmat, gpu_vmat_cl, gpu_total_cl, ...
```

Benzene benchmark table: `expamples_prokop/profile_xc_stages_benzene.py` → `doc/reports/GPU_benchmark.md`.

SCF-accumulated timers (coarser):

```python
mf._gpu_profile = True
mf.kernel()
print(mf._gpu_timing_acc)  # rho, xc, vmat, sync per get_veff
```

**Profiling rules:** queue must use `PROFILING_ENABLE`; always `queue.finish()` before wall clock; use `gpu_*_cl` keys for true kernel time. cProfile under-reports GPU work.

---

## 7. Test / benchmark scripts

| Script | What it exercises |
|--------|-------------------|
| `expamples_prokop/test_opencl_xc_full_gpu_parity.py` | Step-wise ρ, wv, vmat parity |
| `expamples_prokop/test_opencl_xc_e2e_mols.py` | Speed + accuracy, arbitrary XYZ |
| `expamples_prokop/test_opencl_xc_cpu_threads.py` | CPU thread scaling vs GPU |
| `expamples_prokop/profile_gpu_scf.py` | Full converged SCF, cProfile + timers |
| `expamples_prokop/profile_gpu_amdahl_strict.py` | Same-input, non-overlapping CPU/GPU cycle decomposition; validates manual `veff` |
| `expamples_prokop/profile_xc_stages_benzene.py` | Per-stage wall vs CL timing; hybrid path comparison |
| `expamples_prokop/test_quintic_rho_otf.py` | Quintic vs cubic OTF ρ parity |

```bash
PYTHONPATH=/home/prokop/git/pyscf OMP_NUM_THREADS=15 python3 -u expamples_prokop/profile_gpu_scf.py --mode cpu gpu_otf gpu_full

PYTHONPATH=/home/prokop/git/pyscf OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
python3 -u expamples_prokop/profile_gpu_amdahl_strict.py --mols pentacene PTCDA --threads 4
```

---

## 8. Known limitations

- `fused='gemm'` precomp path: possible OpenCL queue errors — avoid in production.
- `gpu_full` + `conv_tol=1e-8`: GPU DF oscillates; ‖g‖ stuck ~1e-3 (~8 mHa energy offset). Plot: `expamples_prokop/plot_gpu_df_scf_convergence.py`.
- `ao_proj='cpu'` on pentacene-scale χ: multi-GB upload; tests skip >4 GB.
- Hermite ∇ρ pointwise error ~1e-4; PBE vxc integration still ~1e-6.
- cProfile under-reports GPU time; use `plan.last_timing` (profile=True) or `_gpu_timing_acc`.

---

## 9. Quick reference — path labels in reports

See **Path naming glossary** in `doc/reports/rho_vmat_vxc_GPU_optimization.report.md` § intro table.

| Report label | Profile equivalent |
|--------------|-------------------|
| `gpu_hermite_otf` | `production_otf` |
| `gpu_otf_radial_vmat` | `production_otf_radial_vmat` |
| `gpu_otf_radial_vmat_splitk` | `production_otf_radial_vmat_splitk` |
| `gpu_radial_screened` | `production_radial_screened` |
| `gpu_radial_screened_splitk` | `production_radial_screened_splitk` |
| `gpu_otf_quintic` | `production_otf_quintic` |
| `gpu_precomp_coalesced` | `production_coalesced` |
| `gpu_precomp_radial` | `production_radial` |
| `gpu_precomp_tiled` | `legacy_tiled_rowmajor` |
| `gpu_full` (profile script) | `fast_full_gpu` |

---

## 10. 2-Level Uniform-Grid GPW + GTH Pseudopotential (`'gpw'`)

Replaces Becke grids and Density-Fitting Coulomb (`J`) with a 2-level uniform rectangular grid (coarse smooth shells $\alpha \le 1.3\text{ Bohr}^{-2}$ + fine tight-shell residual at $h_f = h_c / 2$, warm-started DST-I Poisson with `remove_moment=9`, FD6 GGA XC on GPU for PBE/PBE0, B3LYP, and $\omega$B97 family, plus `cosx.py` exact exchange for hybrids).

```python
from pyscf import gto, dft
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
from pyscf.scf.shadow import ShadowScanner, ShadowMD

mol = gto.M(atom='data/xyz/PTCDA.xyz', basis='gth-dzvp-molopt-sr', pseudo='gth-pbe')
mf = dft.RKS(mol, xc='PBE')            # or 'B3LYP', 'WB97X', 'WB97X-V', 'PBE0'
apply_gpu_profile(mf, 'gpw', h=0.18, vacuum=3.5, cosx_carry=0.05)
e = mf.kernel()
F = mf.nuc_grad_method().kernel()
scan = ShadowMD(mf)                    # or ShadowScanner(mf) / mf.nuc_grad_method().as_scanner()
```

- **Modules:** `pyscf/OpenCL/gpw.py`, `gpw_grid.py` (`gpw_grid.cl`, `sine_transform.cl`), `gpw_proj.py` (`gpw_proj.cl`), `gpw_ref.py` (exact CPU reference), `pyscf/gto/pp_int.py` (analytic GTH PP & gradients).
- **Recommended basis:** `gth-dzvp-molopt-sr` with `pseudo='gth-pbe'` (well-conditioned on dense aromatics; `gth-dzvp` has `cond(S) ~ 8.6e5` on PTCDA).
- **Tests:** `tests/test_gth_pp_grad.py`, `tests/test_gpw_grid_gpu.py`, `tests/test_gpw_proj_gpu.py`, `tests/test_gpw_gpu.py`.
- **Design & benchmarks:** `doc/tasks/Uniform_grid_GPW_GPU.md`, `doc/reports/2026-12-30-GPW-GPU-report.md`.
