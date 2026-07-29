---
type: Report
title: DF `_cderi` setup — how RI works, hygiene, and what we tried
description: Density-fitting 3-center Cholesky tensor build; DF.storage; prepare_df_for_scf; selective OMP bump; roadmap (amortize / GPU TRSM)
tags: [df, density-fitting, cderi, setup, benchmark, hygiene, MKL, OpenMP]
timestamp: 2026-07-28
---

# DF `_cderi` setup — how it works and how to use it

**Living hygiene (short):** [`../df_storage_and_benchmark_hygiene.md`](../df_storage_and_benchmark_hygiene.md)  
**Task / roadmap:** [`../tasks/Accelerate_DF_cderi_setup.md`](../tasks/Accelerate_DF_cderi_setup.md)  
**E2E setup + accuracy (2026-07-29):** [`2026-07-SCF_setup_breakdown.md`](2026-07-SCF_setup_breakdown.md)  
**Parent setup task:** [`../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md)  
**Code:** `pyscf/df/df.py`, `pyscf/df/incore.py`, `pyscf/OpenCL/gpu_profiles.py`, `pyscf/OpenCL/df_jk.py`  
**Driver:** `expamples_prokop/profile_amdahl_budget.py` · DF micro: `expamples_prokop/profile_df_setup_speedup.py`

---

## 1. Summary

After XC screen/rmax fixes, **PTCDA GPU SCF setup is ~5 s**, almost entirely **density-fitting (RI) construction of `_cderi`** (~3.6–5.8 s) plus grids (~0.7 s). Per-cycle DF-J after that is only **~60–80 ms**.

This report explains:

1. **What `_cderi` is** (RI / Cholesky of the **aux metric**, not a 4-center Cholesky of ERIs).  
2. **How to control storage and lifetime** so benchmarks don’t silently spill to HDF5.  
3. **What we implemented** (`DF.storage`, `prepare_df_for_scf`, `with_df_build_threads`).  
4. **Why selective OMP 4→8 is not enough** (~5%), and what to try next (amortize / GPU TRSM / host strips).

**Do not** claim DF setup “solved” until build ≪ 1 s **or** z-scan amortization is demonstrated.

---

## 2. Three clocks (never mix)

| Clock | Contents | When paid |
|-------|----------|-----------|
| **A Setup / geometry** | grids, **`DF.build` → `_cderi`**, XC plan / Hermite, GPU DF upload | once per nuclear geometry |
| **B SCF cycle** | XC + **J** (+ DIIS/eig) | every iteration |
| **C Full job** | ≈ A + N×B | wall for imaging / z-scans |

Isolated XC microbenchmarks are neither B nor C. Speeding XC 10× does nothing for A, and if `_cderi` is on disk, **B’s J** explodes and kills cycle Amdahl.

For CO z-scans / MD: **A rebuilds every geometry** (3-center integrals depend on nuclear positions). Product wall ≈ `N_geom × DF_build` unless you amortize (freeze tip, approximate tip, …).

---

## 3. Physics — what density fitting builds

Auxiliary basis `{χ_P}` (e.g. `def2-universal-jfit`). For PTCDA / def2-SVP typically **naux ≈ 1558**, **nao_pair = nao(nao+1)/2 ≈ 1.06×10⁵**.

\[
(P|Q) = L L^{\mathsf T}
\qquad
B = L^{-1}(\mu\nu|P)
\qquad
J_{\mu\nu} \approx \sum_P B_{P,\mu\nu}\,\bigl(\sum_{\kappa\lambda} B_{P,\kappa\lambda}\,D_{\kappa\lambda}\bigr)
\]

**`_cderi` ≡ B**, shape `(naux, nao_pair)`, ~**1.32 GB f64** (PTCDA def2-SVP) or ~**750 MB** (PTCDA 6-31g).

Important clarifications:

- **“Cholesky” here is only the small aux metric** `(P|Q)` of size `naux×naux` — not a Cholesky of the full ERI tensor.  
- No Chebyshev / spectral approximation in this path.  
- SSOT build: `pyscf/df/incore.py::cholesky_eri` (incore) or `outcore.cholesky_eri*` (HDF5).

```mermaid
flowchart TD
  aux["auxmol / auxbasis"] --> j2c["j2c = int2c2e (P|Q)"]
  j2c --> L["L = chol(j2c)"]
  mol["mol AO basis"] --> j3c["j3c = int3c2e (μν|P)"]
  L --> trsm["B = L⁻¹ j3c  (BLAS TRSM)"]
  j3c --> trsm
  trsm --> cderi["_cderi = B  (naux × nao_pair)"]
  cderi --> J["each SCF cycle: J ≈ Bᵀ (B · D_pack)"]
```

### Staged cost (PTCDA @ OMP=4, essence)

| Step | Op | ~wall | Notes |
|------|-----|------:|-------|
| 1 | `j2c = int2c2e` | ~20 ms | small |
| 2 | `L = chol(j2c)` | ~15 ms | `naux²` |
| 3 | `j3c = int3c2e` | **~970 ms** | libcint OpenMP over shells |
| 4 | `B = L⁻¹ j3c` TRSM | **~1350 ms** | MKL / BLAS on fat matrix |
| 5 | F→C pack / first-touch | ~0.15–1.2 s | layout / page touch |
| | **SUM kernels** | **~3.6 s** | + Python → **~5.5–5.8 s** in `prepare_df_for_scf` |

So DF setup is **two bulk ops** (int3c + TRSM), not “GPU OpenCL compile.”

---

## 4. Lifetime — lazy build is the default (not a bug)

```text
mf.density_fit()          # creates with_df; does NOT build _cderi
mf.kernel()
  └─ first get_jk / df.loop()
       └─ if _cderi is None: df.build()   # LAZY — hides cost in “first cycle J”
```

Upstream reasons: don’t allocate GB if J never runs; allow preloaded files; outcore when RAM is tight. **Not** tuned for small-molecule timing hygiene.

**Our rule for FDBM / benches:** build **once per geometry, before** `mf.kernel()`, via `prepare_df_for_scf` (also called from `apply_gpu_profile(..., setup=True)`).

Geometry scans **must** rebuild when nuclei move. “Persist `_cderi` across geometries” is wrong unless you have an **approximation** (tip-only freeze, etc.).

---

## 5. Storage policy — `DF.storage`

Defined on `pyscf.df.df.DF` (default `'auto'`).

| Value | Behaviour |
|-------|-----------|
| **`auto`** | Legacy: if `need_mb < 0.9 × remaining max_memory` → RAM ndarray; else **HDF5 NamedTemporaryFile** |
| **`incore`** | Force RAM; **`MemoryError`** if it does not fit (**fail loud** — never silent disk) |
| **`outcore`** | Force HDF5 even if RAM would suffice (to measure I/O on purpose) |

```text
need_mb = nao_pair * naux * 8 / 1e6
```

### Why `auto` bites AFM / GPU jobs

Large AO caches or GPU plans consume `max_memory`. Then `auto` **silently** spills `_cderi` to disk. Symptom: XC got faster, but **cycle J** jumps (e.g. **54 → 480 ms** on 1650 laptop, PTCDA 6-31g) and Amdahl claims die.

**Ordering rule:** call `prepare_df_for_scf` / DF build **before** allocating a huge AO workspace. With `storage='incore'`, raise `max_memory` so both fit.

### Inspect live tensor

```python
kind, detail, nbytes = mf.with_df.describe_cderi()
# kind in {'none', 'incore', 'outcore'}
```

If J mysteriously slowed down: **print this first**.

---

## 6. How to use it (API)

### 6.1 Minimal deterministic SCF (CPU or GPU)

```python
from pyscf import dft
from pyscf.OpenCL.gpu_profiles import prepare_df_for_scf, assert_df_incore

mf = dft.RKS(mol, xc='PBE').density_fit()
mf.with_df.max_memory = 8000          # headroom for ~1 GB tensor + AO/GPU
prepare_df_for_scf(mf, storage='incore', require_incore=True)
assert_df_incore(mf)                  # optional second guard
mf.kernel()
```

### 6.2 Via GPU profile (recommended for OpenCL XC)

```python
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile

mf = dft.RKS(mol, xc='PBE').density_fit()
apply_gpu_profile(
    mf, 'production_radial_screened_splitk',
    setup=True,
    df_storage='incore',
    require_df_incore=True,
)
mf.kernel()
```

`apply_gpu_profile(..., setup=True)`:

1. Builds XC grids + GPU XC plan (Hermite / radial / tiles).  
2. Calls **`prepare_df_for_scf`** → `df.build()` under `with_df_build_threads`, then optional GPU DF-J upload (`prepare_df_jk_plan` if `df.backend & 2`).

### 6.3 `prepare_df_for_scf` knobs

| Arg | Meaning |
|-----|---------|
| `storage=` | Set `mf.with_df.storage` before build (`None` = leave current) |
| `require_incore=` | Raise if `_cderi` is not an in-RAM ndarray |
| `build_threads=` | Temporary OMP (+ BLAS if OpenBLAS) for build only; `None` → env / `cpu_count()`; pass **`1`** to disable bump |

Sets diagnostics on `mf`: `_df_prepared`, `_df_storage_kind`, `_df_cderi_detail`, `_df_cderi_nbytes`.

### 6.4 Selective threads during build

```python
from pyscf.OpenCL.gpu_profiles import with_df_build_threads

with with_df_build_threads(8):   # or PYSCF_DF_BUILD_THREADS=8
    mf.with_df.build()
# restores previous OMP; pins BLAS back to 1 (default) for SCF
```

**Why:** SCF wants **BLAS=1** (avoid nested OMP XC + threaded BLAS). DF build wants many threads for libcint int3c + TRSM.

**Host BLAS reality (Debian / this lab):** `libblas → libmkl_rt`. Env `OPENBLAS_NUM_THREADS` does **nothing**. ctypes `mkl_set_num_threads` on a second `CDLL` **SIGSEGV**’d. Lever is **`lib.num_threads` (OpenMP)**, which feeds both libcint and MKL here (`_set_blas_threads` returns `'mkl-via-omp'`).

### 6.5 Benchmark driver

```bash
# Deterministic: force incore, fail if spilled
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
PYTHONPATH=/home/prokop/git/pyscf python3 -u expamples_prokop/profile_amdahl_budget.py \
  --mol PTCDA --grid-level 2 --n-cycles 4 --threads 4 \
  --modes cpu_ref cpu_small --df-storage incore

# Deliberate I/O path (expect slow J)
... --df-storage outcore --allow-outcore
```

Default in this driver: `--df-storage incore` + `require_incore`.

### 6.6 Checklist when “J got 10× slower”

1. `print(mf.with_df.describe_cderi(), mf.with_df.storage, mf.with_df.max_memory)`  
2. Confirm DF was prepared **before** huge AO alloc  
3. `mf.chkfile is None` in benches  
4. Keep `direct_scf=True` for DFT (don’t force 4-center `_eri` incore)  
5. After build, **BLAS threads = 1** for SCF  

Full trap table: living note [`df_storage_and_benchmark_hygiene.md`](../df_storage_and_benchmark_hygiene.md).

---

## 7. What we tried (2026-07-28) — selective OMP

After screen CSR + bbox rmax cut XC setup, residual was DF.

| Ambient / `build_threads` | `prepare_df_for_scf` wall | vs OMP=4 baseline |
|---------------------------|--------------------------:|-------------------|
| OMP forced **1** | **8.57 s** | pathology — avoid |
| OMP **4** (SCF default) | **5.85 s** | **baseline** |
| OMP **8** / auto (cap 8) | **~5.5–5.8 s** | **~5%** — **unsatisfactory** |

Energy: bit-identical `build_threads=1` vs `8` on PTCDA. Safe hygiene; **not a product win** when jobs already use `lib.num_threads(4)`.

**Keep the bump** as a safety net when someone pins OMP=1 globally. **Do not** spend more time on thread knobs.

---

## 8. Relation to parent setup task

From [`Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md):

| Setup stage | Status |
|-------------|--------|
| Vectorized grid screen CSR | **done** (~5 s → ~40 ms) |
| Cheap Hermite `rmax` (bbox) | **done** |
| DF `_cderi` build | production still CPU+upload (~2.2 s DF); **compact GPU prototype ~1.1 s** — kernels landed, harness open |
| FDBM GTO ρ projection | separate — [`GTO_FDBM_grid_projection.md`](GTO_FDBM_grid_projection.md) |

**E2E (2026-07-29, isolated, OMP=8):** screened A0 **8.85 s** → A1 screen/rmax **3.17 s** → A2 compact DF prototype **2.09 s**. Full part tables + CPU accuracy: [`2026-07-SCF_setup_breakdown.md`](2026-07-SCF_setup_breakdown.md).

**GPU f32 DF-J SCF:** J rel ~5×10⁻⁶ but E offset ~8 mHa; `conv_tol≥1e-3` auto-raised by `apply_gpu_df_scf_tolerances`. Tight energy → CPU DF. Figure: [`figures/2026-07-gpu-df-scf-convergence.png`](figures/2026-07-gpu-df-scf-convergence.png). Constants: `pyscf/OpenCL/df_jk.py` `GPU_DF_*`.

---

## 9. Roadmap — how to actually cut DF setup

Wins must change **work**, **data motion**, or **device** — not `OMP_NUM_THREADS`.

| Priority | Item | Idea | Likely win |
|----------|------|------|------------|
| **P0 product** | **Geom amortize** | Freeze molecule `_cderi` on CO tip z-scans; tip approx / embedding | **×N_geom** |
| P1 | Layout / avoid F→C copy | Write TRSM into final buffer; or F-layout + adapt `df_jk` | ~0.2–1 s |
| P1 | Host strips | Batch int3c AO-pair panels; overlap int3c ∥ TRSM; Schwarz screening; optional **f32 B** | ~1–2 s |
| **P1 technical** | **GPU TRSM + resident B** | Host int3c → H2D panels → device TRSM; keep B for GPU DF-J | ~1–2 s + faster J |
| P2 | GPU int3c / fused | Stream tiles: int3c → L⁻¹ → J without full host B | setup → tens of ms |
| P2 | Smaller aux | Fewer `naux` for AFM tol | TBD |

**Small-mol GPU notes (same spirit as XC):** tile `nao_pair` into column panels so the 3090 saturates; keep B on device across SCF cycles; prefer f32 on device to match GPU DF-J.

Suggested GPU order: (1) host int3c + GPU TRSM + resident B + parity, (2) stream panels if PCIe hurts, (3) only then GPU int3c.

Acceptance for any claim: staged timers (int3c / TRSM / copy + OMP), energy parity, document host BLAS (MKL vs OpenBLAS).

---

## 10. Code map

| Location | Role |
|----------|------|
| `pyscf/df/df.py` | `DF.storage`, `build()`, `describe_cderi()`, `cderi_nbytes_estimate()` |
| `pyscf/df/incore.py` | `cholesky_eri` — int2c, chol, int3c strips, TRSM → B |
| `pyscf/df/outcore.py` | HDF5 path when outcore |
| `pyscf/OpenCL/gpu_profiles.py` | `prepare_df_for_scf`, `with_df_build_threads`, `_set_blas_threads`, `assert_df_incore`, `apply_gpu_profile` |
| `pyscf/OpenCL/df_jk.py` | GPU DF-J **contraction**; `prepare_df_jk_plan` uploads after build |
| `expamples_prokop/profile_amdahl_budget.py` | `--df-storage`, require_incore, setup vs cycle clocks |

---

## 11. Related docs

| Doc | Role |
|-----|------|
| [`../df_storage_and_benchmark_hygiene.md`](../df_storage_and_benchmark_hygiene.md) | Short living SSOT for storage + trap checklist |
| [`../tasks/Accelerate_DF_cderi_setup.md`](../tasks/Accelerate_DF_cderi_setup.md) | Task status + detailed roadmap matrix |
| [`2026-07-SCF_setup_breakdown.md`](2026-07-SCF_setup_breakdown.md) | Part-by-part e2e + accuracy vs CPU |
| [`../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md) | Full setup + ρ_proj parent |
| [`../opencl_gpu_paths_cookbook.md`](../opencl_gpu_paths_cookbook.md) | Profile integration of `prepare_df_for_scf` |
| [`CPU_benchmark.md`](CPU_benchmark.md) / [`acceptance_2026-07-11.md`](acceptance_2026-07-11.md) | Amdahl tables with DF prep |
