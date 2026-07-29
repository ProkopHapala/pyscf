---
type: Report
title: SCF setup breakdown — screen/rmax + compact GPU DF
description: End-to-end setup parts before/after; GPU DF accuracy bounds; SCF convergence figure
tags: [setup, df, cderi, screen, rmax, gpu, benchmark, PTCDA, accuracy]
timestamp: 2026-07-29
---

# SCF setup breakdown — screen/rmax + compact GPU DF

**Parent task:** [`../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md)  
**DF task:** [`../tasks/Accelerate_DF_cderi_setup.md`](../tasks/Accelerate_DF_cderi_setup.md)  
**DF how-to / hygiene:** [`DF_cderi_setup_and_hygiene.md`](DF_cderi_setup_and_hygiene.md) · [`../df_storage_and_benchmark_hygiene.md`](../df_storage_and_benchmark_hygiene.md)  
**Topical:** [`../topical_audit.md`](../topical_audit.md)

---

## 1. Summary

On PTCDA / PBE / def2-SVP / `def2-universal-jfit` (RTX 3090, OMP=8), **end-to-end SCF setup** (grids + XC plan + DF) dropped from **~8.9 s → ~2.1 s** on the screened path (~4.2×), with two orthogonal wins:

1. **XC setup:** vectorized grid screen (`fast`) + bbox Hermite `rmax` (~6.1 → 0.4 s).  
2. **DF setup:** screened compact CPU FP64 int3c + GPU FP32 metric whitening (~2.2 → 1.1 s).  

**SCF cycle post-setup:** GPU f32 DF-J changes **cycle physics**, not just setup. See §7c.

---

## 2. Clocks (do not mix)

| Clock | Contents | Changed here? |
|-------|----------|---------------|
| **A Setup / geometry** | grids + XC plan (screen/rmax/Hermite) + DF `_cderi` / whitening + GPU upload | **yes** |
| **B SCF cycle** | XC + J (+ DIIS/eig) | **yes** if GPU f32 DF-J |
| **C Full job** | ≈ A + N×B | A + B |

Protocol for setup tables: **isolated subprocess per row**. E2E = `grids + xc_setup + df_host + df_gpu` only.

---

## 3. End-to-end setup (seconds)

System: PTCDA, PBE, def2-SVP, `def2-universal-jfit`, grids level 3, OMP=8, OPENBLAS=1, RTX 3090. Date: 2026-07-29.

Two XC families (same DF variants):

- **A** = screened radial (`rho_mode`/`vmat_mode` = `radial_screened`, splits=16) — where screen/rmax dominate.  
- **B** = OTF radial vmat (`vmat_mode` = `radial_precomp`, splits=64) — lighter XC setup.

| version | grids | XC setup | DF host | DF GPU | DF total | **E2E setup** | vs A0 |
|---------|------:|---------:|--------:|-------:|---------:|-------------:|------:|
| **A0** screened BEFORE (`ref`/`exact` + CPU DF + upload) | 0.56 | 6.07 | 1.80 | 0.42 | 2.22 | **8.85** | 1.00× |
| **A1** screened AFTER (`fast`/`bbox` + CPU DF + upload) | 0.58 | 0.42 | 1.75 | 0.42 | 2.17 | **3.17** | 2.80× |
| **A2** screened + compact GPU DF (`fast`/`bbox` + compact) | 0.57 | 0.42 | 0.66 | 0.44 | 1.10 | **2.09** | 4.23× |
| **B0** otf BEFORE (`ref`/`exact` + CPU DF + upload) | 0.62 | 0.87 | 1.77 | 0.42 | 2.19 | **3.68** | — |
| **B1** otf AFTER (`fast`/`bbox` + CPU DF + upload) | 0.62 | 0.37 | 1.74 | 0.42 | 2.16 | **3.15** | — |
| **B2** otf + compact GPU DF | 0.57 | 0.37 | 0.67 | 0.43 | 1.10 | **2.05** | — |

### What each row changes

| version | grid screen | AO rmax | DF int3c | DF whitening | DF residency |
|---------|-------------|---------|----------|--------------|--------------|
| A0 / B0 | `ref` (slow) | `exact` | full CPU FP64 | CPU TRSM FP64 | cast + upload full B |
| A1 / B1 | `fast` | `bbox` | full CPU FP64 | CPU TRSM FP64 | cast + upload full B |
| A2 / B2 | `fast` | `bbox` | screened compact CPU FP64 | GPU GEMM FP32 | resident compact B |

### Additive interpretation

| Step | Δ on screened path | Notes |
|------|-------------------:|-------|
| A0 → A1 (screen + rmax) | **8.85 → 3.17 s** (−5.7 s) | Almost all from XC setup 6.07 → 0.42 |
| A1 → A2 (compact GPU DF) | **3.17 → 2.09 s** (−1.1 s) | DF total 2.17 → 1.10; XC unchanged |
| Best vs A0 | **~4.2×** | E2E ~2.1 s; still ≫ one SCF cycle (~0.2 s) |

On the OTF family, screen/rmax only save ~0.5 s XC; DF win is the same (~1.1 s DF total).

---

## 4. Accuracy vs fully CPU DF reference

Reference: host `_cderi` (FP64 `cholesky_eri`) + CPU `df.get_jk` on init-guess DM.  
Compared:

- **Current GPU DF-J:** full f32 B uploaded from CPU `_cderi` (`prepare_df_jk_plan` / `df_jk_gpu`).  
- **New compact GPU B:** Schwarz-retained AO pairs (71.5%), CPU FP64 compact int3c → cast → `df_whiten_f32` → host-side compact J for comparison.

| quantity | current GPU DF-J (full f32 B) | new compact GPU B |
|----------|------------------------------:|------------------:|
| B rel Frobenius vs CPU `L⁻¹G` | n/a (host f64 then cast) | 8.3×10⁻⁵ |
| B max abs vs CPU `L⁻¹G` | n/a | 8.5×10⁻⁵ |
| J max abs vs CPU DF-J | 2.2×10⁻⁴ | 2.6×10⁻⁴ |
| J rel Frobenius vs CPU DF-J | 3.1×10⁻⁶ | 3.0×10⁻⁶ |
| ΔEcoul vs CPU / Ha | 8.5×10⁻³ | 6.9×10⁻³ |
| retained AO pairs | 106030 / 106030 | 75814 / 106030 (**71.5%**) |

**Read:** compact screening does not make J worse than the existing GPU f32 path. Dominant error vs CPU is **FP32 J**, not the 28% discarded pairs (at `cutoff=1e-14` with `q_ij × q_aux[k]`).

Strict path remains full FP64 CPU `cholesky_eri` when AFM energy/force needs tighter than ~mHa Coulomb.

---

## 5. DF-only microstages (context)

Same molecule, OMP=8, `expamples_prokop/profile_df_setup_speedup.py` (best of 2), earlier same day:

| Path | Wall | Breakdown |
|------|-----:|-----------|
| Staged `cholesky_eri` | 1.73 s | int3c 0.60 + TRSM 0.97 + assign 0.14 |
| `df.build` + GPU upload | 2.21 s | build 1.79 + upload 0.42 |
| Compact int3c + GPU whiten | 1.03 s | int3c 0.47 + cast/H2D/whiten 0.44 |

Matches §3 DF totals (~1.1 s compact vs ~2.2 s build+upload). Double-buffer floor (CPU int3c ∥ GPU whiten) estimated **~0.5–0.6 s** — not measured.

Memory: full B f64 ~1.32 GB → compact B f32 ~0.47 GB.

---

## 6. Precision policy (fast path)

| Stage | Precision | Where |
|-------|-----------|-------|
| `j2c`, Cholesky, `L⁻¹` (as Q) | FP64 | CPU |
| int3c2e | FP64 | CPU compact OpenMP |
| Whitening `B = Q @ G` | FP32 | GPU `df_whiten_f32` |
| Cycle DF-J | FP32 | GPU (unchanged) |

Mode-split eigen FP64/FP32 did **not** help FP32 J. Coarse hybrid worth keeping: CPU FP64 int3c panels ∥ GPU FP32 whitening. GPU FP32 int3c not justified yet (whitening amplifies integral error; Stage B already ~0.5 s after compact).

---

## 7. Code map

| Piece | Location | Status |
|-------|----------|--------|
| Vectorized screen CSR | `pyscf/OpenCL/grid_screen.py` | **production** (`fast` default) |
| Bbox / exact `rmax` | `pyscf/OpenCL/xc_grid.py` | **production** (`bbox` default) |
| Compact int3c C driver | `pyscf/lib/gto/fill_nr_3c.c` (`GTOnr3c_compact_drv`) | **landed** |
| Python wrapper | `pyscf/gto/moleintor.py` (`getints3c_compact`) | **landed** |
| GPU whitening + unpack | `pyscf/OpenCL/kernels.cl`, `df_jk.py` | **landed** |
| DF build switch | `prepare_df_for_scf(..., build_mode=)` / `PYSCF_DF_BUILD_MODE` | **production** — default **`full`** (reference); **`compact_gpu`** optional |
| Profile | `fast_full_gpu` (`full`) · `fast_full_gpu_compact` | **production** |
| Unit tests | `pyscf/df/test/test_incore.py` | compact + screening |
| Drivers | `profile_df_setup_speedup.py`, `profile_gpu_scf.py --mode gpu_full_compact` | |

### Switch (reference preserved)

```bash
# Reference host `_cderi` (default)
prepare_df_for_scf(mf, build_mode='full')          # or PYSCF_DF_BUILD_MODE=full
apply_gpu_profile(mf, 'fast_full_gpu')

# Compact GPU B (J-only; forces df_backend|=2)
prepare_df_for_scf(mf, build_mode='compact_gpu')   # or PYSCF_DF_BUILD_MODE=compact_gpu
apply_gpu_profile(mf, 'fast_full_gpu_compact')
```

---

## 7b. Pentacene integration check (2026-07-29)

System: pentacene / PBE / def2-SVP / `def2-universal-jfit`, OMP=8, RTX 3090.

**J at CPU-converged DM** (vs CPU DF-J):

| DF mode | DF setup [s] | J cycle [ms] | J max | J rel | ΔEcoul [Ha] | retain |
|---------|-------------:|-------------:|------:|------:|------------:|--------|
| `full` (GPU f32 B) | 1.13 | 27.4 | 1.9×10⁻⁴ | 4.8×10⁻⁶ | −8.4×10⁻³ | 100% |
| `compact_gpu` | 0.62 | 19.6 | 3.3×10⁻⁴ | 5.0×10⁻⁶ | −6.1×10⁻³ | 73.4% (52598/71631) |

Compact vs full GPU J: max 2.9×10⁻⁴, rel 3.3×10⁻⁶.

**Warm-start SCF** (`dm0` = CPU converged; GPU XC + GPU DF vs CPU DF):

| path | setup [s] | SCF [s] | cyc | conv | E [Ha] | dE vs CPU |
|------|----------:|--------:|----:|------|-------:|----------:|
| CPU reference | 0.93 | 44.07 | 14 | True | −845.0978230486 | 0 |
| `fast_full_gpu` (`full`) | 1.95 | 12.41 | 30 | False† | −845.1062623662 | −8.4×10⁻³ |
| `fast_full_gpu_compact` | 1.46 | 12.34 | 30 | False† | −845.1030760263 | −5.3×10⁻³ |
| `production_otf_radial_vmat_splitk` + CPU DF | 1.87 | 4.27 | 8 | True | −845.0978441458 | −2.1×10⁻⁵ |

† `fast_full_gpu` f32 DF-J energy sits ~mHa from CPU (matches ΔEcoul); SCF residual does not reach `conv_tol` in 30 cycles — pre-existing f32-J behavior, not introduced by compact. For tight energy use production XC + **CPU DF** (`build_mode=full`, `df_backend=1`).

Cold `profile_gpu_scf` (no warm-start): CPU 14 cyc / 43 s; `gpu_full` / `gpu_full_compact` hit max_cycle=50 (same f32-J issue). Compact setup **1.44 s** vs full **2.11 s**; cycle J **~20 ms** vs **~27 ms**.

---

## 7c. GPU f32 DF accuracy envelope and SCF convergence

**Authoritative constants:** `pyscf/OpenCL/df_jk.py` (`GPU_DF_*`). Auto-tolerance: `apply_gpu_df_scf_tolerances()` in `prepare_df_for_scf`.  
**Figure:** [`figures/2026-07-gpu-df-scf-convergence.png`](figures/2026-07-gpu-df-scf-convergence.png) · driver `expamples_prokop/plot_gpu_df_scf_convergence.py`

### Accuracy bounds (vs CPU DF reference, pentacene/def2-SVP)

| quantity | bound / typical | notes |
|----------|----------------:|-------|
| J rel Frobenius | **~5×10⁻⁶** | excellent matrix parity |
| J max abs | **~3×10⁻⁴** | |
| ΔE_Coul (init-guess DM) | **≤ ~9×10⁻³ Ha** | compact slightly lower (~6×10⁻³) |
| Converged E offset (GPU DF path) | **~6–9×10⁻³ Ha** | different potential — not DIIS noise |
| SCF `conv_tol` (GPU DF) | **≥ 1×10⁻³ Ha** | auto-raised if tighter |
| SCF `conv_tol_grad` (GPU DF) | **≥ 1×10⁻³** | ‖g‖ plateaus ~1.3×10⁻³ |

Compact vs full GPU DF: **same error class**; compact does not add a separate failure mode.

### SCF convergence (controlled isolation, `conv_tol=1e-8` for A/B)

![SCF convergence: energy drift and gradient norm](figures/2026-07-gpu-df-scf-convergence.png)

| case | XC | DF | cycles | conv @ 1e-8 | ‖g‖ end |
|------|----|----|-------:|:-----------:|--------:|
| **A** CPU | CPU | **14** | True | 4×10⁻⁶ |
| **B** GPU | CPU | **29** | True | 6×10⁻⁶ |
| **C** GPU | GPU f32 full | **40** | **False** | ~1.4×10⁻³ stuck |
| **D** GPU | GPU f32 compact | **40** | **False** | ~1.5×10⁻³ stuck |

**Read:** GPU DF-J (C/D) lands on a **different potential** (~8 mHa lower). The loop **oscillates** — not “more cycles to the same answer”. GPU XC + CPU DF (B) still converges (29 cyc, ΔE ≈ −0.02 mHa vs A).

**Grad-tol sweep (`fast_full_gpu`, pentacene):** `conv_tol_grad` ∈ {1e-4, 5e-4, 1e-3, 2e-3} — **none converged** in 50 cycles; same E plateau (~−845.107 Ha full, ~−845.103 Ha compact). Loosening grad alone does not fix oscillation.

**Production rule:** tight energy / AFM → `with_df.backend=1` (CPU DF), `build_mode='full'`.  
**Fast path:** `fast_full_gpu*` uses `conv_tol=conv_tol_grad=1e-3`; `prepare_df_for_scf` warns and raises looser floors if you set tighter values.

---

## 8. Pitfalls (benchmark hygiene)

- **Do not stack** three full `_cderi` builds + GPU plans in one process — OOM / NUMA noise (seen: DF host inflated 1.8 → 3.0 s). Use one geometry per process for e2e rows.  
- **E2E must exclude** accuracy-only CPU rebuilds (otherwise A2 looks slower than A1).  
- Screening must use **`q_ij × q_aux[k]`**, not bare `q_ij > cut`.  
- Claim “setup solved” only when e2e ≪ cycle **or** geometry amortize is demonstrated — still **~2 s vs ~0.2 s/cyc**.

---

## 9. Open / next

1. ~~Wire compact pair map + resident B into `prepare_df_for_scf` / a named GPU profile.~~ **done** (`build_mode`, `fast_full_gpu_compact`).
2. Double-buffer int3c ∥ upload/whiten (target DF ~0.5–0.6 s).
3. Improve f32 GPU-DF SCF convergence (DIIS / mixed precision) — shared with `fast_full_gpu`, not compact-specific.
4. P0 product: tip-freeze / geom amortize for CO z-scans.


---

## 10. Related

| Doc | Role |
|-----|------|
| [`DF_cderi_setup_and_hygiene.md`](DF_cderi_setup_and_hygiene.md) | RI math, storage, selective OMP (~5%), roadmap |
| [`../tasks/Accelerate_DF_cderi_setup.md`](../tasks/Accelerate_DF_cderi_setup.md) | Kernel status + integration checklist |
| [`../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md) | Full setup + ρ_proj parent |
| [`../opencl_gpu_paths_cookbook.md`](../opencl_gpu_paths_cookbook.md) | Profile knobs |
