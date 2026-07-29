---
type: Report
title: SCF setup breakdown — screen/rmax + compact GPU DF
description: End-to-end PTCDA setup parts before/after; accuracy vs CPU DF; SCF cycle unchanged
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

**SCF cycle post-setup was not changed** in this work — only Clock A (setup / geometry). Accuracy of the new compact GPU B matches the existing GPU f32 DF-J error vs a fully CPU DF reference (~1e-6 relative J; ΔEcoul ~mHa from f32).

Compact DF path is a **measured low-level prototype** (not yet wired into `prepare_df_for_scf` / production profiles). Screen/rmax defaults are already production.

---

## 2. Clocks (do not mix)

| Clock | Contents | Changed here? |
|-------|----------|---------------|
| **A Setup / geometry** | grids + XC plan (screen/rmax/Hermite) + DF `_cderi` / whitening + GPU upload | **yes** |
| **B SCF cycle** | XC + J (+ DIIS/eig) | **no** |
| **C Full job** | ≈ A + N×B | A only |

Protocol for tables below: **isolated subprocess per row** (avoids stacking multiple `_cderi` / GPU plans → OOM and inflated DF times). E2E = `grids + xc_setup + df_host + df_gpu` only — accuracy rebuilds excluded from timing.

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
| Production DF harness | `prepare_df_for_scf` / `DFJKPlan` | **not wired** — still full CPU build + upload |
| Unit tests | `pyscf/df/test/test_incore.py` | compact + screening |
| DF micro driver | `expamples_prokop/profile_df_setup_speedup.py` | DF-only |

---

## 8. Pitfalls (benchmark hygiene)

- **Do not stack** three full `_cderi` builds + GPU plans in one process — OOM / NUMA noise (seen: DF host inflated 1.8 → 3.0 s). Use one geometry per process for e2e rows.  
- **E2E must exclude** accuracy-only CPU rebuilds (otherwise A2 looks slower than A1).  
- Screening must use **`q_ij × q_aux[k]`**, not bare `q_ij > cut`.  
- Claim “setup solved” only when e2e ≪ cycle **or** geometry amortize is demonstrated — still **~2 s vs ~0.2 s/cyc**.

---

## 9. Open / next

1. Wire compact pair map + resident B into `prepare_df_for_scf` / a named GPU profile.  
2. Double-buffer int3c ∥ upload/whiten (target DF ~0.5–0.6 s).  
3. Converged SCF energy/force parity with production profile (beyond init-guess J).  
4. P0 product: tip-freeze / geom amortize for CO z-scans (multiplies any single-geom win).

---

## 10. Related

| Doc | Role |
|-----|------|
| [`DF_cderi_setup_and_hygiene.md`](DF_cderi_setup_and_hygiene.md) | RI math, storage, selective OMP (~5%), roadmap |
| [`../tasks/Accelerate_DF_cderi_setup.md`](../tasks/Accelerate_DF_cderi_setup.md) | Kernel status + integration checklist |
| [`../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md) | Full setup + ρ_proj parent |
| [`../opencl_gpu_paths_cookbook.md`](../opencl_gpu_paths_cookbook.md) | Profile knobs |
