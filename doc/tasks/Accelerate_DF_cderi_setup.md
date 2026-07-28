---
type: Task
title: Accelerate DF `_cderi` setup (post screen/rmax)
description: Cut remaining ~5–6 s/geometry DF build for PTCDA-scale GPU SCF; selective OMP bump tried (unsatisfactory vs OMP=4); next = layout, amortize, GPU/OpenMP int3c+TRSM
tags: [df, density-fitting, setup, PTCDA, threads, MKL, OpenMP, GPU]
timestamp: 2026-07-28
---

# Accelerate DF `_cderi` setup

**Parent:** [`Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](Accelerate_pySCF_SCF_setup_and_GTO_grid.md) (screen CSR + rmax already fixed).  
**Hygiene:** [`doc/df_storage_and_benchmark_hygiene.md`](../df_storage_and_benchmark_hygiene.md) · **Topical:** [`doc/topical_audit.md`](../topical_audit.md) (OpenCL DFT / DF J).

---

## Verdict (2026-07-28) — selective threads: **not enough**

After screen/rmax fixes, PTCDA setup is **~5 s**, almost all **DF `_cderi` build** (~3.6–5.8 s depending on how you time it) + grids (~0.7 s).

We tried the cheap win: bump **`lib.num_threads` during `df.build()` only** (`with_df_build_threads` in `prepare_df_for_scf`).

| Ambient / `build_threads` | `prepare_df_for_scf` wall | vs production baseline |
|---------------------------|--------------------------:|------------------------|
| OMP forced **1** | **8.57 s** | — (pathology; avoid) |
| OMP **4** (our SCF default) | **5.85 s** | **baseline** |
| OMP **8** / auto (cap 8) | **~5.5–5.8 s** | **~5%** — **unsatisfactory** |

**Energy:** bit-identical `build_threads=1` vs `8` on PTCDA (same E to all digits). Safe, but **not a product win** when jobs already run `lib.num_threads(4)`.

**Why the “OPENBLAS” idea failed on this host:** Debian `libblas → libmkl_rt`. Env `OPENBLAS_NUM_THREADS` does not drive scipy TRSM. ctypes `mkl_set_num_threads` on a second `CDLL('libmkl_rt.so')` **SIGSEGV**’d. Real lever is **OpenMP** (`lib.num_threads`), which already feeds libcint **and** MKL here — so bumping 4→8 has little headroom.

**Keep the bump anyway** as a safety net when someone pins OMP=1 globally; do **not** mark DF setup “solved.”

---

## Why this still matters

Per-cycle DF-J after build is only **~80 ms**. We pay **seconds once per geometry** so every SCF cycle stays fast. For **CO z-scans / MD** (`_cderi` rebuilds every nuclear move), DF setup × N_geom dominates wall — far more than XC GPU cycles (~0.2 s/cyc).

**Goal (unchanged):** DF build ≪ 1 s on PTCDA def2-SVP, **or** amortize so **setup / N_geom ≪ cycle**.

---

## Algorithm (essence)

Density fitting replaces 4-center Coulomb with aux basis `{χ_P}` (`def2-universal-jfit`, PTCDA **naux ≈ 1558**):

\[
(P|Q)=L L^{\mathsf T},\qquad B = L^{-1}(\mu\nu|P),\qquad J \approx B^{\mathsf T}(B\cdot D_{\mathrm{pack}})
\]

`_cderi` ≡ **B**, shape `(1558, 106030)` ≈ **1.32 GB f64**.  
**“Cholesky” = small metric only** (`naux×naux`), not the ERI tensor. No Chebyshev.

```
DF build (PTCDA @ OMP=4):
  1) j2c=(P|Q) int2c2e              ~20 ms
  2) L=chol(j2c)                     ~15 ms
  3) j3c=(μν|P) int3c2e libcint     ~970 ms   ← OpenMP integrals
  4) B=L⁻¹ j3c  BLAS TRSM (MKL)    ~1350 ms   ← big triangular solve
  5) F→C pack / first-touch         ~150–1200 ms
  SUM                               ~3.6 s (+ Python overhead → ~5.5–5.8 s in prepare_df)
```

SSOT: `pyscf/df/incore.py::cholesky_eri` · hoist: `prepare_df_for_scf`.

---

## What was tried (A) — selective OMP

**Code:** `with_df_build_threads` / `PYSCF_DF_BUILD_THREADS` / `prepare_df_for_scf(..., build_threads=N)`.

| | |
|--|--|
| Result | Guards OMP=1; **~5%** vs OMP=4 |
| Status | **landed, not sufficient** |
| Next | Do not spend more time on thread knobs |

---

## Roadmap — how to actually speed this up

### For **small molecules** (benzene→PTCDA): what is special

- **`nao_pair` ~1e5, `naux` ~1e3** — tensor fits in RAM (~1 GB), but is **too small to saturate a 3090** with naive one-WG-per-pair launches, and **too large** for naive Python.
- Bottleneck is **two bulk ops**: (3) **3-center Coulomb** and (4) **TRSM / left-multiply by L⁻¹** on a fat matrix `(naux × nao_pair)`.
- libcint already has OpenMP over shell quartets; MKL TRSM already uses the same OMP pool — **more host threads ≠ more algorithm**.
- Wins must change **work**, **data motion**, or **device**, not just `OMP_NUM_THREADS`.

### B. Host layout — kill F→C copy (easy–medium)

TRSM returns F-order; `cholesky_eri` transpose+assigns into C-order `cderi`.

| | |
|--|--|
| Worth | ~0.2–1 s when copy/first-touch hurts |
| Idea | Write TRSM into final buffer, or keep F-layout and adapt `df_jk` |
| Small-mol note | 1.3 GB memcpy is a real fraction of a 5 s build |

### C. Amortize across geometries (highest product value for AFM)

Exact DF **must** change when nuclei move. For CO z-scans:

| Strategy | Idea | Worth |
|----------|------|-------|
| **Reuse if tip-only** | Freeze molecule `_cderi`; approximate tip or use embedding | **×N_z** if accurate enough |
| **Displacement tol** | Skip rebuild if ‖ΔR‖ < ε | risky for contact |
| **Warm auxmol** | Don’t rebuild aux basis objects; only integrals | small |

| | |
|--|--|
| Priority | **P0 for z-scans** — bigger than any single-point DF micro-opt |

### D. OpenMP / CPU — algorithm-level (medium), tuned for **small** systems

Not “more threads”; change how work is split:

1. **Batch int3c by AO-pair strips with NUMA-aware buffers**  
   Today one giant batch (`buflen = nao_pair`) → one huge TRSM. Smaller strips: better cache for L, overlap int3c∥TRSM on two thread teams (one team integrals, one TRSM on previous strip).

2. **Shell screening for int3c**  
   Schwarz / QQR on `(μν|P)` — PTCDA is compact; many far pairs still tiny. libcint has hooks; PySCF DF path is relatively dense. For SVP aromatics, aggressive screening can cut int3c without touching GPU.

3. **f32 `_cderi` for AFM**  
   Build/store B in float32 (~0.66 GB); cycle J already often f32 on GPU DF path. Halves TRSM traffic and memcpy. Needs energy-error bars (AFM tols ~1e-6 Ha).

4. **Custom OpenMP TRSM for tall-skinny B**  
   Stock MKL TRSM on `(1558 × 1e5)` with side=1 is memory-bound. A blocked `L⁻¹` applied as **panel GEMM** (`trsm` on panels of ~2k columns) with explicit prefetch can beat one giant `dtrsm` on some CPUs — measure before investing.

5. **Do not** nest BLAS≫1 inside SCF XC OMP — keep post-build BLAS=1.

### E. GPU — where it is worth it (hard, high upside)

GPU DF-J **contraction** already exists (`pyscf/OpenCL/df_jk.py`, `fast_full_gpu`). The **build** of B is still CPU. Split the opportunity:

| GPU target | Fit for PTCDA-scale | Notes |
|------------|---------------------|-------|
| **TRSM / `B = L⁻¹ j3c` on device** | **Best first GPU DF-build step** | Upload L (tiny) + j3c panels; cuBLAS/clBlast TRSM or tiled GEMM; **leave B on GPU** for DF-J → skip 1.3 GB D2H |
| **int3c2e on GPU** | Harder | Rys/McMurchie or quantized MD; need shell scheduling; small-mol: PCIe of j3c (~1 GB) can eat the win unless fused with TRSM on device |
| **Fused int3c→TRSM→J** | Ideal endgame | Never materialize full host B; stream AO-pair tiles: GPU int3c tile → apply L⁻¹ → contract with D → accumulate J |

**Small-molecule GPU design principles (same as our XC path):**

- **Saturate CUs with many independent tiles** — don’t launch one WG for the whole molecule. Tile `nao_pair` into column panels (e.g. 4k–16k) so TRSM/GEMM fills the 3090.
- **Keep B resident** — DF-J is already bandwidth-bound; rebuilding on GPU only pays if B stays on device across SCF cycles (and across z if approx).
- **f32 on device** — matches existing GPU DF-J; CPU reference path can keep f64 `_cderi` for parity.
- **Overlap** — CPU can build next geometry’s j2c/L while GPU finishes previous B (z-scan pipeline).

**Suggested order for GPU work:**

1. Prototype: host int3c → H2D j3c panel → GPU TRSM → keep B → GPU J; parity vs CPU `_cderi`.  
2. If PCIe dominates: stream panels (int3c on CPU ∥ TRSM on GPU).  
3. Only then port int3c kernels (or call an existing GPU integral lib).

### F. Policy — smaller aux (easy to try, accuracy TBD)

Fewer `naux` → less int3c + TRSM + RAM. Try weaker aux / tighter lin-dep for AFM energy errors before a GPU project.

---

## Worth-it matrix (updated after thread experiment)

| Item | Effort | Likely win (PTCDA single geom) | Priority |
|------|--------|-------------------------------|----------|
| A Selective OMP in DF build | done | **~5% vs OMP=4**; large vs OMP=1 only | **done / hygiene** |
| B Layout / avoid copy | med | ~0.2–1 s | P1 |
| **C Geom amortize (z-scan)** | med | **×N_geom** | **P0 product** |
| D Host strip overlap + screening + f32 B | med | ~1–2 s | P1 |
| **E GPU TRSM + resident B** | high | ~1–2 s + faster J | **P1 technical** |
| E′ GPU int3c / fused pipeline | very high | setup→tens of ms | P2 |
| F Smaller aux | low | TBD | P2 |

---

## Acceptance

1. Staged timers: int3c / TRSM / copy + OMP setting.  
2. Thread bump must not change energy (bit-identical on PTCDA — **pass**).  
3. Do not claim DF setup solved until wall ≪ 1 s **or** z-scan amortize is demonstrated.  
4. Document host BLAS (MKL vs OpenBLAS).

---

## Status

- [x] Profile DF substeps (int3c ~1 s, TRSM ~1.4 s, copy variable).  
- [x] Host BLAS = MKL; OpenBLAS env irrelevant here.  
- [x] Selective `lib.num_threads` during build — **landed; unsatisfactory vs OMP=4**.  
- [ ] P1: layout/copy fix.  
- [ ] P0: geometry reuse / tip-freeze policy for z-scans.  
- [ ] P1: GPU TRSM + device-resident B prototype + parity.  
- [ ] P1: strip-pipelined host int3c∥TRSM + optional f32 B.  
- [ ] P2: GPU int3c / fused pipeline; smaller aux study.

**Refs:** `pyscf/df/incore.py`, `pyscf/OpenCL/gpu_profiles.py` (`with_df_build_threads`), `pyscf/OpenCL/df_jk.py` (GPU J), `doc/df_storage_and_benchmark_hygiene.md`.
