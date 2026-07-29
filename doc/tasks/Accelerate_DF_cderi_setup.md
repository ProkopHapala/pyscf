---
type: Task
title: Accelerate DF `_cderi` setup (post screen/rmax)
description: Cut remaining ~5–6 s/geometry DF build for PTCDA-scale GPU SCF; compact FP64 int3c and fast FP32 GPU metric whitening kernels implemented, Python pipeline integration remains
tags: [df, density-fitting, setup, PTCDA, threads, MKL, OpenMP, GPU]
timestamp: 2026-07-28
---

# Accelerate DF `_cderi` setup

**Parent:** [`Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](Accelerate_pySCF_SCF_setup_and_GTO_grid.md) (screen CSR + rmax already fixed).  
**How-to report:** [`doc/reports/DF_cderi_setup_and_hygiene.md`](../reports/DF_cderi_setup_and_hygiene.md)  
**E2E + accuracy tables (2026-07-29):** [`doc/reports/2026-07-SCF_setup_breakdown.md`](../reports/2026-07-SCF_setup_breakdown.md)  
**Hygiene (short):** [`doc/df_storage_and_benchmark_hygiene.md`](../df_storage_and_benchmark_hygiene.md) · **Topical:** [`doc/topical_audit.md`](../topical_audit.md) (OpenCL DFT / DF J).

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
  5) output assign / first-touch    ~150–1200 ms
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

## Implemented low-level core (2026-07-29)

The performance-critical pieces for a compact persistent GPU B are implemented; the remaining work is orchestration.

- `gto.moleintor.getints3c_compact`: FP64 molecular `int3c2e` for an explicit unique lower-triangular AO shell-pair list.
- `GTOnr3c_compact_drv`: OpenMP C driver, 256 shell pairs per task block, disjoint `(aux shell, compact AO-pair block)` ownership, no atomics; optional per-triplet `q_ij*q_aux[k]` Schwarz screening.
- `df_whiten_f32`: specialized `32×8`-workgroup OpenCL GEMM applying `L⁻¹ @ j3c`; supports writing streamed panels directly into a larger resident B buffer.
- `unpack_tril_compact_batched`: gather-based compact J unpack through a full-packed→compact lookup; inactive matrix elements become zero in the same kernel.

PTCDA/def2-SVP/def2-universal-jfit, OMP=8:

```text
Schwarz cutoff                   1e-14
retained AO-pair columns         75,814 / 106,030 = 71.5%
compact FP64 j3c                 0.945 GB → B_f32 0.472 GB

Driver: expamples_prokop/profile_df_setup_speedup.py  (2026-07-29, best of 2)

baseline staged cholesky_eri     1.73 s
  int3c                          0.60 s
  TRSM                           0.97 s
  assign                         0.14 s
production df.build + GPU upload 2.21 s  (build 1.79 + upload 0.42)
new compact + GPU whitening      1.03 s
  int3c_compact                  0.47 s
  cast + H2D + whiten            0.44 s
speedup vs staged baseline       1.68×
speedup vs build+upload          2.14×
B_f32 vs L⁻¹G_f64 (top pairs)    rel_frob 5.0e-5
```

**E2E setup (isolated process, 2026-07-29)** — full tables in [`2026-07-SCF_setup_breakdown.md`](../reports/2026-07-SCF_setup_breakdown.md):

| Path | E2E | DF total | Notes |
|------|----:|---------:|-------|
| A0 screened ref/exact + CPU DF+upload | **8.85 s** | 2.22 | before screen/rmax |
| A1 screened fast/bbox + CPU DF+upload | **3.17 s** | 2.17 | production DF |
| A2 screened + compact GPU DF prototype | **2.09 s** | 1.10 | harness not wired |
| Accuracy (compact vs CPU DF-J) | — | — | J rel ~3e-6; ΔEcoul ~7e-3 Ha (same class as full f32 GPU J) |

SCF cycle: **GPU f32 DF-J does not converge at tight tolerances** — see report §7c + `GPU_DF_*` constants in `df_jk.py`. Production energy uses CPU DF.

### GPU f32 DF accuracy envelope (pentacene, 2026-07-29)

| quantity | bound |
|----------|------:|
| J rel vs CPU DF | ~5×10⁻⁶ |
| E offset vs CPU DF | ~6–9×10⁻³ Ha |
| min `conv_tol` / `conv_tol_grad` | **1×10⁻³** (auto-raised) |

Figure: [`figures/2026-07-gpu-df-scf-convergence.png`](../reports/figures/2026-07-gpu-df-scf-convergence.png). Driver: `expamples_prokop/plot_gpu_df_scf_convergence.py`.

If double-buffered so CPU int3c overlaps cast/H2D/whiten, a realistic DF floor is ~0.5–0.6 s — not measured yet.

The compact integral speedup is only ~1.2–1.3× because discarded distant shell pairs are relatively cheap. Per-triplet screening at the strict `1e-14` threshold changes the FP64 j3c Frobenius norm by `4.5e-16` but adds no measurable speedup; it is retained for correctness and more aggressive validated cutoffs. Compaction's larger value is reducing Stage C, B storage, upload, and every J contraction by ~28%.

### Precision policy

**Strict path:** retain the existing FP64 libcint + FP64 Cholesky/TRSM + FP64 B. This remains the reference and is required when FP32 energy/force error is unacceptable.

**Fast GPU path:**

1. `j2c`, Cholesky, and explicit `L⁻¹` are computed on CPU in FP64. Cholesky + triangular inversion measured ~0.035 s.
2. `int3c2e` remains CPU FP64. A GPU FP32 integral recurrence is not justified yet: whitening amplifies its errors and Stage B is already ~0.5 s after compaction.
3. Each FP64 compact j3c panel is cast to FP32, uploaded, and transformed by `df_whiten_f32`; B remains FP32 and resident.
4. SCF DF-J remains FP32, as in the existing fast profile.

For PTCDA, inverse-Cholesky FP32 GPU whitening gave relative B error `8.3e-5`, maximum absolute error `8.5e-5`. Replacing low metric eigenmodes with CPU FP64 reduced B error, but did not improve FP32 J or Coulomb energy: the existing FP32 J contractions dominated. A mode-split CPU/GPU transform is therefore **not worth its complexity for the fast path**. The worthwhile hybrid is coarse-grained: CPU FP64 int3c panels pipelined with GPU FP32 whitening.

### Remaining Python orchestration

```text
keep VHFOpt alive
q_cond = VHFOpt.get_q_cond()
aux_q = max_per_aux_shell(sqrt(abs(diag(j2c))))
shell_pairs = unique lower shell pairs with q_cond[i,j]*max(aux_q) > cutoff
pair_q = q_cond[shell_pairs]
pair_map, pair_lookup = expand shell_pairs to packed AO-pair indices

j2c_f64 = int2c2e()
L_f64 = cholesky(j2c_f64)
Q_f32 = float32(solve_triangular(L_f64, I))
upload Q_f32 once
allocate device B_f32[naux, ncompact]

for shell-pair panel, using two pinned host buffers:
    G_f64 = getints3c_compact(..., panel, pair_q_cond=pair_q_panel,
                              aux_q_cond=aux_q, cutoff=cutoff)
    G_f32 = cast(G_f64)
    async upload G_f32
    df_whiten_f32_gpu_buf(..., cderi_ld=ncompact, cderi_col0=panel_offset)

per SCF:
    Dcompact = gather(Dpacked, pair_map)
    rho = Dcompact @ B.T
    Jcompact = rho @ B
    unpack_tril_compact_batched(..., pair_lookup)
```

Use separate OpenCL transfer/compute queues or event dependencies for double buffering. Do not construct a host `_cderi` in the fast GPU profile; the resident device B is the persistent `_cderi`, not a direct-J recomputation.

---

## Roadmap — how to actually speed this up

### For **small molecules** (benzene→PTCDA): what is special

- **`nao_pair` ~1e5, `naux` ~1e3** — tensor fits in RAM (~1 GB), but is **too small to saturate a 3090** with naive one-WG-per-pair launches, and **too large** for naive Python.
- Bottleneck is **two bulk ops**: (3) **3-center Coulomb** and (4) **TRSM / left-multiply by L⁻¹** on a fat matrix `(naux × nao_pair)`.
- libcint already has OpenMP over 3-center shell triples; MKL TRSM already uses the same OMP pool — **more host threads ≠ more algorithm**.
- Wins must change **work**, **data motion**, or **device**, not just `OMP_NUM_THREADS`.

### B. Host layout / first-touch (easy–medium)

The optimized right-side TRSM path already exposes C-contiguous `(naux,npair)` output; it does not normally pay a separate F→C transpose. The remaining full pass is assignment into `_cderi` plus first-touch/page allocation.

| | |
|--|--|
| Worth | ~0.2–1 s when copy/first-touch hurts |
| Idea | Transform directly into final host/device storage and avoid the extra assignment |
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
   The current strip count depends on `max_memory` (about 7 at 2 GB, 1 at 8 GB for PTCDA). Panelization is useful for CPU-int3c∥GPU-whitening overlap, not primarily for L cache.

2. **Shell screening for int3c**  
   The compact explicit shell-pair driver is implemented. The remaining policy choice is the validated `q_cond` cutoff.

3. **f32 `_cderi` for AFM**  
   Build/store B in float32 (~0.66 GB); cycle J already often f32 on GPU DF path. Halves TRSM traffic and memcpy. Needs energy-error bars (AFM tols ~1e-6 Ha).

4. **Custom OpenMP TRSM for tall-skinny B**  
   Stock MKL TRSM on `(1558 × 1e5)` underutilizes this CPU, but measured traffic alone does not establish a bandwidth limit. Deprioritize this now that the specialized GPU transform is ~0.06 s.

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

1. Integrate implemented host compact int3c → H2D panel → `df_whiten_f32` → resident B → compact GPU J.
2. Double-buffer panels so CPU int3c overlaps GPU upload/whitening.
3. Only then port int3c kernels (or call an existing GPU integral lib).

### F. Policy — smaller aux (easy to try, accuracy TBD)

Fewer `naux` → less int3c + TRSM + RAM. Try weaker aux / tighter lin-dep for AFM energy errors before a GPU project.

---

## Worth-it matrix (updated after thread experiment)

| Item | Effort | Likely win (PTCDA single geom) | Priority |
|------|--------|-------------------------------|----------|
| A Selective OMP in DF build | done | **~5% vs OMP=4**; large vs OMP=1 only | **done / hygiene** |
| B Layout / avoid assignment | med | ~0.2–1 s | P1 |
| **C Geom amortize (z-scan)** | med | **×N_geom** | **P0 product** |
| D Compact screened FP64 int3c | core done | ~0.1 s int3c + 30% downstream | integration |
| **E GPU whitening + resident B** | kernel done | Stage C ~1.35 s → ~0.12 s incl. first upload | **integration** |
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
- [x] Compact screened FP64 int3c C/OpenMP driver + exact parity.
- [x] Specialized streamed FP32 GPU whitening kernel (~9× generic GEMM).
- [x] Compact no-atomic GPU J unpack kernel.
- [ ] Integrate compact pair map, double-buffer pipeline, and resident B plan.
- [ ] P1: avoid host output assignment/first-touch in strict path.
- [ ] P0: geometry reuse / tip-freeze policy for z-scans.  
- [ ] P1: GPU f32 DF SCF — mixed-precision J or DIIS fix (oscillation at ‖g‖~1e-3; ~8 mHa offset)
- [ ] P1: end-to-end device-resident B profile (setup win only until SCF fixed)
- [ ] P1: strip-pipelined host int3c∥TRSM + optional f32 B.  
- [ ] P2: GPU int3c / fused pipeline; smaller aux study.

**Refs:** `pyscf/df/incore.py`, `pyscf/OpenCL/gpu_profiles.py` (`with_df_build_threads`), `pyscf/OpenCL/df_jk.py` (GPU J), `doc/df_storage_and_benchmark_hygiene.md`, **`doc/reports/DF_cderi_setup_and_hygiene.md`**, **`doc/reports/2026-07-SCF_setup_breakdown.md`**.
