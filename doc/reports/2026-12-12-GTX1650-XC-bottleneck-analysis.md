---
type: BenchmarkReport
title: GTX 1650 XC stage re-benchmark and bottleneck analysis (benzene/pentacene/PTCDA)
description: Corrected same-grid per-stage GPU XC timings on GTX 1650 laptop; kernel-level bottleneck breakdown of rho (project) and vmat (assemble); input for further optimization ideas
tags: [opencl, dft, xc, gpu, gtx1650, benchmark, bottleneck, analysis]
timestamp: 2026-12-12
---

# GTX 1650 XC re-benchmark + bottleneck analysis

**Purpose:** detailed stage breakdown of the GPU XC pipeline on the weak laptop GPU, as input for proposing *new* algorithmic improvements. Scope: small molecules (<100 atoms), RKS/PBE, density fitting, frozen-core-relevant regime. Raw logs: `debug/rerun1650/`.

**Driver:** `expamples_prokop/profile_xc_stages_benzene.py` (fixed, see §1) · splits sweep `/tmp/splitk_sweep.py`-style driver in `debug/rerun1650/splitk_sweep.log` · CPU smallDFT bench `debug/rerun1650/cpu_small_bench.log`.

---

## 0. Executive summary

| Finding | Consequence |
|---------|-------------|
| **Benchmark bug fixed:** GPU rows previously ran on level-**3** grids while CPU ref ran level-2 | All prior 1650 GPU/CPU ratios were pessimistic for GPU by ~1.4×; errors cross-contaminated |
| Best GPU path on 1650 is now **`production_radial_screened_splitk`** at every size | benzene **27 ms**, pentacene **381 ms**, PTCDA **550 ms** per XC call |
| **GPU now beats CPU on PTCDA even on the GTX 1650**: 550 ms vs CPU smallDFT cache (4 thr) **870 ms**, vs NumInt OMP1 4879 ms | Reverses the 2026-07-17 verdict ("CPU cache still wins"); due to split-K screened vmat + same-grid measurement |
| Cost structure at all sizes: **vmat ≈ 60–65 %, rho ≈ 35 %, PBE+reduce ≈ 0.2 %, host/PCIe ≈ 1 %** | Confirms the user's hypothesis: the project (DM→ρ on grid) and assemble (wv→vmat) operations are the whole game |
| vmat kernel is a **serial scalar reduction** with zero ILP, ~32 % lane utilization (MAX_AO_ATOM=16 padding), and redundant global re-reads of radial tables (~10 GB effective traffic on PTCDA vs ~1 GB table size) | Main optimization target; several untried structural fixes listed in §6 |
| Setup cost (1.5–6 s per profile incl. compile) dominates single-geometry jobs | Matters for scan workflows; compile cache / persistent plans |

---

## 1. Methodology and the grid-level benchmark bug

`run_gpu()` in the stage driver built a fresh `dft.RKS(mol)` whose `grids` default to **level 3**, and never attached the driver's level-2 grid object. `apply_gpu_profile` → `mf.initialize_grids` then built level-3 grids (benzene: 143,560 pts instead of 99,480, +44 %). The CPU reference row used the driver's level-2 grids. This affected the 2026-07-17 1650 report and the first pass of this rerun.

**Fix (now in driver):** `mf.grids = grids` before `apply_gpu_profile` — both CPU and GPU use the identical grid object.

Side effect on parity numbers: cross-grid |vxc| comparison inflated apparent errors (benzene random-DM showed 2.17e-3). Same-grid errors are back to documented values (3.7e-5 benzene, 6.9e-5 PTCDA with the random DM; **1.7e-6 with a physical minao DM** — the random DM amplifies intermediate magnitudes and is a worst-case, not production-representative).

**Protocol:** benzene/pentacene/PTCDA, 6-31g, grid level 2, PBE, random symmetric DM (seed 42, same for all rows), warm + 1 profiled call, `OMP_NUM_THREADS=1`, wall = `queue.finish()` bracketed, CL = OpenCL event sums. Machine: i5-12500H, GTX 1650 (14 CU, 48 KiB local/CU, ~4 GB, driver 530.41.03, CUDA 12.1 OpenCL), 15 GiB RAM.

System sizes:

| mol | natm | nao (cart ncart) | ngrids |
|-----|-----:|------:|-------:|
| benzene | 12 | 66 | 99,480 |
| pentacene | 36 | 226 | 321,784 |
| PTCDA | 38 | 286 | 379,216 |

---

## 2. Corrected per-stage timings (ms per veff XC call)

### Benzene

| method | gpuCL | rho_cl | vmat_cl | xc+reduce | host | \|vxc\| |
|--------|------:|-------:|--------:|-----:|-----:|--------:|
| CPU libxc (OMP1) | — | — | — | — | 153.5 | ref |
| OTF cubic | 76.2 | 22.4 | 53.2 | 0.4 | 0.5 | 3.68e-05 |
| OTF quintic | 47.7 | 14.1 | 33.1 | 0.3 | 0.4 | 3.70e-05 |
| Radial precomp | 59.2 | 16.3 | 42.7 | 0.3 | 0.4 | 3.68e-05 |
| OTF ρ + rad vmat | 55.6 | 13.8 | 41.4 | 0.3 | 0.4 | 3.68e-05 |
| OTF ρ + rad vmat splitK | 49.7 | 13.6 | 35.7 | 0.3 | 0.4 | 3.71e-05 |
| Radial screened | 34.2 | 10.3 | 23.5 | 0.3 | 0.3 | 3.68e-05 |
| **Radial screened splitK** | **27.2** | **9.8** | **17.0** | 0.3 | 0.4 | 3.72e-05 |

### Pentacene

| method | gpuCL | rho_cl | vmat_cl | \|vxc\| |
|--------|------:|-------:|--------:|--------:|
| CPU libxc (OMP1) | 2317 | — | — | ref |
| OTF cubic | 1334.6 | 551.2 | 781.3 | 2.44e-06 |
| Radial precomp | 1832.9 | 636.1 | 1195.9 | 2.46e-06 |
| OTF ρ + rad vmat splitK | 1717.0 | 589.1 | 1125.7 | 2.03e-06 |
| Radial screened | 908.8 | 299.2 | 598.7 | 2.44e-06 |
| **Radial screened splitK** | **381.2** | **141.7** | **237.1** | 2.03e-06 |

(Note: pentacene same-grid |vxc| ~2e-06 — much better than the cross-grid 9.4e-04 seen before the fix.)

### PTCDA

| method | gpuCL | rho_cl | vmat_cl | \|vxc\| |
|--------|------:|-------:|--------:|--------:|
| CPU libxc (OMP1) | 4879 | — | — | ref |
| OTF cubic | 2120.5 | 921.0 | 1196.7 | 6.92e-05 |
| OTF quintic | 2126.4 | 919.5 | 1204.2 | 6.82e-05 |
| Radial precomp | 2811.3 | 1071.3 | 1738.9 | 6.92e-05 |
| OTF ρ + rad vmat | 2678.8 | 933.0 | 1742.9 | 6.92e-05 |
| OTF ρ + rad vmat splitK | 2901.0 | 941.5 | 1956.6 | 6.94e-05 |
| Radial screened | 865.3 | 208.2 | 654.0 | 6.92e-05 |
| **Radial screened splitK** | **550.5** | **200.9** | **346.3** | 6.95e-05 |

### Stage shares (best path)

| mol | rho | vmat | PBE+reduce | dm_cart + host + D2H |
|-----|----:|-----:|-----------:|---------------------:|
| benzene | 36 % | 62 % | 1 % | ~1.5 % |
| pentacene | 37 % | 62 % | 0.3 % | ~1 % |
| PTCDA | 36 % | 63 % | 0.2 % | ~1 % |

**PBE evaluation and all host/PCIe overheads are noise.** The XC problem *is* rho+vmat.

---

## 3. GPU vs CPU on this machine (same molecule, same grids)

CPU smallDFT (C/OpenMP kernels, `debug/rerun1650/cpu_small_bench.log`):

| mol | NumInt 1 thr | smallDFT cache 1 thr | smallDFT cache **4 thr** | smallDFT stream 4 thr | **GPU best (1 host thread)** |
|-----|------------:|--------------------:|-----------------------:|--------------------:|----------------------------:|
| benzene | 153–173 | 75.5 | **39.2** | 74.4 | **27.2** |
| PTCDA | 4415–4879 | 2859.9 | **869.7** | 1080.1 | **550.5** |

GPU speedup of best path:

| mol | vs NumInt 1 thr | vs smallDFT cache 4 thr |
|-----|----------------:|------------------------:|
| benzene | ~5.7× | ~1.4× |
| pentacene | ~6.1× | — (not measured; est. ~1.3–1.5×) |
| PTCDA | **~8.9×** | **~1.6×** |

**Verdict update:** the 2026-07-17 conclusion "CPU smallDFT cache still wins on this laptop" is superseded — the split-K screened vmat (developed after that report, tuned on the 3090) plus the same-grid correction puts GPU XC ahead even on the GTX 1650. The margin is small (1.4–1.6×), so any further vmat improvement directly widens it. Caveat: CPU smallDFT uses 4 cores; GPU uses 1 host thread + a 35 W GPU.

### Split-K `vmat_grid_splits` sweep on 1650 (WGS_VMAT=64 when splits>1)

| splits | benzene total | PTCDA total | PTCDA rho | PTCDA vmat |
|-------:|--------------:|------------:|----------:|-----------:|
| 1 | 82.8 | 1198.7 | 398.5 | 789.2 |
| 2 | 65.6 | 1066.9 | 384.6 | 670.9 |
| 4 | 64.1 | 958.1 | 413.5 | 533.1 |
| **8** | **29.9** | **550.8** | 200.9 | 346.9 |
| **16** | **29.3** | **551.2** | 200.2 | 347.9 |
| 32 | 29.3 | 551.8 | 200.2 | 348.5 |
| 64 | 68.9 | 556.5 | 201.6 | 351.8 |

Readout: (a) optimum is a wide plateau at splits 8–32 — current default 16 is fine on the 1650; (b) splits=64 hurts benzene (reduce/launch overhead, tiny molecule); (c) **anomaly:** rho is ~2× slower for splits ≤ 4 than for splits ≥ 8 although rho does not depend on splits — suspected GPU clock/power-state artifacts or compile-flag side effects (NATILE forced to 1 when splitk_wgs=64); not yet diagnosed, worth one controlled re-run. The splits ≤ 4 totals should be treated with suspicion; the splits ≥ 8 plateau is consistent with the stage-driver numbers.

---

## 4. Scaling with system size (best path, level-2 grids)

| mol | natm | ngrids | pair-tiles (est.) | rho ms | vmat ms | total ms |
|-----|-----:|-------:|------------------:|-------:|--------:|---------:|
| benzene | 12 | 99k | ~0.11 M | 9.8 | 17.0 | 27.2 |
| pentacene | 36 | 322k | ~1.2 M | 141.7 | 237.1 | 381.2 |
| PTCDA | 38 | 379k | ~1.5 M | 200.9 | 346.3 | 550.5 |

- rho and vmat scale ~linearly with **screened pair×tile count** (benzene→PTCDA ratio ~13× in pair-tiles, ~14–20× in time), confirming screening controls the asymptotics. Benzene is nearly dense (na_mean ≈ 11.5/12 atoms per tile); PTCDA screening cuts atom pairs by **5.8×** (npair_mean ≈ 248 vs 1444 dense per tile).
- The transition benzene→pentacene is superlinear in wall (27→381 ms) because benzene goes from dense-ish to sparse regime; within the sparse regime (pentacene→PTCDA) scaling is ~linear in pair-tiles.
- Per-pair-tile cost is roughly constant ⇒ the kernels are **throughput-limited, not latency-limited, in the screened regime**; wins must come from less work per pair-tile or better execution efficiency of that work.

---

## 5. Kernel anatomy — where the time goes inside rho and vmat

Compile constants (production): `NPTILE=64` grid pts/tile, `MAX_SHELL=6`, `MAX_AO_ATOM=16` (padding!), `WGS_VMAT=64` (splitk screened), `splits=16`. GPU: 14 CUs, ~128 GB/s DRAM, ~1 MiB L2, FP32.

### 5.1 rho — `rho_gga_radial_screened` (grid-tile-centric, one WG per 64-pt tile)

```
for ja in atoms_active_in_tile:        # ~21 of 38 on PTCDA
    load R_j, dR_j tile into __local (wfRj/dwfRj)   # shared across ia loop  ✔ good
    for ia in atoms_active_in_tile, ia <= ja:
        Ri[s], dRi[s] = rad_val/rad_dr[ir*ngrids + g]  # GLOBAL re-read, private per thread
        load dm block (ia,ja) into __local
        contract: rho/gx/gy/gz += scale * radial×angular×dm contraction
```

Cost structure per pair per grid point:
- **Redundant global traffic:** atom ia's radial values are re-read from DRAM for *every* ja (~na_mean ≈ 21× redundancy). Only ja's data is reused via `__local`. The ia-loop is not blocked in local memory because all-atoms-at-once would need ~na×NPTILE×MAX_SHELL×2×4 B ≈ 64 KiB > 48 KiB — but a **partial ia-block (4–8 atoms) would fit** and cut traffic proportionally. **Untried.**
- **Arithmetic:** per pair, shells×shells contraction with Cartesian unfold — moderately FLOP-heavy; Hermite already precomputed (gather, no spline math in hot loop).

### 5.2 vmat — `vmat_gga_radial_screened_pair_splitk` (pair-centric, one WG per (ia,ja)×split)

```
for gTile in pair's CSR tile list (sharded by split):   # mean ~2600 tiles/pair / 16 splits
    fill phase: each thread computes aowI[ip][0..nia] (wv-weighted AO of atom i)
                and aoJ[ip][0..nja] into __local        # reads rad_val/rad_dr from DRAM
    accumulate: for each (a,b) padded slot:
        s = 0; for ip in 0..63: s += aowI[ip][a]*aoJ[ip][b]   # SERIAL scalar reduction
        acc[t] += s
```

Identified inefficiencies (quantitative estimates, PTCDA):

1. **Serial inner reduction, no ILP.** `s +=` is a 64-iteration serial dependency chain (2 local loads + 1 FMA per iter). With ~4–10 cycle effective latency per iteration and little other work to overlap, this is latency-bound inside the loop. Unrolling with 2–4 independent partial sums or float4 vectorization is **untried**.
2. **Padding waste:** `MAX_AO_ATOM=16` ⇒ PAIR_BLK_SIZE=256 slots, but real C–C pair in 6-31g is nia×nja = 9×9 = 81 active (32 %); C–H pairs 9×2 = 18 (7 %). Roughly 2/3 of the reduction threads are masked off but the loop structure still costs the fill+barrier. Compacting tiles to actual max shells or templating on (nia,nja) classes is **untried** (noted in older roadmaps as "compact AO tiles").
3. **Redundant global radial traffic:** rad_val+rad_dr for PTCDA is ~0.7–1 GB (channels×ngrids×4 B×2) — far beyond the ~1 MiB L2, so every re-read hits DRAM. Per pair-tile the fill phase pulls ~7 KB; summed over ~1.5 M screened pair-tiles ⇒ **~10 GB effective DRAM traffic per vmat call**, lower-bounding vmat at ~80 ms at 128 GB/s even with perfect overlap. Measured vmat is 346 ms ⇒ also latency/instruction-bound on top. Key structural point: pairs (ia,ja) and (ja,ia) re-read the *same* atom data, and neighboring pairs share atom ia — traffic could be cut several× by:
   - **merged (ia,ja)+(ja,ia) WGs** computing both one-sided blocks in one pass (the upper-triangle skip was correctly reverted because vmat is one-sided — but merging both directions into one WG keeps correctness while halving traffic). **Untried.**
   - **grid-tile-centric vmat** (transpose of current structure: WG per grid tile, loop over the tile's active pairs, atom data loaded once per atom per tile instead of once per pair). This mirrors what the rho kernel already does and reduces the atom-data reload factor from ~na per atom to 1. **Untried** — the most promising structural rewrite.
4. **Split-K reduce is negligible** (0.05 ms) — splitting is essentially free parallelism; don't hesitate to use it.
5. **Local-memory traffic in accumulate** ~131 KB per pair-tile (256 slots × 64 ip × 2 × 4 B) — after fixing redundancy, the inner loop becomes local-bandwidth/instruction bound; vectorized float4 reads of aowI/aoJ (contiguous in a,b) would cut instruction count ~4×.

### 5.3 What is NOT worth optimizing

- PBE + reductions: ≤ 1 ms everywhere.
- host H2D/D2H/dm_cart: 1–4 ms total, ~1 %.
- vmat D2H: 2–4 ms.
- diag/DIIS/eig in SCF: few ms.

### 5.4 One-time setup (per geometry, outside SCF loop)

| mol | screened splitK setup |
|-----|----------------------:|
| benzene | ~0.23 s |
| pentacene | ~2.0 s |
| PTCDA | ~5.9 s (incl. force-rebuild compile; warm-cache reruns ~4 s) |

Setup is dominated by kernel compile + Hermite/radial table build + screen CSR + radial R,dR projection on grid. For single-point calcs this dwarfs one SCF cycle; for scans/MD it amortizes. Radial projection `build_radial_on_grid_tiled` writes the ~0.7–1 GB rad tables — itself a memory-bandwidth job worth profiling separately (setup breakdown not measured here; see `doc/reports/2026-07-SCF_setup_breakdown.md` for the 3090 equivalents).

---

## 6. Ranked bottleneck list + untried improvement ideas (for external analysis)

Context constraints: molecules <100 atoms, density fitting (J is already fast/on-GPU or small), frozen core (shrinks nao, helps vmat quadratically), production accuracy must keep |vxc| within f32 band (~1e-5 physical DM) and SCF converging at conv_tol 1e-8.

| # | Bottleneck | Evidence | Untried idea | Expected gain |
|---|-----------|----------|--------------|---------------|
| 1 | vmat redundant radial re-reads (~10 GB/call effective vs ~1 GB table) | §5.2 traffic estimate; vmat 4× above DRAM roofline | **grid-tile-centric vmat** (mirror rho structure) or **merged (ia,ja)+(ja,ia) WGs** | 2–5× on vmat |
| 2 | vmat inner serial reduction, no ILP | §5.2 loop anatomy | unroll ip by 4 w/ independent accumulators; float4 vectorize a/b-contiguous loads | 1.5–3× on vmat |
| 3 | MAX_AO_ATOM=16 padding: ~32 % (C–C) to 7 % (C–H) lane utilization | nia×nja vs 256 slots | compact tiles per (nia,nja) class; or pad to real max (9 for 6-31g) not 16 | up to 1.5× |
| 4 | rho re-reads Ri per ja (~21× redundancy) | §5.1 | block ia-loop in __local (4–8 atoms fit in 48 KiB) | 1.5–2× on rho |
| 5 | Screening granularity is per-atom (rcut = max shell); diffuse tails keep na_mean high | screen stats | per-shell/per-channel rcut; tighter screen_eps with parity scan | size-dependent, up to 2× on large mols |
| 6 | f32 bandwidth ceiling | rad tables are f32 | f16/bf16 radial storage or compressed Hermite coefficients (recompute from tiny spline table instead of storing R on every grid point — the OTF hybrid) | ~2× traffic cut |
| 7 | splits≤4 rho anomaly (clock or compile-flag artifact) | §3 sweep | controlled re-run with fixed clocks; investigate NATILE side effect | hygiene |
| 8 | setup ~2–6 s per geometry | §5.4 | binary cache reuse across processes; persistent rad buffers; geometry-update-in-place for scans | workflow-level |
| 9 | vmat lane count WGS=64 (2 warps/WG) — occupancy per WG low, though many WGs | launch dims | test WGS=128/256 for screened splitk on 1650 (sweep exists but only 3090-refined) | unknown, cheap to test |

Ideas already **tried and rejected** (do not re-propose): upper-triangle vmat skip (breaks parity — vmat is one-sided), VMAT_NPSUB sub-tiling (regression), NATILE=4/large tiles (48 KiB local wall), split-K without screening (no win on 1650), f32 GPU DF-J for tight energies (~8 mHa offset, oscillates).

---

## 7. Which documents to read for full context

Ordered by relevance for analyzing the rho/vmat bottleneck:

1. **`doc/opencl_xc_architecture.md`** — array layouts, memory budgets, OTF vs precomp tradeoffs (the big picture)
2. **`doc/opencl-kernel-cookbook.md`** — kernel design rules: gather/scatter, tiling, local memory patterns
3. **`doc/OpenCL_rho_vmat_how_it_works.md`** — how GPU XC hooks into `get_veff`/`XCGridPlan`
4. **`doc/OpenCL_XC_execution.md`** — one SCF cycle anatomy: what runs once vs every cycle
5. **`doc/reports/rho_vmat_vxc_GPU_optimization.report.md`** — the master 10-part optimization arc (what was tried and why)
6. **`doc/reports/GPU_screened_splitk_2026-07-17.md`** — screened split-K kernels session incl. the reverted upper-triangle experiment (important negative result)
7. **`doc/reports/GPU_1650_lessons_2026-07-17.md`** — private-memory spills, hardware constraints of this laptop
8. **`doc/reports/GPU_optimixation_experience.md`** — accumulated GPU lessons from the benzene arc
9. **`doc/opencl_gpu_paths_cookbook.md`** — profile knobs (rho_mode/vmat_mode/splits/tiles)
10. **`doc/opencl_rho_precomp_layout.md`** — memory layout of the radial-precomp projection
11. **`doc/quintic_hermite_spline.md`** — cubic vs quintic radial spline tradeoffs
12. **`doc/reports/acceptance_2026-07-11.md`** — large-mol Amdahl analysis on the 3090 (CPU/GPU full SCF)
13. **`doc/reports/2026-07-SCF_setup_breakdown.md`** — setup cost breakdown, DF-J accuracy envelope
14. **`doc/smallDFT_cpu_path.md`** + `doc/reports/CPU_benchmark.md` — the CPU comparison path

Kernel source: `pyscf/OpenCL/kernels.cl` — `rho_gga_radial_screened` (~line 3328), `vmat_gga_radial_screened_pair` (~3668), `vmat_gga_radial_screened_pair_splitk` (~3761), helpers `fill_atom_aow_gga_radial_precomp`, `contract_rho_pair_gga_radial_precomp`. Host wiring: `pyscf/OpenCL/xc_grid.py` (`setup_onthefly`), `pyscf/OpenCL/grid_screen.py` (screening CSR), `pyscf/OpenCL/tile_config.py` (compile-time tile constants), `pyscf/OpenCL/gpu_profiles.py` (named profiles).

---

## 8. Reproduce

```bash
# stage tables (fixed driver — same grids for CPU and GPU rows)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/prokop/git/pyscf \
  python3 -u expamples_prokop/profile_xc_stages_benzene.py --mol PTCDA --basis 6-31g --grid-level 2

# CPU smallDFT comparison — see /tmp/cpu_small_bench.py copy in debug/rerun1650/
# splits sweep — debug/rerun1650/splitk_sweep.log
```

Logs: `debug/rerun1650/{benzene,pentacene,PTCDA}_stages_fixed.log`, `cpu_small_bench.log`, `splitk_sweep.log`.

---

## 9. Relationship to the DF/frozen-core production context

- With density fitting, J is ~50–75 ms/cycle on CPU incore for PTCDA and ~11–20 ms on GPU — already minor next to 550 ms XC. If vmat improvements land (target ~150–250 ms total XC), DF-J becomes the next bottleneck at ~10 % level, then grid build/eval_ao.
- Frozen core does not reduce grid work directly, but shrinks nao ⇒ vmat assembly writes scale ncart² (output) though the pair loop scales with atoms, not electrons. For the small molecules here frozen core is a minor factor; it matters for the DF side and diagonalization.
- The FDBM uniform-grid density projection (`pyscf/OpenCL/grid_gto.py`, ~170× vs numint) is a *different* grid problem but shares the Hermite radial machinery — improvements in radial-table handling (idea #6) transfer.
