# Accelerate pySCF for FDBM — SCF setup + GTO density-on-grid

**Goal:** Make DFT (pySCF) density generation for FDBM AFM competitive enough that GPU SCF wins are not eaten by setup + ρ(r) projection. Target: ρ-on-grid cost in the same ballpark as DFTB `project_density_dense` (tiled LCAO), and GPU SCF **setup ≪ one SCF cycle** (or clearly amortized across many geometry steps).

**Status:** setup cheap-wins landed (vectorized screen + bbox rmax, 2026-07-28); DF compact+GPU whiten kernels landed (2026-07-29) — **e2e A0 8.85 → A2 2.09 s** on PTCDA screened ([breakdown](../reports/2026-07-SCF_setup_breakdown.md)); harness integration open. **ρ_proj GPU prototype landed** (~0.10 s pentacene vs ~18 s numint) — wire into AFM still open.  
**Host:** RTX 3090. **Code SSOT:** `spammm/quantum/pySCF_utils-new.py` + local fork `/home/prokop/git/pyscf`.  
**Related:** `doc/reports/GTO_FDBM_grid_projection.md` (ρ report), `doc/AGENTS/notes/pyscf-gpu-scf.md`, `doc/Tasks/PerfBenchmark_FDBM.md`, fork `pyscf/OpenCL/` + `expamples_prokop/`.

---

## Timing vocabulary (do not confuse)

| Name | What it is | When paid | Bench column (2026-07-28) |
|------|------------|-----------|---------------------------|
| **Outer geometry step** | One nuclear geometry (MD step, opt step, CO z-point, …) | Once per geometry | not in table (single-geometry run) |
| **SCF job / run** | Build MF + one `mf.kernel()` to convergence at fixed geometry | Once per geometry (or warm-started reuse) | `setup` + `SCF` |
| **SCF setup** | Before first cycle: mol/DF build, XC grid plan, OpenCL buffers, `_cderi`, … | Once per job (ideally reused across geom if DF/plan allow) | **`setup`** |
| **SCF loop (total)** | All DIIS/SCF **cycles** inside `mf.kernel()` | Once per job | **`SCF`** (= total, **not** per cycle) |
| **SCF cycle** | One iteration inside the SCF loop (J/K/XC + DIIS update) | `n_cycles` times per job | `SCF / n_cycles` |
| **ρ projection** | Density matrix → ρ(r) on FDBM real-space grid | Once per geometry after SCF (Pauli/ES) | **`ρ_proj`** |
| **Disk I/O** | Writing `.npy` / `.cube` | optional | **excluded** from these benches |

**Outer vs inner (optimization / MD):**

```
for geom_step in optimization_or_MD:          # OUTER loop
    setup_or_reuse_mf(geom)                  # setup (amortize!)
    for scf_cycle in 1..n_cycles:            # INNER SCF loop
        update_density_matrices...
    rho = project_DM_to_grid(...)            # ρ_proj (today: slow for GTO)
    forces_or_FDBM(...)
```

Quote numbers with the row label above. Saying “SCF takes 4 s” without “total vs per cycle” is ambiguous.

---

## Benchmark snapshot (2026-07-28)

**Protocol:** single geometry; no ρ disk save; grid `step=0.1 Å`, `margin=5`, `z_extra=6`.  
pySCF: **PBE / def2-SVP**, DF, backends GPU (`production_radial_screened_splitk`) vs stock CPU.  
DFTB: **3ob-3-1**, `project_density_dense` only (no NA).  
`SCF` = wall of `mf.kernel()` / DFTB `run_scf` (+DFTB projector/HSD setup folded into DFTB SCF column).  
`setup` = `make_rks` + `apply_gpu_profile` (GPU) only.

| mol | method | N | nao | cycles | **setup** [s] | **SCF total** [s] | **≈ / cycle** [s] | **ρ_proj** [s] | total [s] |
|-----|--------|---|-----|--------|---------------|-------------------|-------------------|----------------|-----------|
| pentacene | DFTB 3ob | 36 | 102 | — | — | **0.16** | — | **0.02** | 0.18 |
| pentacene | pySCF GPU | 36 | 378 | 12 | **6.91** | **1.73** | **0.14** | **17.52** | 26.2 |
| pentacene | pySCF CPU | 36 | 378 | 13 | ~0 | **55.34** | **4.3** | **18.18** | 73.5 |
| PTCDA | DFTB 3ob | 38 | 128 | — | — | **0.15** | — | **0.02** | 0.17 |
| PTCDA | pySCF GPU | 38 | 460 | 19 | **10.11** | **3.88** | **0.20** | **24.38** | 38.4 |
| PTCDA | pySCF CPU | 38 | 460 | 17 | ~0 | **106.49** | **6.3** | **23.87** | 130.4 |

### Headline ratios (use carefully)

| Comparison | Metric | pentacene | PTCDA |
|------------|--------|-----------|-------|
| GPU vs CPU pySCF | **SCF total** | **32×** | **27×** |
| GPU vs CPU pySCF | **≈ per cycle** | ~30× | ~31× |
| GPU vs DFTB | SCF total | ~11× slower | ~26× slower |
| ρ_proj GPU-path vs DFTB | same grid | ~1000× slower | ~1000× slower |
| ρ_proj GPU vs CPU pySCF | both CPU `numint` | ~1× | ~1× |

**Update 2026-07-28 (fork projector, not yet in spammm AFM path):** pentacene FDBM box ρ_proj **multizeta ~0.10 s** vs CPU numint **17.7 s** (~170×); vs DFTB 0.02 s still ~5× slower (nao 378 vs 102). See `doc/reports/GTO_FDBM_grid_projection.md`.

**Interpretation:**

1. GPU acceleration of **XC/SCF cycles works** (~30× vs stock CPU on these mols).
2. **ρ(r) from DM dominated** the DFT→FDBM path in the snapshot (~18–24 s ≫ SCF). **Fork GPU tiled Hermite projector** now ~0.10 s on pentacene (same grid) — still need AFM wiring + PTCDA confirm.
3. **GPU setup was 7–10 s ≫ one SCF cycle** — profiled 2026-07-28: dominated by **Python screen CSR + O(G×N) rmax + DF `_cderi`**, not OpenCL. Cheap fixes cut setup to **~5 s** (DF residual); see Improvement 1.

**Caveat:** DFTB 3ob vs pySCF def2-SVP are **not** the same Hamiltonian / basis size (nao 100 vs 400). Speed vs DFTB is a product target, not a parity claim.

---

## Improvement 1 — Why is GPU SCF setup so expensive?

**USER expectation:** some overhead is fine; **setup should not exceed ~one SCF cycle** (~0.2 s here), unless it is clearly reused across many outer geometry steps.

**What setup does today** (`make_rks` → `apply_gpu_profile(..., setup=True)` in local `/home/prokop/git/pyscf`):

1. `mf.initialize_grids` — XC quadrature grid  
2. `setup_precomputed_gto` / `setup_xc_grid_gpu` — OpenCL XC plan, Hermite/radial tables, tiles  
3. `prepare_df_for_scf` — build **`_cderi`** (incore DF) + GPU DF-J buffers  

### Staged profile (2026-07-28, RTX 3090, PTCDA PBE/def2-SVP, `production_radial_screened_splitk`)

Reproduced cold-ish `apply_gpu_profile` ≈ **12–14 s** (task table 10.11 s); SCF **~4.3 s / 19 cycles / ~0.23 s/cyc** — matches table. **Setup is not GPU-bound.**

| Stage | Wall (before fix) | Where | Notes |
|-------|-------------------|-------|-------|
| **`build_gtile_atom_lists` (ref)** | **5.2–8.3 s** | **CPU Python** | Pure-Python tile loop + `list.extend` + per-call `np.clip` |
| **`rmax` O(G×N) exact** | **1.7–2.3 s** | **CPU NumPy** | Full `(ngrids×natm)` broadcast **only** to size Hermite tables |
| **DF `_cderi` incore** | **3–6 s** | **CPU libcint** | ~1.32 GB `float64`, naux≈1558 |
| `grids.build` | ~0.7–0.8 s | CPU | XC quadrature |
| Hermite tables (excl. rmax) | ~0.4 s | CPU | fine once rmax is cheap |
| OpenCL compile / split-K retile | ~0.1–0.2 s | GPU compile | cached — not the issue |
| `build_radial_on_grid_gpu` | **3–6 ms** | **GPU** | already good |

`setup_xc_grid_gpu` alone was ≈ **7.7 s** (≈5.2 s screen + ≈2.1 s rmax). OpenCL upload/radial is milliseconds.

### Geometry invariant vs dependent

| Piece | Cold cost | Per outer geom? | Reuse? |
|-------|-----------|-----------------|--------|
| OpenCL program + tile flags | 0.1–0.2 s | no | yes |
| Hermite radial **spline tables** (basis) | ~0.4 s after rmax fix | only if basis/species change | yes |
| XC **grids** | ~0.8 s | yes (atoms move) | rebuild |
| Screen CSR | was 5–8 s / now ~40 ms | yes | rebuild (cheap) |
| Radial R,dR buffers (~819 MB) | ~3 ms GPU | yes | rebuild |
| DF `_cderi` (~1.3 GB) | 3–6 s | **yes** | **must rebuild** for nuclear moves |

### Cheap fixes landed (2026-07-28) — switches, default = fast

**Code:** `pyscf/OpenCL/grid_screen.py`, `pyscf/OpenCL/xc_grid.py` (`_get_ao_hermite` / `setup_onthefly`).

| Fix | Switch | Default | Rollback / parity |
|-----|--------|---------|-------------------|
| Vectorized screen CSR | `backend='fast'\|'ref'` or env **`PYSCF_GRID_SCREEN`** | **`fast`** | `backend='ref'` or `PYSCF_GRID_SCREEN=ref`; `assert_screen_parity()` |
| Cheap Hermite `rmax_ang` | `rmax_mode='bbox'\|'corner'\|'exact'` or env **`PYSCF_RMAX_MODE`** | **`bbox`** | `rmax_mode='exact'` / `PYSCF_RMAX_MODE=exact` |

- **`build_gtile_atom_lists_ref`** — original pure-Python path (kept).  
- **`build_gtile_atom_lists_fast`** — NumPy mask + pair→gTile CSR (production uploads); optional `emit_gtile_pairs=True` for full gTile→pair parity.  
- **`estimate_rmax_ang`**: `bbox` = O(G+N) triangle bound about grid AABB center (PTCDA: 21.530 vs exact 21.509 Å); `exact` = legacy O(G·N).

**Parity (PTCDA, bit-identical CSR):** atom CSR + `pair_gtile_*` (+ optional `gtile_pair_*`) — **PASS**.  
**Bench screen:** ref **5245 ms** → fast **41 ms** (**~129×**).  
**End-to-end (isolated process, 2026-07-29):** screened path **8.85 → 3.17 s** (screen/rmax) → **2.09 s** (compact GPU DF prototype). OTF path **3.68 → 3.15 → 2.05 s**. Part tables + accuracy vs CPU DF: [`doc/reports/2026-07-SCF_setup_breakdown.md`](../reports/2026-07-SCF_setup_breakdown.md). Production still uses CPU DF+upload (A1/B1); A2 not wired. SCF cycle unchanged (~0.2 s/cyc).

**Selective DF OMP bump** (`with_df_build_threads`, 2026-07-28): OMP=1→8 helps a lot; **OMP=4→8 only ~5%** — **not satisfactory** as sole fix. How-to: [`doc/reports/DF_cderi_setup_and_hygiene.md`](../reports/DF_cderi_setup_and_hygiene.md); task: [`Accelerate_DF_cderi_setup.md`](Accelerate_DF_cderi_setup.md).

### Tasks

- [x] Stage-profile setup (grid / Hermite / screen / DF / GPU upload) — see table above.
- [x] Compare setup vs SCF cycle; list geometry-invariant vs dependent.
- [x] Cheap wins: vectorized screen + bbox rmax behind switches (default fast); parity vs ref.
- [ ] Instrument `apply_gpu_profile` one-liner sub-timers (grid, XC setup, DF).
- [x] Selective DF build threads (`with_df_build_threads`) — landed; **~5% vs OMP=4 (unsatisfactory)**; see [`Accelerate_DF_cderi_setup.md`](Accelerate_DF_cderi_setup.md) for GPU/OpenMP algorithm next steps.
- [ ] For **outer geometry loops**: DF **reuse / tip-freeze** (highest product win) — DF task §C.
- [ ] Target: **setup ≤ 1× mean SCF cycle** — still fail (~2 s prototype vs ~0.2 s/cyc); need harness + amortize.
- [ ] Check we are not forcing expensive DF path when unnecessary for AFM tol.

**Refs:** `pyscf/OpenCL/gpu_profiles.py` (`apply_gpu_profile`), `pyscf/OpenCL/grid_screen.py`, `doc/df_storage_and_benchmark_hygiene.md` (fork), `spammm/quantum/pySCF_utils-new.py`.

---

## Improvement 2 — Project pySCF DM → ρ as fast as DFTB (tiled LCAO)

**Report (SSOT for this work):** [`doc/reports/GTO_FDBM_grid_projection.md`](../reports/GTO_FDBM_grid_projection.md)

### Today (bottleneck → prototype)

`AFM_utils.get_density_from_pyscf` still uses stock **CPU** `numint` in spammm (~18–24 s).  
**In-fork GPU path** (`grid_gto.py` / `gto_grid.cl`) projects the same FDBM box in **~0.10 s** (pentacene) after GPU task build — not yet wired into AFM.

### Desired

Same methodology as DFTB density projection:

- Spatial **tiles / boxes** of grid points  
- Atoms (or shells) that contribute to a tile loaded to local memory  
- Screen far contributions (radial cutoffs)  
- Dense DM contraction on GPU  

In principle still fast: cost scales with **active shells × tile points**, not global `npts × nao` if tiling + screening work.

---

### Challenges (def2-SVP / multi-ζ vs DFTB STO) — decide before coding

**C1. Shell model: `ish = l` is wrong for GTO**

`LCAO_grid.cl` `eval_atom_orbitals` assumes **one radial per angular momentum**:
`for ish in 0..max_shells: l = ish; R = table[species, ish]; m = -l..l`.

def2-SVP (C atom) is **not** that:

| | DFTB 3ob-like | def2-SVP (C) |
|--|---------------|--------------|
| shells | 1×s + 1×p (+d) | **3×s + 2×p + 1×d** (6 contracted shells) |
| AOs / C | 4 | **14** |
| radial tables / atom | 2–3 | **6 independent contracted R(r)** |

Blind reuse of `project_density_dense` will silently mis-map AOs. Need shell list = **basis shells** (PySCF `nbas` channels), not `l`.

**C2. Angular factorization / AO ordering**

| Path | Radial × angular | AO order must match DM |
|------|------------------|------------------------|
| DFTB `LCAO_grid` | `R_l(r) × Y_lm(r̂)` real tesseral | Fireball `[s,py,pz,px]` / OpenCL swizzle |
| PySCF Hermite XC | contracted `R(r) × x^a y^b z^c` → **cart2sph** | libcint spherical `nao` |
| PySCF `numint` ref | libcint GTO | same |

FDBM ρ must match **spherical DM from RKS** (default). Prefer either:
- Hermite Cartesian + existing `c2s`, or
- evaluate spherical Y_lm but with **PySCF m-order**, not Fireball.

**C3. Local-memory / tile capacity**

Dense tile kernel evaluates all atom-pair φ_μ φ_ν on the block. Registers / `__local` grow with AOs/atom:

- DFTB: ~4 AOs/atom → φ buffer tiny  
- def2-SVP: ~14 (C/O), ~5 (H) → larger φ + larger DM subblocks  
- PTCDA: `nao≈460` vs DFTB `≈128` → full DM still OK on GPU (~0.8 MB f32), but **atoms-per-tile × AOs-per-atom** must stay in local mem budget (`nMaxAtom`, `MAX_ORBS`)

May need **shell-level** (not only atom-level) screening: steep core s (α~10³) dies in ~0.3 Å; diffuse s (α~0.13) lives ~5–8 Å.

**C4. XC Hermite path ≠ FDBM uniform grid (inventory answer)**

Existing GPU ρ (`rho_gga_*` in `kernels.cl` / `XCGridPlan`) is for **Becke XC quadrature**, not FDBM Cartesian voxels. It already:

- handles multi-ζ via `MappedHermiteRadialBasis` (one radial channel per contracted shell)  
- tables are tiny (~0.08 MB for C+O+H demo; production `du=0.02`)  
- does **not** emit a full molecular cube on a regular Å lattice  

→ Reuse **radial tables + AO eval helpers**; write a **new tiled projector** for uniform grids. Do not point FDBM at `nr_rks_*`.

**C5. Host glue**

`Grid_dftb.py` depends on `spammm.utils.OpenCLBase`. In-fork OpenCL uses `pyscf.OpenCL.get_ctx/get_queue/get_prg`. Either thin adapter or new `Grid_gto.py` using fork init. Units: DFTB Å vs PySCF Bohr internally — pick one and convert once.

---

### Option A — Direct GTO on GPU

Per shell: `R(r) = Σ_k c_k exp(-α_k r²)` then × angular (cart or sph).

| Pros | Cons |
|------|------|
| No radial table setup | Many primitives × voxels; steep α blows float32 near nucleus |
| Exact (up to f32) | Hot path heavier than 1 Hermite eval |
| Simple parity vs libcint | Reimplements what we already spline-fitted |

Good for **micro-parity** / debug; unlikely to beat splines on 6×10⁶ voxels.

### Option B — Splines (recommended)

**Already done in-fork:** `hermite_spline.py` / `MappedHermiteRadialBasis` / `kernels.cl` Hermite eval — fitted **contracted** `R(r)=Σ c_k exp(-α r²)` on mapped log-u grid (cubic production; quintic studied).

DFTB path also uses splines (different formula: cubic B-spline `(wf,d2)` on uniform Δr). Same idea: **precompute radial once per species/shell, interpolate in hot loop**.

| Pros | Cons |
|------|------|
| Hot path = 1 spline + angular (DFTB-proven) | Setup tables (ms; amortize; tables already built for GPU SCF) |
| Multi-ζ already in Hermite channel list | Need GTO-aware kernel (not `ish=l`) |
| Density-only → no ∇R; cubic f32 fine | Must fix AO order + cutoffs |

**Recommendation:** Option B (Hermite splines) + tiled projector. Steal **tiling/task graph** from `LCAO_grid.cl`; replace shell model with Hermite channels + Cartesian/`c2s`.

**Implemented prototype (both scheduling modes):**

| Mode | What | Local φ | Notes |
|------|------|---------|-------|
| `multizeta` | one pass, all shells | `MAX_AO_ATOM=32` | simplest; best wall on H2O |
| `split_zeta` | same-rank SZ passes + cross-rank (×2 D_rs) | `MAX_AO_ATOM=16` / `MAX_AO_SPLIT=16` | more launches; lower φ footprint; must include **cross** terms |

def2-SVP O has **3** s ranks → split does 3 same + 3 cross passes (not just “double”).


---

### Assets already nearby

| Asset | Role |
|-------|------|
| `pyscf/OpenCL/LCAO_grid.cl` + `Grid_dftb.project_density_dense` | DFTB STO tiled/dense projector (reference speed + tile algorithm) |
| `hermite_spline.py` / `radial_hermite.py` / `ao_hermite.py` | Multi-ζ contracted GTO radial tables + cart→sph |
| `kernels.cl` Hermite AO / `rho_gga_*` | XC-grid ρ (algorithmic patterns; wrong grid for FDBM) |
| `expamples_prokop/test_opencl_xc_rho_precomp.py` etc. | ρ benches inside XC pipeline |

### Tasks

- [x] Inventory: XC Hermite/rho GPU path is **XC quadrature only** — not FDBM uniform cube; tables/AO helpers are reusable.
- [x] Prototype both modes in-fork:
  - `pyscf/OpenCL/gto_grid.cl` — tiled Hermite Cartesian projector (`project_density_gto`, `project_density_gto_cross`)
  - `pyscf/OpenCL/grid_gto.py` — `GTOGridProjector.project_multizeta` / `project_split_zeta`
  - `expamples_prokop/test_gto_grid_rho.py` — parity + slice plot → `debug/gto_grid_rho/`
- [x] H2O / def2-SVP parity (2026-07-28): both modes vs `numint` max|Δ| ~1e-5 on 0.4 Bohr grid; multi vs split ~1e-6; densities look correct.
- [x] **Pentacene** FDBM grid (2026-07-28): `step=0.1 Å`, `margin=5`, `z_extra=6`, npts≈5.84e6, def2-SVP, minao DM, OMP=4:
  | path | wall [s] | tasks | h2d | density ker | max\|Δ\| |
  |------|----------|-------|-----|-------------|---------|
  | CPU `numint` | **17.66** | — | — | — | — |
  | **multizeta** (GPU boxes) | **0.10** | 5 ms | 0.2 ms | **66 ms** | ~1e-5 sample |
  | split_zeta (GPU boxes) | **0.11** | 21 ms | 0.6 ms | **63 ms** | ~1e-5 sample |
  Earlier 5 s wall was **CPU** `build_tasks` (naive O(n_blocks×natoms) Python), **not** density kernel. Compile/Hermite tables = startup only. Now GPU task build like DFTB.
- [x] Report: `doc/reports/GTO_FDBM_grid_projection.md`; topical audit section; OpenCL README.
- [ ] Wire into `get_density_from_pyscf` / spammm AFM (GPU path + numint fallback).
- [ ] PTCDA full-grid bench (same FDBM protocol).
- [ ] Persistent buffers; optional reuse of SCF Hermite tables; per-shell rcut.

---

## Acceptance / reporting rules

When publishing new numbers, always state:

1. **setup** vs **SCF total** vs **SCF / cycle** vs **ρ_proj** vs **outer geom count**  
2. Basis / XC / grid / device  
3. Whether DF/XC plans were cold or warm  
4. Whether ρ path is CPU `numint` or GPU tiled GTO  

Do **not** mark this task done until USER confirms benches after the two improvements.

---

## Suggested order of work

1. **Setup profiling** — done (2026-07-28); cheap screen+rmax landed; **DF amortize** next for z-scans.  
2. **GTO tiled ρ projector** — prototype + GPU boxes done; **AFM wire + PTCDA** next. Report: `doc/reports/GTO_FDBM_grid_projection.md`.  
3. Re-run the headline table (ρ_proj column) + multi-geometry z-scan amortization demo (e.g. 10 CO heights, one setup).
