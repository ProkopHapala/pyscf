---
type: Report
title: GTO density on FDBM uniform grid (tiled Hermite)
description: GPU projector for pySCF DM → ρ(r) on Cartesian voxels; multi-ζ vs split-ζ; GPU task build; pentacene ~170× vs numint
tags: [opencl, gto, fdbm, density, hermite, grid, lcao]
timestamp: 2026-07-28
---

# GTO density → FDBM uniform grid (tiled Hermite)

**Code:** `pyscf/OpenCL/grid_gto.py`, `pyscf/OpenCL/gto_grid.cl`  
**Test / plots:** `expamples_prokop/test_gto_grid_rho.py` → `debug/gto_grid_rho/`  
**Task:** [`doc/tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md) (Improvement 2)  
**Topical audit:** [`doc/topical_audit.md`](../topical_audit.md) § FDBM GTO density  
**Host:** RTX 3090 · **Date:** 2026-07-28

---

## 1. Summary

FDBM AFM needs the electronic density ρ on a **regular Cartesian lattice** (Å step, large vacuum margin), not Becke XC quadrature grids. In the FDBM task snapshot, stock pySCF CPU `numint.eval_ao` + `eval_rho` cost **~18 s** for pentacene on that box (~5.8×10⁶ voxels, def2-SVP) — larger than the entire GPU SCF.

A DFTB-style **8³ tiled** OpenCL projector with **mapped Hermite** contracted GTO radials brings the same job to **~0.10 s** (~**170×**), of which the density kernel is **~66 ms**. Multi-ζ in one pass is the production choice; split-ζ matches parity but does not win once box building is on the GPU.

| Path | wall (pentacene FDBM box) | Role |
|------|---------------------------|------|
| CPU `numint` | **17.66 s** | spammm AFM path today |
| GPU `multizeta` | **0.10 s** | fork prototype |
| GPU `split_zeta` | **0.11 s** | register-pressure experiment |
| DFTB `project_density_dense` | **0.02 s** | product target (STO, nao~102) |

**Not yet wired** into `AFM_utils.get_density_from_pyscf` — production AFM still uses CPU `numint` until hooked.

```mermaid
flowchart LR
  DM_sph["DM spherical RKS"] --> c2s["dm_cart = c2s @ DM @ c2s.T"]
  Hermite["MappedHermiteRadialBasis"] --> rad["rad_node float4"]
  Atoms["atoms + shell list"] --> boxes["GPU count → fill → compact"]
  c2s --> ker
  rad --> ker
  boxes --> ker["project_density_gto 8³ WG"]
  ker --> rho["ρ float32 cube"]
```

---

## 2. Problem statement

### 2.1 Where ρ_proj sits

```
for geom in MD / opt / z-scan:          # OUTER
    setup_or_reuse_mf(geom)             # setup (separate task)
    mf.kernel()                         # SCF cycles
    rho = project_DM_to_grid(...)       # ρ_proj  ← this report
    FDBM / Pauli / ES ...
```

Quote **ρ_proj** separately from SCF setup and SCF cycle. Disk I/O of cubes is excluded from these benches.

### 2.2 Why XC GPU ρ does not solve FDBM

| | XC `rho_gga_*` / `XCGridPlan` | FDBM projector |
|--|-------------------------------|----------------|
| Grid | Becke quadrature | Uniform Cartesian (Å) |
| Purpose | SCF vxc / vmat | Pauli / ES imaging |
| Shell model | Hermite channels (multi-ζ OK) | **same tables**, new tiling |
| API | inside `nr_rks_*` | `(mol, dm, origin, step, ngrid) → ρ` |
| Lifetime | every SCF cycle | once per outer geometry |

Reuse Hermite radial tables and Cartesian angular helpers; **do not** point FDBM at `nr_rks_*`.

### 2.3 Why blind DFTB `LCAO_grid` fails for def2-SVP

`LCAO_grid.cl` `eval_atom_orbitals` assumes **one radial per ℓ** (`ish = l`). def2-SVP (C):

| | DFTB 3ob-like | def2-SVP (C) |
|--|---------------|--------------|
| shells | 1×s + 1×p | **3×s + 2×p + 1×d** |
| AOs / C | 4 | **14** |
| radial tables / atom | 2–3 | **6 independent contracted R(r)** |

Also Fireball Y_lm / orbital order ≠ libcint spherical DM. Need a GTO-aware shell list + PySCF AO convention.

---

## 3. Design

### 3.1 Radial: Hermite splines (Option B)

Fitted contracted  
`R(r) = Σ_k c_k exp(-α_k r²)`  
on mapped `u = log1p(r/r₀)` — same as XC (`MappedHermiteRadialBasis` / `hermite_spline.py`).

| Choice | Rationale |
|--------|-----------|
| Spline vs raw GTO in hot loop | One Hermite eval vs many primitives; steep α~10³ is nasty in f32 |
| Cubic (not quintic) | Density-only (no ∇R); XC already trusts cubic for values |
| Shared with XC | Tables tiny; can later amortize with SCF setup |

Direct GTO on GPU remains useful for micro-parity, not for 6×10⁶ voxels.

### 3.2 Angular: Cartesian + host `c2s`

Kernel writes `R × x^a y^b z^c` (libcint Cartesian power order). Host once:

```text
dm_cart = c2s @ dm_sph @ c2s.T
```

Matches Hermite XC; avoids Fireball swizzle bugs.

### 3.3 Shell list = PySCF `nbas` channels

Per atom: list of `ShellData { l, ir, iorb }` over **contracted shells**, not ℓ index. `ir` indexes `rad_node[ir, inode, :]`.

### 3.4 Tiling: 8³ tasks (DFTB algorithm)

1. Partition cube into 8×8×8 voxel blocks.  
2. **GPU** `count_atoms_per_block` — sphere–AABB vs atom `rcut`.  
3. **GPU** `fill_task_atoms` — atom ids into per-block lists.  
4. **GPU** `compact_tasks` — drop empty blocks.  
5. One workgroup per task: evaluate φ on atoms in the block, contract dense DM with pairsym 2 for i≠j.

Cost scales with **active atoms × voxels in block**, not global `npts × nao`, if cutoffs work.

### 3.5 Two scheduling modes

| Mode | Idea | φ footprint | Verdict |
|------|------|-------------|---------|
| **`multizeta`** | one launch, all shells | `MAX_AO_ATOM=32` | **default** |
| **`split_zeta`** | same-ζ ranks + cross | `MAX_AO_SPLIT=16` | parity OK; no speed win after GPU boxes |

**Cross terms are mandatory:**

```text
ρ = Σ_r ρ(r,r) + 2 Σ_{r<s} Σ_{μ∈Ar,ν∈As} D_μν φ_μ φ_ν
```

Skipping cross ⇒ systematically wrong ρ. def2-SVP O has **three** s ranks → up to 3 same + 3 cross launches.

### 3.6 Timing hygiene (what not to count)

| Cost | When | Count in ρ_proj? |
|------|------|------------------|
| OpenCL compile of `gto_grid.cl` | process / first projector | **no** (startup) |
| Hermite table build | first `GTOGridProjector(mol)` | **no** (amortize / SCF setup) |
| GPU task build | every geometry / pass | **yes** (should be ms) |
| Density kernel | every geometry | **yes** |
| H2D DM / D2H ρ | every geometry | **yes** (small today) |

Early confusion: wall **5.06 s** vs “ker” **0.068 s** — the gap was **CPU** `build_tasks` (~1.4 s/pass × 6), **outside** the old kernel timer. After GPU boxes: wall ≈ tasks + ker ≈ **0.10 s**.

---

## 4. Implementation map

| File | Role |
|------|------|
| `pyscf/OpenCL/grid_gto.py` | Host: pack shells, `dm_sph_to_cart`, `build_tasks_gpu`, `project_multizeta` / `project_split_zeta` |
| `pyscf/OpenCL/gto_grid.cl` | `project_density_gto`, `project_density_gto_cross`, task trio |
| `pyscf/OpenCL/radial_hermite.py` | `MappedHermiteRadialBasis` (shared with XC) |
| `pyscf/OpenCL/LCAO_grid.cl` | DFTB STO reference (algorithm only) |
| `pyscf/OpenCL/Grid_dftb.py` | spammm `OpenCLBase` import — **broken as-is** in this fork; reference only |
| `expamples_prokop/test_gto_grid_rho.py` | CLI parity + timing + slice plots |

### Kernel sketch (physics)

```text
for each voxel in 8³ block:
  dens = 0
  for i in atoms_of_task:
    φ_i = eval_atom_aos(r; shells_i, Hermite)   # 0 if outside rcut
    for j >= i:
      φ_j = ...
      dens += pairsym * Σ_{μν} dm[i0_i+μ, i0_j+ν] * φ_i[μ] * φ_j[ν]
  out[g] = dens   # or += for accumulate / cross
```

`eval_atom_aos`: shared `(r → u → Hermite R)` per atom, then cart unfold per shell.

---

## 5. Tutorial

```bash
# H2O parity + plot (small grid)
PYTHONPATH=/home/prokop/git/pyscf python3 expamples_prokop/test_gto_grid_rho.py

# Pentacene FDBM-scale (sample parity; skip ~18 s full numint)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=/home/prokop/git/pyscf python3 expamples_prokop/test_gto_grid_rho.py \
  --mol pentacene --basis def2-SVP \
  --step-A 0.1 --margin-A 5 --z-extra-A 6 \
  --skip-ref --parity-npts 2000

# Full numint reference on same grid
... --mol pentacene    # omit --skip-ref
```

Library:

```python
from pyscf.OpenCL.grid_gto import (
    GTOGridProjector, make_grid_spec, grid_coords, rho_numint_ref,
)

proj = GTOGridProjector(mol)   # compile + Hermite once (startup)
rho, info = proj.project_multizeta(dm, grid_spec)
# info: tasks_s, h2d_s, kernel_s, n_tasks, max_ao_atom, ...
rho2, info2 = proj.project_split_zeta(dm, grid_spec)
```

**Units:** `grid_spec` origin / `dA,dB,dC` / ngrid in **Bohr** (pad ngrid to multiple of 8). Atoms from `mol.atom_coords()` (Bohr). FDBM Å inputs convert once on the host (`step_A / BOHR`, etc.).

CLI flags of interest: `--mol {H2O,pentacene,PTCDA,benzene}`, `--basis`, `--step-A`, `--margin-A`, `--z-extra-A`, `--scf` (else minao DM), `--skip-ref`, `--parity-npts`.

---

## 6. API (essence)

| Symbol | Purpose |
|--------|---------|
| `GTOGridProjector` | Owns Hermite tables, two OpenCL programs (`MAX_AO=32` / `16`), radial buffer |
| `project_multizeta` | One-pass ρ |
| `project_split_zeta` | Accumulate same-rank + cross-rank |
| `build_tasks_gpu` | Box list for current atom `rcut`s |
| `build_tasks_cpu` | Fallback only (slow on FDBM boxes) |
| `shell_zeta_ranks` | Rank within `(atom, ℓ)` for split |
| `dm_sph_to_cart` | `c2s @ dm @ c2s.T` |
| `make_grid_spec` / `grid_coords` | Uniform lattice helpers |
| `shell_rcut_bohr` | `sqrt(-log(eps)/α_min)` |

Kernels: `project_density_gto`, `project_density_gto_cross`, `count_atoms_per_block`, `fill_task_atoms`, `compact_tasks`.

---

## 7. Parity

| Case | Metric | Result | Artifact |
|------|--------|--------|----------|
| H₂O def2-SVP, ~0.4 Bohr step | max\|Δ\| vs `numint` | ~1e-5 | `debug/gto_grid_rho/h2o_rho_compare.png` |
| H₂O multi vs split | max\|Δ\| | ~1e-6 | same |
| Pentacene FDBM box, full grid | ∫ρ ; max\|Δ\| | ∫ρ≈146.13 (Ne=146); max\|Δ\|~5e-4 | full-ref run 2026-07-28 |
| Pentacene sample 2k pts | max\|Δ\| | ~1e-5–1e-6 | `--skip-ref` |
| multi vs split (pentacene) | max\|Δ\| | ~1e-4–1e-5 | float32 accumulate noise |

Slice plots: top row ρ (ref / multi / split); bottom row differences. With `z_extra`, mid-box z is often **vacuum** — molecular plane is not `nz//2`; faint ρ in that slice is expected.

---

## 8. Benchmarks (RTX 3090, 2026-07-28)

### 8.1 Protocol

- **mol:** pentacene (`data/xyz/pentacene.xyz`), 36 atoms, nao=378, def2-SVP  
- **DM:** minao (projector FLOPs independent of DM values; use `--scf` for converged ρ shape)  
- **grid:** `step=0.1 Å`, `margin=5 Å`, `z_extra=6 Å` → ngrid `(240,152,160)`, **npts=5 836 800**  
- **threads:** `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`  
- Warmup excludes OpenCL compile + Hermite build  

### 8.2 Steady ρ_proj (GPU boxes)

| Path | wall | tasks | h2d | density ker | vs numint |
|------|------|-------|-----|-------------|-----------|
| CPU `numint` | **17.66 s** | — | — | — | 1× |
| **multizeta** | **0.10 s** | 5 ms | 0.2 ms | **66 ms** | **~170×** |
| split_zeta | **0.11 s** | 21 ms | 0.6 ms | **63 ms** | ~160× |
| DFTB dense (task table) | **0.02 s** | — | — | — | product target |

### 8.3 Forensic stage split (why wall ≠ “ker”)

Before GPU task build, instrumented multizeta once:

| Stage | Time | Notes |
|-------|------|-------|
| `dm_sph→cart` | ~3 ms | host |
| pack shells | ~2 ms | host |
| **`build_tasks` CPU** | **~1.4 s** | O(blocks×atoms) Python — **the bug** |
| alloc out + H2D zero | ~12 ms | 5.8M floats |
| alloc + H2D inputs | ~1 ms | |
| **density kernel** | **~60 ms** | real work |
| D2H ρ | ~11 ms | |

Split ×6 CPU task builds ≈ **5–8 s** wall with ker still ~60 ms. After porting DFTB GPU boxes → tasks **~5 ms** (multi) / **~21 ms** (split).

### 8.4 H₂O (sanity)

Small grid (~9k pts): both modes ≪ 5 ms kernel; parity max\|Δ\|~1e-5. Too small to show Amdahl vs numint.

---

## 9. Pitfalls

1. **`ish = l` packing** → silent wrong AO map for multi-ζ.  
2. **Split without cross** → wrong ρ (missing ζ₀–ζ₁ blocks).  
3. **CPU task build on FDBM boxes** → dominates wall; always GPU boxes in production.  
4. **Counting compile / Hermite in ρ_proj** → miscompares to DFTB’s 0.02 s hot path.  
5. **`z_extra` mid-slice** → vacuum plane; use molecular z for visuals.  
6. **Atom `rcut` = max shell** → diffuse GTOs (α~0.13) → rcut ~12 Bohr → almost all blocks active; per-shell rcut still open.  
7. **`Grid_dftb.py` in-fork** needs spammm `OpenCLBase` — do not call it; use `grid_gto.py`.  
8. **Production AFM** still on CPU `numint` until wired.

---

## 10. Open issues / next

- [ ] Wire `GTOGridProjector` into `get_density_from_pyscf` / spammm (GPU + numint fallback)  
- [ ] PTCDA full-grid bench (same FDBM protocol as task table)  
- [ ] Re-run headline ρ_proj column in task snapshot after AFM hook  
- [ ] Persistent OpenCL buffers (alloc per launch is small vs 0.1 s but unclean)  
- [ ] Reuse Hermite tables from GPU SCF setup when both run in one process  
- [ ] Per-shell / per-channel `rcut` to shrink task sets  

---

## 11. Related

| Doc | Link |
|-----|------|
| Task (setup + ρ) | [`../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`](../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md) |
| Quintic / Hermite study | [`../quintic_hermite_spline.md`](../quintic_hermite_spline.md) |
| XC ρ layout (different grid) | [`../opencl_rho_precomp_layout.md`](../opencl_rho_precomp_layout.md) |
| Topical audit | [`../topical_audit.md`](../topical_audit.md) |
| Reports index | [`README.md`](README.md) |
