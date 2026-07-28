---
type: Report
title: GTO density on FDBM uniform grid (tiled Hermite)
description: GPU projector for pySCF DM → ρ(r) on Cartesian voxels; multi-ζ vs split-ζ; GPU task build
tags: [opencl, gto, fdbm, density, hermite, grid]
timestamp: 2026-07-28
---

# GTO density → FDBM uniform grid (tiled Hermite)

**Code:** `pyscf/OpenCL/grid_gto.py`, `pyscf/OpenCL/gto_grid.cl`  
**Test:** `expamples_prokop/test_gto_grid_rho.py` → plots `debug/gto_grid_rho/`  
**Task:** `doc/tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md` (Improvement 2)  
**Host:** RTX 3090

---

## Summary

FDBM AFM needs ρ on a **regular Cartesian lattice** (Å step, large vacuum), not Becke XC grids. Stock pySCF `numint.eval_ao` + `eval_rho` costs **~18 s** for pentacene on the production FDBM box (~5.8×10⁶ voxels, def2-SVP). A DFTB-style **8³ tiled** OpenCL projector with **mapped Hermite** contracted radials brings the same job to **~0.10 s** (~170×), with density-kernel time **~66 ms**. Multi-ζ in one pass is enough; split-ζ matches accuracy but does not beat multi-ζ once box building is on the GPU.

```mermaid
flowchart LR
  DM_sph["DM spherical"] --> c2s["dm_cart = c2s @ DM @ c2s.T"]
  Hermite["MappedHermiteRadialBasis"] --> rad["rad_node float4"]
  c2s --> ker
  rad --> ker
  boxes["GPU count/fill/compact tasks"] --> ker["project_density_gto 8³ WG"]
  ker --> rho["ρ float32 cube"]
```

---

## Why not reuse XC GPU ρ?

| | XC `rho_gga_*` / `XCGridPlan` | FDBM projector |
|--|-------------------------------|----------------|
| Grid | Becke quadrature | Uniform Cartesian (Å) |
| Purpose | SCF vxc / vmat | Pauli/ES imaging |
| Shell model | Hermite channels (multi-ζ OK) | same tables, **new** tiling |
| API | inside `nr_rks_*` | `(mol, dm, origin, step, ngrid) → ρ` |

Hermite tables and cart angular helpers are reusable; the **task graph** comes from DFTB `LCAO_grid.cl`, not from XC pair tiles.

---

## Design choices

### Radial: Hermite splines (not on-the-fly GTO)

Fitted contracted `R(r) = Σ_k c_k exp(-α_k r²)` on mapped `u = log1p(r/r₀)` — same as XC (`MappedHermiteRadialBasis`). Density-only → no ∇R; cubic f32 is enough. Avoids float32 blow-ups from steep primitives (α ~ 10³) in a hot loop.

### Angular: Cartesian + host `c2s`

Kernel writes Cartesian `R × x^a y^b z^c` (libcint cart order). Host transforms `dm_sph → dm_cart` once. Matches Hermite XC path; avoids Fireball Y_lm ordering bugs from blind `LCAO_grid` reuse.

### Multi-ζ shell list (not `ish = l`)

DFTB STO packs one radial per ℓ. def2-SVP has **several contracted shells per ℓ** (C: 3×s + 2×p + 1×d). Kernel loops **shell metadata** `(l, ir, iorb)` per atom.

### Two scheduling modes

| Mode | Idea | φ footprint | When useful |
|------|------|-------------|-------------|
| **`multizeta`** | one launch, all shells | `MAX_AO_ATOM=32` | **default** — fewer launches |
| **`split_zeta`** | same-ζ ranks + **cross** `2 Σ D_rs φ_r φ_s` | `16` per buffer | register pressure experiments |

Cross terms are mandatory: ρ ≠ ρ₀₀ + ρ₁₁. def2-SVP O has **three** s ranks → up to 6 launches.

### Task / box build must be GPU

Naive CPU loop over all 8³ blocks × atoms was **~1.4 s/pass** (split ×6 ≈ 5 s wall) while the density kernel was already **~60 ms**. Root cause of the early “5 s vs 0.068 s” confusion: wall included CPU boxes; “ker” timer started after tasks.

Same algorithm as DFTB: `count_atoms_per_block` → `fill_task_atoms` → `compact_tasks` (now in `gto_grid.cl`).

**Do not count** OpenCL compile or Hermite table build in ρ_proj hot path (startup / SCF setup).

---

## Tutorial

```bash
# H2O parity + plot
PYTHONPATH=/home/prokop/git/pyscf python3 expamples_prokop/test_gto_grid_rho.py

# Pentacene FDBM-scale grid (skip full numint; sample parity)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=/home/prokop/git/pyscf python3 expamples_prokop/test_gto_grid_rho.py \
  --mol pentacene --basis def2-SVP --step-A 0.1 --margin-A 5 --z-extra-A 6 \
  --skip-ref --parity-npts 2000

# Full numint reference (slow ~18 s)
... test_gto_grid_rho.py --mol pentacene   # omit --skip-ref
```

Library sketch:

```python
from pyscf.OpenCL.grid_gto import GTOGridProjector, make_grid_spec, build_fdbm_grid  # or make_grid_spec
proj = GTOGridProjector(mol)          # compile + Hermite once
rho, info = proj.project_multizeta(dm, grid_spec)
# info: tasks_s, h2d_s, kernel_s, n_tasks
rho2, info2 = proj.project_split_zeta(dm, grid_spec)
```

Grid units: **Bohr** in `grid_spec` (origin, `dA/dB/dC`, ngrid). Atom coords from `mol.atom_coords()` (Bohr).

---

## API (essence)

| Symbol | Role |
|--------|------|
| `GTOGridProjector` | Owns Hermite tables, OpenCL programs (`MAX_AO=32` and `16`), radial buffer |
| `project_multizeta` | One-pass ρ |
| `project_split_zeta` | Accumulate same-rank + cross-rank passes |
| `build_tasks_gpu` | Box list for current atom `rcut`s |
| `shell_zeta_ranks` | Rank within `(atom, ℓ)` for split mode |
| `dm_sph_to_cart` | `c2s @ dm @ c2s.T` |

Kernels: `project_density_gto`, `project_density_gto_cross`, plus task trio.

---

## Parity status

| Case | Metric | Result | Artifact |
|------|--------|--------|----------|
| H₂O def2-SVP, 0.4 Bohr step | max\|Δ\| vs `numint` | ~1e-5 | `debug/gto_grid_rho/h2o_rho_compare.png` |
| H₂O multi vs split | max\|Δ\| | ~1e-6 | same |
| Pentacene FDBM box, full grid | ∫ρ vs Ne; max\|Δ\| | ∫ρ≈146.13 (Ne=146); max\|Δ\|~5e-4 | full-ref run 2026-07-28 |
| Pentacene sample 2k pts | max\|Δ\| | ~1e-5–1e-6 | `--skip-ref` |

---

## Benchmarks (RTX 3090, 2026-07-28)

**Protocol:** pentacene, PBE/def2-SVP, minao DM (projector cost independent of DM values), grid `step=0.1 Å`, `margin=5`, `z_extra=6`, npts=5 836 800, OMP=4. Warmup excludes compile/Hermite.

| Path | wall | tasks | h2d | density ker | vs numint |
|------|------|-------|-----|-------------|-----------|
| CPU `numint` | **17.66 s** | — | — | — | 1× |
| **multizeta** | **0.10 s** | 5 ms | 0.2 ms | **66 ms** | **~170×** |
| split_zeta | **0.11 s** | 21 ms | 0.6 ms | **63 ms** | ~160× |
| DFTB `project_density_dense` (task table) | **0.02 s** | — | — | — | product target (nao~102 STO) |

**Lesson:** quote **tasks / h2d / kernel** separately. A 5 s “ρ_proj” that is actually CPU box build is not a GPU problem.

---

## Pitfalls

1. **Blind port of `LCAO_grid` `ish=l`** → wrong AO map for multi-ζ GTOs.  
2. **Split without cross ranks** → systematically wrong ρ.  
3. **CPU task build on large FDBM boxes** → dominates wall; use GPU boxes.  
4. **Mid-box z slice with `z_extra`** → molecular plane is not `nz//2`; density looks faint in vacuum.  
5. **`Grid_dftb.py` in this fork** still imports spammm `OpenCLBase` — reference only; FDBM GTO path is `grid_gto.py`.  
6. Not yet wired into `AFM_utils.get_density_from_pyscf` / spammm — still CPU `numint` in production AFM until hooked.

---

## Open issues / next

- [ ] Wire `GTOGridProjector` into FDBM / `get_density_from_pyscf` with GPU/CPU switch  
- [ ] PTCDA full-grid bench (same protocol)  
- [ ] Persistent OpenCL buffers (avoid alloc per launch; small vs current 0.1 s)  
- [ ] Optional: reuse Hermite tables already built by GPU SCF setup  
- [ ] Tighter per-shell `rcut` (today atom rcut = max over shells → large diffuse spheres)

---

## Related

- Task: `/home/prokop/git/pyscf/doc/tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`  
- XC Hermite: `/home/prokop/git/pyscf/doc/quintic_hermite_spline.md`  
- DFTB reference kernels: `pyscf/OpenCL/LCAO_grid.cl`  
- Topical audit: `/home/prokop/git/pyscf/doc/topical_audit.md` (FDBM GTO ρ section)
