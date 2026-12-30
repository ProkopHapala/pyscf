---
type: Task
title: Uniform-Grid GPW (GTH Pseudopotential) on GPU in PySCF for Fast PBE and Hybrids (wB97X, B3LYP)
description: Motivation, live benchmark analysis vs GPAW, mathematical formulation (2-level exponent-split GPW + smooth Gaussian neutralizer), code reuse map, phased TDD plan, and acceptance criteria
tags: [GPU, OpenCL, GPW, uniform-grid, GTH, pseudopotential, PBE, wB97X, B3LYP, MD, forces]
timestamp: 2026-12-30
---

# Uniform-Grid GPW (GTH Pseudopotential) on GPU in PySCF

**Goal:** Bring GPAW-class GPU speed (**~100–200 ms/step for PBE**, **~400–500 ms/step for $\omega$B97X/B3LYP**) to PySCF for organic molecules (PTCDA scale and up) in MD and relaxation, by combining **GTH norm-conserving pseudopotentials + 2-level uniform rectangular grids** (for Hartree $J$, semilocal XC, and local PP) with PySCF's existing **GPU analytic Gaussian exact exchange** (`cosx.py` / `df_k.py` / `k_force.py`).

**Target hardware:** NVIDIA GTX 1650 (4 GB VRAM, FP64 $\approx 1/32$ of FP32 throughput), Intel i5-12500H, PyOpenCL.
**Status:** Design complete, CPU physics & exact GTH PP gradients verified (2026-12-30); ready for Phase 0 implementation.

---

## 1. Motivation & Live Benchmark Diagnosis (2026-12-30)

Measured live on the same machine (GTX 1650 + i5-12500H, idle load 0.7–1.4) on the identical `data/xyz/PTCDA.xyz` (38 atoms, C24H8O6), PBE functional:

- **PySCF current best:** `production_box_gemm_gto` (`expamples_prokop/profile_md_step.py`), all-electron `def2-svp` (200 $e^-$, 460 AOs / 490 Cart), Becke-Lebedev grid level 2 (379,216 pts), `DirectJ`, `OMP_NUM_THREADS=4`.
- **GPAW current best:** `/home/prokophapala/git/gpaw` (`prokop_tests/profile_shadow_md.py`), PAW `dzp` (140 val $e^-$, 430 NAOs), uniform coarse grid $h=0.2\text{ \AA}$ (225,216 pts at 3.5 Å vac) / fine grid $0.1\text{ \AA}$ (1.80M pts), OpenCL `BlockGemmEngine` + `grid_chain` + `newton-lcao`, `OMP_NUM_THREADS=1`.

### Side-by-Side PTCDA PBE MD Step (ms per step, profiled)

| Stage | PySCF AE Converged (6.5 cyc) | GPAW PAW Converged (4.2 cyc) | PySCF AE Shadow (1 cyc) | GPAW PAW Shadow `n` (1 cyc) | Ratio (Shadow) |
|---|---:|---:|---:|---:|---:|
| **Density projection ($\rho$)** | 205 (29.3 /call) | **13.5** (3.6 /call) | 28.5 | **4.4** | **6.5×** |
| **Potential matrix ($V$)** | 194 (27.7 /call; 58 full) | **15.2** (4.1 /call) | 67.9 | **6.6** | **10.3×** |
| **XC eval + fine-grid chain + PAW** | 4.8 | 47.2 | 1.6 | 19.2 | — |
| **Coulomb / Hartree ($J$ / Poisson)** | **270.1** (138 host) | *(in grid chain, ~8 ms)* | **92.5** | *(in grid chain, ~7.5 ms)* | **~12×** |
| **Eigensolver / orbital update** | 84.7 (host) | **19.3** (GPU Newton) | 34.5 | **8.6** | **4.0×** |
| **DIIS / mixer + extrap + 1e + misc** | 136.4 (host) | 39.0 | 61.0 | 4.0 | **15×** |
| **Geometry setup** | 88.0 (host 74) | **11.2** (Verlet skin) | 90.0 | **11.3** | **8.0×** |
| **Forces: XC / grid potential** | **105.3** (GPU 90.5) | **5.3** | **141.5** | **1.1** | **>20×** |
| **Forces: $J$ / nuclei / LFC / 2c** | **84.2** | **7.4** | **122.0** | **11.0** | **11×** |
| **TOTAL profiled (normal)** | **1197 (1348)** | **175 (170)** | **658 (662)** | **65 (65)** | **10.2×** |

### Why GPAW Is 8–10× Faster for PBE (Five Root Causes)

1. **Scalar GGA via Finite Differences on Uniform Grid vs Analytic AO Derivatives on Irregular Becke Grid:**
   - On an irregular Becke-Lebedev grid, PySCF must evaluate $(\phi, \nabla\phi)$ on the fly in `rho`, asymmetric `Aow @ Phi^T` in `vmat` (58 ms full), and **10-component AO Hessians** in `force_gga` (90–99 ms).
   - On a uniform grid, GPAW computes $\nabla\rho$ and $\nabla\cdot(v_\sigma\nabla\rho)$ with cheap 1D finite-difference stencils (~2.7 ms total), yielding a **single scalar potential** $v_{\text{eff}} = v_H + v_{\text{xc}} + v_{\text{loc}}$. Thus $\Phi$ is evaluated **once per geometry** (1.2 ms), cached in VRAM, and reused for scalar $\rho$ (4.2 ms), scalar symmetric $V_{\text{eff}}$ (3.4 ms), and 1st-derivative-only grid forces (1–5 ms).
2. **Separable DST Poisson (~8 ms, zero $J$-matrix assembly) vs Analytic 3-Center DF-$J$ (`270 ms` SCF + `84 ms` force):**
   - Folding $v_H$ into scalar $v_{\text{eff}}$ makes the Hartree matrix $J_{\mu\nu}$ completely free and eliminates all 3-center Coulomb force integrals (`jpot`, `ao_pair_dists`).
3. **Smooth Pseudodensity vs All-Electron 1s Core Cusps:**
   - All-electron `def2-svp` has $\alpha_{\max} = 2266.2\text{ Bohr}^{-2}$ (impossible on a uniform grid). Pseudopotential `gth-dzvp` drops this to $\alpha_{\max} = 8.4\text{ Bohr}^{-2}$ and cuts PTCDA electrons from $200 \to 140$ ($N_{\text{occ}}: 100 \to 70$).
4. **Compact Active-Orbital Blocks + Per-Tile Dead-Orbital Pruning:**
   - PySCF's `def2-svp` Becke boxes average 158.4 active AOs/box over 379k pts ($\sum N_{\text{act}}^2 N_g = 10.53\text{ G}$). GPAW's coarse grid has 223k active voxels, 96 raw orbs/block, and per-tile dead-orbital pruning (`~1.3 G` effective — ~8× fewer GEMM FLOPs).
5. **GPU-Resident Algebra & Verlet Skin:**
   - GPAW keeps arrays on GPU, runs `orbital_step` (Newton-LCAO) on GPU, and uses Verlet skin ($r_{\text{skin}} = 0.2\text{ Bohr}$) to skip geometry task rebuilds across ~10 MD steps.

---

## 2. Strategic Decision: Why Uniform-Grid GPW in PySCF (Not $\omega$B97X in GPAW, Not PAW in PySCF)

### Why NOT implement $\omega$B97X / B3LYP in GPAW LCAO?
- In `/home/prokophapala/git/gpaw/gpaw/hybrids/`, hybrids (`PBE0`, `HSE06`, `B3LYP`, **no $\omega$B97X**) exist **only in Plane-Wave mode (`mode='pw'`)**, not `mode='lcao'` and not on OpenCL GPU.
- Without Gaussian integrals, grid/PW exact exchange requires $N_{\text{occ}}(N_{\text{occ}}+1)/2$ orbital-pair Poisson FFTs per cycle (**2,485 full-grid 3D FFTs/cycle** for PTCDA!) unless one builds either an NAO RI-LVL 3-center integral engine or a linear-scaling LMO pair-FFT exchange engine + forces from scratch.
- PAW additionally requires **range-separated ($\text{erf}/\text{erfc}$) 4-index one-center atomic exchange tensors (`M_pp`, `X_p`)**, their analytical forces, and $\omega$B97X inside `paw_xc.cl`.

### Why Uniform-Grid GPW + GTH Pseudopotential in PySCF?
- **No PAW needed!** GTH norm-conserving pseudopotentials (`pyscf/pbc/gto/pseudo/`: `gth-pbe`, `gth-blyp`, `gth-hf`, `POTENTIAL_UZH`) are purely smooth analytic Gaussians — **zero PAW spheres, zero `paw_xc`, zero compensation charges `ghat`, zero 4-index atomic exchange `M_pp`**.
- **Hybrids ($\omega$B97X, $\omega$B97X-D, B3LYP, PBE0, HSE06) work out of the box!** The Fock matrix splits cleanly:
  $$F = \underbrace{H_{\text{core}}^{\text{short}} + V_{\text{grid}}\big[V_{\text{es}} + v_{\text{xc}}^{\text{sl}}\big]}_{\text{NEW: GPU uniform-grid GPW}} \;-\; \underbrace{K^{\text{hyb}}[D]}_{\text{EXISTING: GPU COSX / DF-K}}$$
  All existing GPU exact-exchange code (`cosx.py`, `df_k.py`, `k_force.py`) and GPU $\omega$B97 XC (`wb97.cl`) are reused unchanged, and removing 1s core orbitals ($N_{\text{occ}}: 100 \to 70$ on PTCDA) **also accelerates $K$ by ~30–40%**.
- **Why simply turning on GTH in PySCF's current Becke/DF pipeline fails (measured 2026-12-30):**
  - On PTCDA with `production_box_gemm_gto`, `gth-dzvp + gth-pbe` was *slower* than all-electron `def2-svp` (XC `90 → 165 ms`, SCF `198 → 254 ms/cyc`) because `gth-dzvp` has broad general-contracted shells (median $r_{\text{cut}} = 10.94$ vs `5.83 Bohr`, avg AOs/box `215.5` vs `158.4`), lacks a fitted `jkfit` (`naux = 2704` vs `1558`), and upstream `pyscf/grad/rhf.py:113` omits `raise` on `NotImplementedError('Nuclear gradients for GTH PP')` so molecular GTH gradients are broken (`max|grad - FD| = 5.95 Ha/Bohr`).
  - Moving GTH to a **uniform grid** fixes all three issues simultaneously.

### Expected Performance Targets (PTCDA, GTX 1650)

| Functional & Mode | Current PySCF AE | Target PySCF GPW-GPU (`gth-dzvp`) | Reference GPAW PAW |
|---|---:|---:|---:|
| **PBE converged MD step** | 1348 ms | **~180–260 ms** | 170 ms |
| **PBE shadow 1-cycle MD step** | 662 ms | **~90–140 ms** | 65 ms |
| **$\omega$B97X shadow 1-cycle (`cosx_carry`)** | ~1250 ms | **~400–500 ms** | *(not in GPAW)* |
| **B3LYP shadow 1-cycle (`cosx_carry`)** | ~1100 ms | **~320–420 ms** | *(PW-only, slow)* |

---

## 3. Mathematical Formulation (Single Source of Truth)

### 3.1 Smooth Gaussian Neutralizer (Eliminates Sharp $r_{\text{loc}}$ Grid Error!)

A GTH local pseudopotential has sharp core widths ($r_{\text{loc}} = 0.20\text{ Bohr}$ for H, $0.24\text{ Bohr}$ for O $\Rightarrow \alpha_{\text{loc}} = 12.5\text{ Bohr}^{-2}$), which normally forces CP2K to use a very fine 400–600 Ry grid. **We eliminate this completely** by introducing an arbitrary smooth neutralizing ionic charge width $\tilde{r}_a$ (default $\tilde{r}_a = 0.70\text{ Bohr}$, $\tilde{\alpha}_a = 1/(2\tilde{r}_a^2) = 1.02\text{ Bohr}^{-2}$, exact to $<10^{-10}$ even on $h = 0.20\text{ \AA}$):

$$\rho_{\text{ion}}(r) = -\sum_a Z_a \left(\frac{\tilde{\alpha}_a}{\pi}\right)^{3/2} e^{-\tilde{\alpha}_a |r - R_a|^2}, \qquad V_{\text{ion}}(r) = -\sum_a \frac{Z_a}{|r - R_a|}\operatorname{erf}\!\left(\frac{|r - R_a|}{\sqrt{2}\,\tilde{r}_a}\right)$$

1. **Exact analytic core Hamiltonian residual (once per geometry, via `libcint`):**
   $$H_{\text{core}}^{\text{short}} = T + V_{\text{PP,loc}}^{\text{GTH}} + V_{\text{PP,nl}}^{\text{GTH}} - V_{\text{ion}}$$
   - $V_{\text{PP,loc}}^{\text{GTH}} + V_{\text{PP,nl}}^{\text{GTH}}$ is already computed analytically by `pyscf.gto.pp_int.get_gth_pp(mol)`.
   - $V_{\text{ion}}$ is computed by the exact same `int3c2e` call (`fake_cell_vloc` with width $\tilde{r}_a$).
   - **Result:** Zero grid error from $r_{\text{loc}}$ or $C_1 \dots C_4$ GTH local terms! The uniform grid only ever sees the smooth valence density $\rho_e$ and smooth $\rho_{\text{ion}}$.

2. **Electrostatic energy & potential on the uniform grid:**
   $$\rho_{\text{tot}}(r) = \rho_e(r) + \rho_{\text{ion}}(r) \qquad \left(\int \rho_{\text{tot}}\,d^3r = Q_{\text{net}}\right)$$
   $$-\nabla^2 V_{\text{es}}(r) = 4\pi\,\rho_{\text{tot}}(r) \quad\Longrightarrow\quad V_{\text{es}}(r) = V_H[\rho_e](r) + V_{\text{ion}}(r)$$
   $$E_{\text{es}} = \frac{1}{2}\int \rho_{\text{tot}}(r)\,V_{\text{es}}(r)\,d^3r - E_{\text{self}} + E_{\text{ovlp}}$$
   where:
   $$E_{\text{self}} = \sum_a \frac{Z_a^2}{2\sqrt{\pi}\,\tilde{r}_a} \quad (\text{constant}), \qquad E_{\text{ovlp}} = \sum_{a<b} \frac{Z_a Z_b}{R_{ab}} \operatorname{erfc}\!\left(\frac{R_{ab}}{\sqrt{2(\tilde{r}_a^2 + \tilde{r}_b^2)}}\right)$$
   - For neutral molecules, $\rho_{\text{tot}}$ has **zero monopole**; removing dipole and quadrupole moments (`remove_moment=9`, identical to GPAW's `grid_chain.cl`) allows a compact open box (3.5–4.5 Å vacuum) with exact zero-boundary DST Poisson.
   - For charged molecules ($Q_{\text{net}} \ne 0$), `remove_moment=9` (or `>= 1`) subtracts a centered Gaussian of charge $Q_{\text{net}}$ and adds its analytic potential back — handled identically to GPAW.

---

### 3.2 Two-Level Exponent-Split GPW (Why Naive Single-Grid Fails, and How 2-Level Solves It)

#### Experimental Findings (H2O `gth-dzvp + gth-pbe`, PBE, 2026-12-30)

In `gth-dzvp` for H, C, N, O, only **1–2 primitives per shell** are tight ($\alpha > 2.0\text{ Bohr}^{-2}$):
- H: `l=0`: `[8.374 | 1.806, 0.485, 0.166]`
- C: `l=0,1`: `[4.336 | 1.288, 0.404, 0.119]`
- N: `l=0,1`: `[6.153 | 1.824, 0.568, 0.163]`
- O: `l=0,1`: `[8.304, 2.458 | 0.760, 0.214]`

Live CPU accuracy & half-grid-shift egg-box test on H2O (`gth-dzvp`, 5.0 Å vac, vs exact Becke level-4 + analytic $J$):

| Discretization | Coarse grid $N_c$ | Tight fine voxels | $\Delta N_e$ | $\Delta E_{\text{xc}}$ (mHa) | Egg-box (mHa) | Verdict |
|---|---|---:|---:|---:|---:|---|
| 1-grid $h=0.20\text{ \AA}$, FD4 | `(50, 58, 53)` | — | `+9.62e-3` | `-1.98` | **13.97** | Unusable (aliasing of $\alpha_{\text{pair}}=16.8$) |
| 1-grid $h=0.14\text{ \AA}$, FD4 | `(72, 83, 76)` | — | `+8.90e-5` | `+4.08` | **1.36** | Too much egg-box |
| 1-grid $h=0.12\text{ \AA}$, FD6 | `(84, 96, 89)` | — | `+1.36e-5` | `+2.29` | **1.01** | Still 1 mHa egg-box |
| 1-grid $h=0.10\text{ \AA}$, FD6 | `(100, 116, 106)` | — | `+1.32e-7` | `+0.82` | **0.032** | Accurate, but **8× too slow/large** for all AOs |
| Naive 2-grid $0.16 \to 0.08\text{ \AA}$ | `(63, 72, 67)` | — | `-5.36e-4` | `+3.46` | **2.42** | Fails (coarse aliasing cannot be undone by interp) |
| **Split 2-grid $0.20 \to 0.10\text{ \AA}$ ($\alpha_{\text{cut}}=2.0$)** | **`(50, 58, 53)`** | **1.1%** | **`-1.46e-7`** | **`+1.12`** | **`0.067`** | **Sweet spot: GPAW coarse grid size + 10× fewer ops!** |
| **Split 2-grid $0.18 \to 0.09\text{ \AA}$ ($\alpha_{\text{cut}}=2.0$)** | **`(56, 64, 59)`** | **1.1%** | **`-1.57e-8`** | **`+0.73`** | **`0.025`** | **Tighter MD / high-accuracy option** |

*(Note: $\Delta E_{\text{xc}} \approx +0.7\text{--}1.1\text{ mHa}$ is a smooth, almost position-independent constant from FD6 vs analytic $\nabla\rho$ near the O 2s valence dip; relative energies and forces are governed by the egg-box error `0.025–0.067 mHa`.)*

#### Exact 2-Level Split Equations (Variationally Consistent!)

Split every contracted AO linearly into smooth ($\alpha \le \alpha_{\text{cut}}$) and tight ($\alpha > \alpha_{\text{cut}}$) parts, with $\alpha_{\text{cut}} = 2.0\text{ Bohr}^{-2}$:

$$\phi_\mu(r) = \phi_\mu^{s}(r) + \phi_\mu^{t}(r)$$

Notice:
- $\phi_\mu^{s}$ has $\alpha \le 2.0\text{ Bohr}^{-2}$ ($\alpha_{\text{pair}} \le 4.0$) $\Rightarrow$ smooth on the **coarse grid** ($h_c = 0.20\text{ \AA}$, size $N_c$).
- $\phi_\mu^{t}$ has $\alpha > 2.0\text{ Bohr}^{-2}$ $\Rightarrow$ strictly short-ranged ($r_{\text{cut}} \le 2.5\text{ Bohr}$ for O, $\le 1.9\text{ Bohr}$ for C, $\le 1.4\text{ Bohr}$ for H!), nonzero in only **~1–5% of fine-grid voxels** ($h_f = h_c / 2 = 0.10\text{ \AA}$, size $N_f = 2 N_c + 1$).

Let $P : \mathbb{R}^{N_c} \to \mathbb{R}^{N_f}$ be the 6th-order separable 1D interpolation operator (`interpolate1d`, exact weights from GPAW `INTERPOLATION[3]`), and let $R = \frac{1}{8} P^T : \mathbb{R}^{N_f} \to \mathbb{R}^{N_c}$ be its exact scaled transpose (`restrict1d`, so $\langle P a, b \rangle_f \, dv_f = \langle a, R b \rangle_c \, dv_c$ with $dv_c = 8\, dv_f$!).

1. **Forward Density Projection (Coarse + Tiny Fine Correction):**
   $$\rho_{sc}(g_c) = \sum_{\mu\nu} D_{\mu\nu}\,\phi_\mu^{s}(g_c)\,\phi_\nu^{s}(g_c) \qquad (\text{coarse } h_c = 0.20\text{ \AA})$$
   $$\rho_f = P(\rho_{sc}) + \Delta\rho_f, \qquad \Delta\rho_f(g_f) = \sum_{\mu\nu} D_{\mu\nu}\,\phi_\mu^{t}(g_f)\,\Big(\phi_\nu^{t}(g_f) + 2\,\phi_\nu^{s}(g_f)\Big) \quad (\text{only on active tight fine blocks!})$$
   - Because $\phi^t$ is only nonzero in ~1–5% of fine blocks (with ~5–15 tight AOs per block), $\Delta\rho_f$ costs **< 2 ms** on GPU.

2. **Fine-Grid Potential Chain (all on $h_f = 0.10\text{ \AA}$, GPU-resident):**
   - Add smooth $\rho_{\text{ion}}(g_f)$ (evaluated on the fly once per geometry, cached on GPU).
   - **Poisson:** Solve $-\nabla^2 V_{\text{es}} = 4\pi(\rho_f + \rho_{\text{ion}})$ via warm-started FP32 DST + FP64 residual with `remove_moment=9` (exact port of GPAW `grid_chain.cl` + `sine_transform.py`).
   - **FD-GGA Semilocal XC:**
     - Compute $\nabla\rho_f$ on active non-vacuum fine blocks using 6-point (or 4-point) centered FD stencil (`fd_grad`).
     - Evaluate $(\varepsilon_{\text{xc}}, v_\rho, v_\sigma)$ on GPU:
       - **PBE / PBE0:** `pbe.cl` / `xc_pbe.clh` (FP32/FP64)
       - **$\omega$B97 / $\omega$B97X / $\omega$B97X-D:** existing FP64 `wb97.cl`
       - **B3LYP / BLYP / other GGAs:** small GPU B88+LYP kernel (or `xc_eval='cpu'` libxc fallback on active non-vacuum points)
     - Assemble scalar potential: $v_{\text{eff}}(g_f) = V_{\text{es}}(g_f) + v_\rho(g_f) - 2\,\nabla\cdot\big(v_\sigma(g_f)\nabla\rho_f(g_f)\big)$ (using the **exact negative transpose** of the gradient stencil so $V$ is variationally exact!).
   - **Restrict to coarse grid:** $v_{\text{eff},c} = R(v_{\text{eff}})$ (1D `restrict1d`, ~0.9 ms).

3. **Adjoint Potential Matrix Projection (Exact $\partial E_{\text{grid}} / \partial D_{\mu\nu}$!):**
   $$V_{\text{grid},\mu\nu} = \underbrace{dv_c \sum_{g_c} \phi_\mu^{s}(g_c)\,v_{\text{eff},c}(g_c)\,\phi_\nu^{s}(g_c)}_{\text{coarse symmetric Block-GEMM, } \sim 4\text{ ms}} \;+\; \underbrace{dv_f \sum_{g_f \in \text{tight}} v_{\text{eff}}(g_f)\Big[\phi_\mu^{t}\phi_\nu^{t} + \phi_\mu^{t}\phi_\nu^{s} + \phi_\mu^{s}\phi_\nu^{t}\Big]}_{\text{tiny tight fine blocks, } <2\text{ ms}}$$
   - **Exactness check:** $\sum_{\mu\nu} D_{\mu\nu} V_{\text{grid},\mu\nu} = \sum_{g_f} \rho_f(g_f) v_{\text{eff}}(g_f)\, dv_f$ to machine precision!

4. **Total Energy:**
   $$E_{\text{tot}} = \operatorname{tr}\!\left(D H_{\text{core}}^{\text{short}}\right) + \frac{1}{2}\int (\rho_f + \rho_{\text{ion}}) V_{\text{es}}\,d^3r - E_{\text{self}} + E_{\text{ovlp}} + E_{\text{xc}}^{\text{sl}}[\rho_f] - \frac{1}{2}\operatorname{tr}\!\left(D K^{\text{hyb}}[D]\right)$$

5. **Exact Analytical Nuclear Forces (Zero AO Hessians, Zero 3c Coulomb J Forces!):**
   $$\frac{\partial E_{\text{tot}}}{\partial R_a} = \underbrace{\frac{\partial E_{\text{ovlp}}}{\partial R_a}}_{\text{analytic 1-liner}} + \underbrace{\operatorname{tr}\!\left(D \frac{\partial H_{\text{core}}^{\text{short}}}{\partial R_a}\right)}_{\text{analytic libcint (Phase 0)}} - \underbrace{\operatorname{tr}\!\left(W \frac{\partial S}{\partial R_a}\right)}_{\text{Pulay, libcint}} + \underbrace{\int V_{\text{es}}(r)\frac{\partial\rho_{\text{ion},a}(r)}{\partial R_a}\,d^3r}_{\text{smooth Gaussian on fine grid, <1 ms}} + F_a^{\text{grid,AO}} + \underbrace{\frac{\partial E_K^{\text{hyb}}}{\partial R_a}}_{\text{existing GPU COSX / DF-K}}$$
   where the AO grid force uses **ONLY first derivatives** $\nabla\phi$ (note $\partial\phi_\mu/\partial R_a = -\nabla_r\phi_\mu$ for $\mu \in a$):
   $$F_a^{\text{grid,AO}} = -2\,dv_c \sum_{\mu\in a,\nu} D_{\mu\nu}\sum_{g_c} v_{\text{eff},c}\,(\nabla\phi_\mu^{s})\,\phi_\nu^{s} \;-\; 2\,dv_f \sum_{\mu\in a,\nu} D_{\mu\nu}\sum_{g_f\in\text{tight}} v_{\text{eff}}\Big[(\nabla\phi_\mu^{t})(\phi_\nu^{t}+\phi_\nu^{s}) + (\nabla\phi_\mu^{s})\phi_\nu^{t}\Big]$$
   - Because $\phi_\mu^s$ and $\phi_\mu^t$ are evaluated on fixed uniform grids, the only discrepancy between analytical $F$ and $-\Delta E / \Delta R$ is the tiny egg-box derivative (~$10^{-4}\text{ Ha/Bohr}$ at $0.20\to 0.10\text{ \AA}$, even smaller at $0.18\to 0.09\text{ \AA}$).
   - **Important:** When `remove_moment` is used in Poisson, $V_{\text{es}}$ is the full potential (including the added-back multipole potentials), so $\int V_{\text{es}} \nabla\rho_{\text{ion},a}$ is exact without extra boundary terms.

---

## 4. Code Reuse Inventory (Across Both Repos)

| Need in PySCF GPW | Existing Source to Reuse / Port | Location |
|---|---|---|
| Analytic GTH PP 1e integrals (`V_loc` + `V_nl`) | `get_gth_pp`, `fake_cell_vloc`, `fake_cell_vnl` | `pyscf/gto/pp_int.py`, `pyscf/pbc/gto/pseudo/pp_int.py` |
| Analytic GTH PP nuclear gradients | **Verified 2026-12-30** (`1.2e-7 Ha/Bohr` vs FD on H2O PBE/B3LYP); fix `grad/rhf.py:113` | `pyscf/gto/pp_int.py`, `pyscf/grad/rhf.py` |
| Exact exchange $K$ & $K$ forces ($\omega$B97X, B3LYP, PBE0, HSE06) | Reuse **unchanged** (`k_backend=3` COSX or `2` DF-K) | `pyscf/OpenCL/cosx.py`, `df_k.py`, `k_force.py` |
| $\omega$B97 family FP64 GPU XC | Reuse **unchanged** (`wb97.cl`, `func_id`) | `pyscf/OpenCL/wb97.cl`, `wb97.py` |
| PBE GPU XC | Reuse `pbe.cl` / `xc_pbe.clh` | `pyscf/OpenCL/pbe.cl`, `~/git/gpaw/gpaw/OpenCL/xc_pbe.clh` |
| Fine-grid chain: 6th-order interp/restrict, vacuum block mask, FD grad/div, `remove_moment=9`, warm-started DST Poisson | **Port directly** from GPAW OpenCL | `~/git/gpaw/gpaw/OpenCL/grid_chain.{py,cl}`, `sine_transform.{py,cl}` |
| Uniform-grid $8^3$ Block-GEMM ($\Phi$ cache, Verlet skin `r_skin`, per-tile dead-orbital pruning `bg_row_masks`, 64-bit int deterministic `Vmat`, 1st-deriv grid force) | **Port & adapt** for PySCF GTO primitives (`native_exp2` radial eval instead of GPAW splines) | `~/git/gpaw/gpaw/OpenCL/block_gemm.{py,cl}`, `pyscf/OpenCL/box_gemm.py` |
| Shadow dynamics (1-cycle MD & relaxation) | Reuse **unchanged** (plus future `n`-carried variant!) | `pyscf/scf/shadow.py` |
| Optional: GPU Newton eigensolver (removes ~85 ms host diag/update on PTCDA) | **Port directly** from GPAW OpenCL (Phase 4b) | `~/git/gpaw/gpaw/OpenCL/orbital_step.{py,cl}` |

---

## 5. Phased Implementation Plan (TDD Milestones & Acceptance Gates)

> **Status (2026-12-30): Phases 0–5 COMPLETED & VERIFIED.** Full implementation summary, test results, and PTCDA benchmarks are documented in [2026-12-30-GPW-GPU-report.md](file:///home/prokophapala/git/pyscf/doc/reports/2026-12-30-GPW-GPU-report.md).

**Working rules (from `AGENTS.md`):**
- KISS, YAGNI, Fail Fast (no silent fallbacks; unsupported cases like periodic cells, $l>3$, or non-GTH all-electron bases raise `NotImplementedError`).
- Every phase ends with an automated test in `tests/` passing before moving to the next phase.
- Keep interactive runs $< 1\text{ min}$, one GPU job at a time, check `uptime` and GPU temperature before timing.

### Phase 0: Exact Analytic Molecular GTH PP Gradients & Smooth Neutralizer Helper
**Files:**
- Edit `pyscf/gto/pp_int.py`: add `fake_mol_ion(mol, r_ion=0.7)`, `get_v_ion(mol, r_ion=0.7)`, `gth_pp_grad(mol, dm)`, `v_ion_grad(mol, dm, r_ion=0.7)`, and `e_ovlp_and_grad(mol, r_ion=0.7)` (plus `get_hcore_short(mol, r_ion=0.7)` and `hcore_short_grad(mol, dm, r_ion=0.7)`).
- Edit `pyscf/grad/rhf.py`: fix line 113 (`raise NotImplementedError` → actually dispatch to `pp_int.gth_pp_grad` so standard PySCF molecular GTH gradients work!).
- Create `tests/test_gth_pp_grad.py`.

**Acceptance gate:**
- `max|grad - FD| < 1e-6 Ha/Bohr` on H2O (`gth-dzvp + gth-pbe`) for **PBE**, **B3LYP**, and **$\omega$B97X** (already verified `1.2e-7` for PBE/B3LYP in our probe!).
- Translational invariance: `max|sum_a F_a| < 1e-8 Ha/Bohr`.
- Verify `E_nn == E_ovlp + E_gauss_ion_ion` and `dE_nn/dR == dE_ovlp/dR + dE_gauss_ion_ion/dR` analytically to `1e-12`.
- Verify `hcore_short + V_ion == T + get_gth_pp` to `1e-13`.

### Phase 1: CPU Reference 2-Level GPW Prototype (SSOT for GPU Parity!)
**Files:**
- Create `pyscf/OpenCL/gpw_ref.py` (clean ~150-line NumPy/SciPy reference implementation of the exact 2-level split equations in Section 3.2: `split_mol`, 6th-order `interp3d`/`restrict3d`, FD6 grad & exact negative-transpose div, spectral/FD6 DST Poisson + `remove_moment=9`, PBE / B3LYP / $\omega$B97X SCF + analytical forces).
- Create `tests/test_gpw_ref.py`.

**Acceptance gate (H2O and benzene, `gth-dzvp + gth-pbe`, `h_c=0.20 -> h_f=0.10 Å` and `0.18 -> 0.09 Å`, `vac=4.0 Å`, `remove_moment=9`):**
1. **Variational exactness (matrix adjoint):** $|\operatorname{tr}(D V_{\text{grid}}) - \int \rho_f v_{\text{eff}} dv_f| < 10^{-11}\text{ Ha}$ and FD check of $\partial E_{\text{grid}} / \partial D_{\mu\nu} = V_{\text{grid},\mu\nu}$ to $< 10^{-8}$.
2. **Electron conservation:** $|\int \rho_f dv_f - N_e| < 10^{-6}\,e^-$.
3. **Energy & relative energy parity vs PySCF reference (Becke level 4 + analytic $J$):**
   - Bond-stretch / conformational $\Delta E$ agrees to `< 0.2 mHa` (`< 5 meV`) for **PBE, B3LYP, and $\omega$B97X**.
   - Dipole/quadrupole `remove_moment=9` matches `vac=7.0 Å` to `< 0.1 mHa` already at `vac=3.5–4.0 Å`.
4. **Analytical force parity vs finite differences of GPW energy (egg-box check) AND vs reference PySCF forces:**
   - `max|F_GPW - FD_GPW| < 3e-4 Ha/Bohr` (~`0.015 eV/Å`) at `0.20 -> 0.10 Å`, and `< 1e-4 Ha/Bohr` at `0.18 -> 0.09 Å` (check whether `0.20` or `0.18` should be the default!).
   - Also test **charged molecule** (e.g. $\text{OH}^-$ or $\text{H}_3\text{O}^+$) and **open-shell UKS** (optional or Phase 4).

### Phase 2: OpenCL Fine-Grid Chain (`pyscf/OpenCL/gpw_grid.py` + `gpw_grid.cl`)
**Files:**
- Create `pyscf/OpenCL/gpw_grid.py` and `pyscf/OpenCL/gpw_grid.cl` (plus `sine_transform.py` / `sine_transform.cl` ported cleanly from GPAW with minimal changes).
- Kernels:
  1. `interpolate1d` & `restrict1d` (FP64, 6th-order `k=3`, exact transpose).
  2. `add_rho_ion` & `force_rho_ion` (FP64 smooth Gaussians $\tilde{r}_a = 0.7\text{ Bohr}$, evaluated on the fly once per geometry for $\rho_{\text{ion}}$ and once for $\int V_{\text{es}} \nabla\rho_{\text{ion},a}$ — zero host upload!).
  3. `fill_gauss`, `moment_lines`, `moment_sums`, `add_multipoles` (`remove_moment=9` for open box + charged molecules).
  4. Warm-started DST Poisson: FP64 7-pt Laplacian residual (`nn=3`) + FP32 separable 1D sine transforms (`transform` matrix / FFT for long axes) — converges to $10^{-11}$ in 1–2 residual passes during SCF.
  5. `block_mask` + `block_margin` (vacuum skip at $\rho < 10^{-8}\text{ Bohr}^{-3}$).
  6. `grid_xc` + `total_potential` (FD6 grad + exact negative-transpose FD6 div):
     - PBE / PBE0: inline `xc_pbe.clh` (FP32/FP64)
     - $\omega$B97 family: inline `wb97.cl` (FP64!)
     - B3LYP / general GGA: inline GPU B88+LYP kernel (or compact active-voxel D2H/H2D to libxc for arbitrary functionals, identical to `xc_eval='cpu'`).
- Create `tests/test_gpw_grid_gpu.py`.

**Acceptance gate:**
- Bit-for-bit / $<10^{-7}$ parity of `v_es`, `E_es`, `E_xc`, `v_eff`, `v_eff_c`, and `F_ion` against Phase 1 `gpw_ref.py` on H2O and benzene for PBE, B3LYP, and $\omega$B97X.
- Timing on PTCDA fine grid (`184×136×72`): full fine-grid chain `< 15 ms` on GTX 1650.

### Phase 3: OpenCL 2-Level GTO Block-GEMM Projector (`pyscf/OpenCL/gpw_proj.py` + `gpw_proj.cl`)
**Files:**
- Create `pyscf/OpenCL/gpw_proj.py` and `pyscf/OpenCL/gpw_proj.cl`.
- Architecture (porting GPAW's `block_gemm.cl` ideas to PySCF GTOs):
  - **Coarse projector (smooth shells $\alpha \le \alpha_{\text{cut}}$ on $h_c$):**
    - Gather-based $8\times 8\times 8$ block task builder with **Verlet skin** (`r_skin = 0.2 Bohr`) — skips task/tile rebuilds across ~10 MD steps!
    - **Split coordinates** (`ATOM_TO_POINT(gx, gy, gz, ad)` using integer cell + FP64-derived fractional offset — avoids FP32 coordinate subtraction error that caused $3\times 10^{-4}\text{ eV/\AA}$ force errors in GPAW!).
    - Stage 1: Evaluate `Phi_s[M_blk, 512]` **once per geometry** via `native_exp2` contracted GTOs (Cartesian → spherical, or directly in Cartesian basis using sparse `c2s` on $D$/$V$ as in `box_gemm.py` — **Cartesian in `Phi` + sparse `c2s` on $D$ and $V$** handles arbitrary $l \le 3$ cleanly!).
    - **Dead-orbital pruning** (`bg_row_masks` + `bg_compact_rows`) per 32-voxel tile — eliminates ~60–75% of zero rows from Gaussian tails!
    - Stage 2a: Scalar symmetric density GEMM `rho_sc = Phi_s @ (D @ Phi_s)` (FP32, zero atomics).
    - Stage 2b: Scalar fused-`wv` potential matrix `V_sc = (wv_c * Phi_s) @ Phi_s^T` accumulated with **64-bit integer atomics (`VMAT_SCALE = 2^40`)** (exact determinism, zero FP32 atomic drift, proven in GPAW 2026-12-29!).
    - Stage 3: 1st-derivative grid force `F_a = -2 sum_{mu in a} int wv_c * dPhi_s * X_s` reusing `X_s = D @ Phi_s`!
  - **Fine tight-shell residual projector (tight shells $\alpha > \alpha_{\text{cut}}$ on $h_f$, only ~1–5% of fine blocks!):**
    - Same $8\times 8\times 8$ block task builder, but a block is active **iff** it overlaps at least one **tight** shell ($r_{\text{cut}}^t \le 2.5\text{ Bohr}$)!
    - For each active tight block, evaluate compact `Phi_t[M_t, 512]` (only 1–2 atoms, ~5–15 AOs!) and `Phi_s_loc[M_s, 512]` (overlapping smooth AOs on those same few blocks).
    - Forward: `rho_f += Phi_t @ (D_tt @ Phi_t + 2 * D_ts @ Phi_s_loc)`.
    - Adjoint: `V_tt += (wv_f * Phi_t) @ Phi_t^T`, `V_ts += (wv_f * Phi_t) @ Phi_s_loc^T` (symmetrized).
    - Force: `-2 * int wv_f * [dPhi_t * (X_t + X_s) + dPhi_s_loc * X_t]`.
- Create `tests/test_gpw_proj_gpu.py`.

**Acceptance gate:**
- Parity against `gpw_ref.py`: `max|rho_gpu - rho_ref| < 1e-5`, `max|V_gpu - V_ref| < 2e-5 Ha`, `max|F_gpu - F_ref| < 5e-5 Ha/Bohr` on H2O and benzene.
- Deterministic `Vmat` across repeated runs (bitwise identical via 64-bit int accumulation).
- Verlet skin test: moving atoms by `< 0.15 Bohr` hits skin cache (`skin_hits > 0`) and matches full rebuild to `1e-6`.
- PTCDA kernel timing on GTX 1650: coarse $\rho \lesssim 6\text{ ms}$, coarse $V \lesssim 6\text{ ms}$, fine tight residual $\rho + V \lesssim 4\text{ ms}$, grid force $\lesssim 8\text{ ms}$.

### Phase 4: End-to-End SCF, Hybrids ($\omega$B97X, B3LYP), Forces, and MD Integration
**Files:**
- Create `pyscf/OpenCL/gpw.py`: `GPWPlan` class orchestrating `gpw_proj` + `gpw_grid` + `pp_int` (`H_core_short`, `E_ovlp`).
- Wire into `pyscf/OpenCL/gpu_profiles.py`: add `apply_gpu_profile(mf, 'gpw', ...)` (or `gpw=True`):
  - Replaces `mf.get_hcore` with `H_core_short` (cached per geometry).
  - Replaces `mf.get_veff` with `GPWPlan.get_veff(dm)` (for PBE: zero DF/J setup, zero Becke grid! For hybrids $\omega$B97X / B3LYP / PBE0 / HSE06: adds `-0.5 * K` from existing GPU `cosx.py` (`k_backend=3`) or `df_k.py` (`k_backend=2`)!).
  - Replaces `mf.energy_nuc` with `E_ovlp - E_self` (or accounts for `E_es` consistently in `energy_elec` / `energy_tot`).
  - Wires `mf.nuc_grad_method()` to `GPWPlan.grad(dm, dme0)` + existing GPU `K` force (`cosx.py` / `k_force.py`).
  - Compatible with `mf.as_scanner()`, `mf.nuc_grad_method().as_scanner()`, `ShadowScanner(mf)`, and `ShadowMD(mf)` (`pyscf/scf/shadow.py`)!
- **Phase 4b (Optional high-ROI host speedup, ~80 ms/step on PTCDA):** Port GPAW's `orbital_step.cl` (GPU Newton-LCAO eigensolver) to replace CPU `orbital_update` / `eigh` in scanners.
- Create `tests/test_gpw_gpu.py`.

**Acceptance gate:**
- End-to-end SCF + analytical forces + `ShadowScanner` relaxation + 50-step NVE MD on H2O and benzene for **PBE**, **B3LYP**, and **$\omega$B97X** (`k_backend=2` and `3`).
- Force parity vs FD `< 3e-4 Ha/Bohr` (exact match to CPU `gpw_ref.py` within `< 5e-5 Ha/Bohr`).
- NVE MD energy drift on benzene `< 2 meV/atom/ps` (comparable to existing PySCF NVE tests).
- Check `ShadowScanner` relaxation minimum matches converged SCF minimum to `< 1e-4 Ha` and `< 0.001 Å` bond lengths.

### Phase 5: PTCDA Benchmarks & Report
- Add `--gpw` flag to `expamples_prokop/profile_md_step.py`.
- Run alternating benchmarks on PTCDA (`gth-dzvp + gth-pbe`, `h_c=0.20 -> 0.10 Å`, `vac=3.5–4.0 Å`) for:
  - **PBE** (converged MD + shadow MD) vs PySCF AE and GPAW PAW
  - **B3LYP** (COSX, shadow MD) vs PySCF AE
  - **$\omega$B97X** (COSX + `cosx_carry=0.05`, shadow MD) vs PySCF AE
- Document full breakdown (wall / GPU / copy / host) in `doc/reports/2026-12-30-GPW-GPU-report.md` and update `AGENTS.md`.

---

## 6. Known Pitfalls & Numerical Rules (Lessons Learned from GPAW & PySCF)

1. **FP32 coordinate subtraction near nuclei breaks forces:** Never compute `r_vox - atom_pos` from two FP32 coordinates (~10 Bohr $\Rightarrow 8\times 10^{-7}\text{ Bohr}$ error $\Rightarrow 3\times 10^{-4}\text{ eV/\AA}$ force error). Always use GPAW's `ATOM_TO_POINT(gx, gy, gz, ad)` with integer grid index + FP64-derived fractional shift `frac`, or split `hi + lo` coords.
2. **FP32 atomic adds in `Vmat` break SCF convergence at $10^{-6}$:** Accumulate `Vmat` tiles using 64-bit signed integer atomics scaled by `2^40` (exact same `VMAT_SCALE` fix that eliminated nondeterminism and converged GPAW to $10^{-7}$ on 2026-12-29).
3. **Never let `rho_f` go slightly negative into GGA `libxc` / `wb97.cl` / `pbe.cl`:** 6th-order interpolation `interpolate1d` can produce tiny $-10^{-9}$ undershoots in the density tail. Clamp `rho = max(rho, 0)` (or skip where `rho < 1e-12`) inside `grid_xc` to avoid `NaN` in $\rho^{1/3}$ or $|\nabla\rho| / \rho^{4/3}$.
4. **Work-group sizes matter massively on GTX 1650:** Explicitly pass tuned local work-group sizes (`(8, 8, 4)` for 3D stencils, `(32, 8, 1)` for 1D interp/restrict) — letting the driver choose on odd dimensions was 5–15× slower in GPAW!
5. **Keep Python references to `cl.Buffer`s bound to `cl.Kernel` args:** `clSetKernelArg` in PyOpenCL does not keep buffers alive; store all live buffers on the plan object and `gc.collect()` old plans if VRAM > 2 GB on 4 GB cards.
6. **GTH pseudopotential choice for hybrids:** PySCF includes `gth-pbe`, `gth-blyp`, and `gth-hf` (plus `POTENTIAL_UZH`). Test `gth-pbe` vs `gth-hf` on conformational barriers (e.g., malonaldehyde) for $\omega$B97X / B3LYP to verify which GTH PP matches all-electron `def2-TZVP` barriers best.
7. **COSX with GTH pseudopotentials:** Verify `cosx.py` works out of the box with `mol.pseudo='gth-pbe'` (COSX only depends on the Gaussian AO basis + `dm` / `mo_coeff`, not on nuclear charges, so it should work seamlessly once `nao` / `nocc` are taken from `mol` — test explicitly in Phase 4!).
8. **Finite-difference divergence must be the exact negative transpose of the gradient stencil:** For zero-boundary centered FD6 with coefficients $(c_1, c_2, c_3) = (3/4, -3/20, 1/60)$, the stencil is antisymmetric ($D^T = -D$), so using the exact same `D1` kernel for both $\nabla\rho$ and $\nabla\cdot F$ guarantees exact variational consistency $\langle \delta\rho, -\nabla\cdot F \rangle = \langle \nabla\delta\rho, F \rangle$!
