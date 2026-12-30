# 2-Level Uniform-Grid GPW on GPU for PySCF — Implementation & PTCDA Benchmark Report

**Date:** 2026-12-30  
**Hardware:** Intel Core i5-12500H + NVIDIA GeForce GTX 1650 (4 GB VRAM, FP64 ≈ 1/32 FP32)  
**Design & Motivation:** [Uniform_grid_GPW_GPU.md](file:///home/prokophapala/git/pyscf/doc/tasks/Uniform_grid_GPW_GPU.md)

---

## 1. Summary of What Was Built

We implemented an end-to-end **2-level uniform rectangular grid GPW + GTH pseudopotential** engine on OpenCL GPUs in PySCF supporting **PBE, PBE0, B3LYP, $\omega$B97X, and $\omega$B97X-V** for single-point SCF, analytical nuclear gradients, `as_scanner()`, `ShadowScanner`, and `ShadowMD`:

| Component | Files | Key Features |
|---|---|---|
| Analytic GTH PP + smooth neutralizer & gradients | [pp_int.py](file:///home/prokophapala/git/pyscf/pyscf/gto/pp_int.py), [rhf.py](file:///home/prokophapala/git/pyscf/pyscf/grad/rhf.py) | Fixed upstream `grad/rhf.py` GTH PP gradients; added `fake_mol_ion`, `get_hcore_short`, `hcore_short_grad`, fast 2-center `get_hcore_vnl` / `hcore_vnl_grad`, `e_ovlp_and_grad` |
| Exact CPU 2-level GPW reference (SSOT) | [gpw_ref.py](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/gpw_ref.py) | Exponent split ($\alpha_{\text{cut}} = 1.3\text{ Bohr}^{-2}$), 6th-order interp/restrict (exact adjoint), FD6 grad/div, 7-pt `nn=3` DST-I Poisson + `remove_moment=9`, PBE/B3LYP/$\omega$B97X SCF + forces |
| OpenCL fine-grid chain | [gpw_grid.py](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/gpw_grid.py), [gpw_grid.cl](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/gpw_grid.cl), [sine_transform.cl](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/sine_transform.cl) | 6th-order interp/restrict, block-screened `fill_rho_ion` + FP32 `fill_vbar`, 8-split multi-WG `force_rho_ion` + `force_vbar`, FP32 multipoles (`remove_moment=9`), warm-started DST Poisson across SCF & MD steps, GPU XC kernels for **PBE/PBE0 (`XC_MODE=0`), $\omega$B97 (`XC_MODE=1`, FP64), B3LYP (`XC_MODE=3`, FP32)**, plus CPU libxc fallback (`XC_MODE=2`) |
| OpenCL 2-level GTO Block-GEMM projector | [gpw_proj.py](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/gpw_proj.py), [gpw_proj.cl](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/gpw_proj.cl) | Coarse smooth shells ($\alpha \le 1.3$) with cached `Phi_c`, Verlet skin (`r_skin = 0.2 Bohr`), split `ATOM_TO_POINT` coords, per-tile dead-orbital pruning (`gpw_row_masks`/`gpw_compact_rows`), 64-bit integer deterministic `Vmat`, pruned & chunk-masked fine tight-shell residual (`gpw_tight_density_add`, `gpw_tight_vmat_tiled`), 1st-deriv-only `gpw_pot_force` |
| End-to-end RKS/Scanner/Shadow integration | [gpw.py](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/gpw.py), [gpu_profiles.py](file:///home/prokophapala/git/pyscf/pyscf/OpenCL/gpu_profiles.py) | `apply_gpu_profile(mf, 'gpw', ...)` / `apply_gpw_gpu(mf)`; `_GPWMixin` dynamic subclass compatible with `as_scanner()`, `ShadowScanner`, `ShadowMD`; reuses existing GPU `cosx.py` (`k_backend=3`) for hybrid exact exchange & K-forces |
| Automated TDD suite | [test_gth_pp_grad.py](file:///home/prokophapala/git/pyscf/tests/test_gth_pp_grad.py), [test_gpw_ref.py](file:///home/prokophapala/git/pyscf/tests/test_gpw_ref.py), [test_gpw_grid_gpu.py](file:///home/prokophapala/git/pyscf/tests/test_gpw_grid_gpu.py), [test_gpw_proj_gpu.py](file:///home/prokophapala/git/pyscf/tests/test_gpw_proj_gpu.py), [test_gpw_gpu.py](file:///home/prokophapala/git/pyscf/tests/test_gpw_gpu.py) | All parity, force-vs-FD, determinism, Verlet skin, `vbar_on_grid`, and ShadowMD NVE tests pass |

### Usage
```python
from pyscf import gto, dft
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
from pyscf.scf.shadow import ShadowScanner, ShadowMD

mol = gto.M(atom='data/xyz/PTCDA.xyz', basis='gth-dzvp-molopt-sr', pseudo='gth-pbe')
mf = dft.RKS(mol, xc='WB97X')   # or 'PBE', 'B3LYP', 'PBE0', 'WB97X-V'
apply_gpu_profile(mf, 'gpw', h=0.18, vacuum=3.5, cosx_carry=0.05)
e = mf.kernel()
F = mf.nuc_grad_method().kernel()
# Fast relaxation / MD (~1 SCF cycle/step):
scan = ShadowScanner(mf)        # or ShadowMD(mf)
```

---

## 2. Verification & Numerical Accuracy

All four GPU/PP test suites pass cleanly (`PYTHONPATH=/home/prokophapala/git/pyscf OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4`):

| Test Suite | Checked Quantities | Verified Result |
|---|---|---|
| `tests/test_gth_pp_grad.py` | Analytic GTH PP + neutralizer grad vs FD (H2O `gth-dzvp`) | PBE `1.17e-7`, B3LYP `1.34e-7`, $\omega$B97X `1.06e-5` Ha/Bohr |
| `tests/test_gpw_grid_gpu.py` | GPU grid chain vs CPU `GPWRef` (H2O `h=0.20`) | `dE_es = 1.28e-9`, `dE_xc`: PBE `2.89e-7`, B3LYP `5.53e-8`, $\omega$B97X `1.81e-9`; `max|dF_ion| = 1.53e-8` |
| `tests/test_gpw_proj_gpu.py` | GPU projector vs CPU `GPWRef` (H2O & benzene), determinism, Verlet skin | H2O `max|drho|=2.21e-7, dV=3.28e-7, dF=2.37e-7`; benzene `drho=1.79e-7, dV=8.23e-7, dF=4.34e-7`; bitwise deterministic `Vmat`; Verlet skin `0.00e+00` diff |
| `tests/test_gpw_gpu.py` | End-to-end SCF + forces vs `GPWRef` (H2O PBE/B3LYP/$\omega$B97X, `k=1` & COSX), `vbar_on_grid`, benzene FD, H2O ShadowMD NVE | `k=1`: `dE = 1.1-2.9e-7 Ha`, `max|dF| = 0.7-1.0e-6 Ha/Bohr`; COSX: `dE < 5e-7 Ha`, `dF < 3.1e-6`; `vbar_on_grid` vs analytic (`h=0.18, alpha_cut=1.3`): `dE = 0.36 mHa`, `dF = 5.9e-4 Ha/Bohr`; benzene FD: PBE `1.58e-4`, $\omega$B97X `3.32e-5`; **H2O 25-step ShadowMD NVE: `E_tot` spread = `0.0998 mHa`** (21/25 Verlet skin hits) |

### Key Numerical Findings
1. **Why $\alpha_{\text{cut}} = 1.3\text{ Bohr}^{-2}$ is critical for `gth-dzvp-molopt-sr` with `vbar_on_grid=True`:** Oxygen in `gth-dzvp-molopt-sr` has a primitive $\alpha = 1.3884\text{ Bohr}^{-2}$. At $\alpha_{\text{cut}} = 2.0$, that primitive stayed on the coarse grid ($h_c = 0.18\text{ Å}$), causing 6th-order interpolation error against the sharp Oxygen `vbar` spike ($r_{\text{loc}} = 0.245\text{ Bohr}$, $-22\text{ Ha}$ at $r=0$) of `-11.4 mHa` and `10.9 mHa/Bohr`. Lowering $\alpha_{\text{cut}}$ to `1.3` moves Oxygen's $1.3884$ primitive to the fine grid ($h_f = 0.09\text{ Å}$), slashing the error vs exact Becke(L5) **39×** to `+0.29 mHa` (`dF = 9.1e-4 Ha/Bohr`) at only `+9 ms` cost on PTCDA.
2. **Basis conditioning on dense aromatics (PTCDA):** `gth-dzvp` has `cond(S) = 8.6e5` (`min_eig = 1.09e-5`) on PTCDA, amplifying FP32 projector noise so SCF stalls around `residual ~ 3e-3`. **`gth-dzvp-molopt-sr`** has `cond(S) = 1.9e3` (`min_eig = 3.97e-3`, **450× better conditioned**), converging cleanly for all functionals and MD modes.
3. **$\omega$B97X vs $\omega$B97X-V on Oxygen GTH-PBE:** All functionals have exact analytical GPW forces (`max|F - FD| ~ 2.5e-6 Ha/Bohr` in `GPWRef`). Against Becke reference grids, $\omega$B97X's steep B97 polynomial (`c3=-31.7, c4=+17.3`) amplifies Oxygen's $h_f = 0.09\text{ Å}$ core grid ripple to `~1.5e-2 Ha/Bohr`, whereas PBE (`7e-4`), PBE0 (`5e-4`), B3LYP (`1.8e-3`), and $\omega$B97X-V (`2.4e-3`, 6.5× smoother than $\omega$B97X) are much smoother.

---

## 3. Live PTCDA MD-Step Benchmarks (38 atoms, GTX 1650)

Measured via `expamples_prokop/profile_md_step.py PTCDA ... --warm 2 --steps 3` (identical `data/xyz/PTCDA.xyz` geometry, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`; GPAW baseline from `gpaw_ptcda_md.py`).

### Table A — PBE (GGA): Side-by-Side MD Step Wall Time [ms]

| Engine / Basis / Grid | Mode (cycles) | Normal [ms] | Profiled [ms] | GPU [ms] | Copy [ms] | Host [ms] | Setup | SCF | Force |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PySCF AE** `def2-svp` (460 AO, Becke L2) | Converged (6.5) | 1348 | 1197 | 659 | 11 | 527 | 116 | 826 | 255 |
| **PySCF AE** `def2-svp` (460 AO, Becke L2) | Shadow (1.0) | 662 | 658 | 367 | 5 | 295 | 116 | 287 | 255 |
| **PySCF GPW** `gth-dzvp-molopt-sr` (430 AO, `h=0.18`) | Converged (7.3) | 1634 | 1380 | 1140 | 2 | 257 | **33** | 1210 | **146** |
| **PySCF GPW** `gth-dzvp-molopt-sr` (430 AO, `h=0.18`) | Shadow (1.0) | **423** | **419** | 305 | **1** | 120 | **31** | 345 | **36** |
| **PySCF GPW** `gth-dzvp-molopt-sr` (430 AO, `h=0.20`) | Shadow (1.0) | **335** | **346** | 225 | **1** | 120 | **27** | 272 | **32** |
| **GPAW PAW** `dzp` (430 NAO, `h=0.20`, `newton-lcao`) | Converged (4.2) | 170 | 175 | 94 | 4 | 68 | — | — | — |
| **GPAW PAW** `dzp` (430 NAO, `h=0.20`, `newton-lcao`) | Shadow (1.0) | 65 | 65 | 44 | 2 | 20 | — | — | — |

**PBE highlights:**
- **Shadow MD speedup vs PySCF AE:** **`1.6×` faster** at `h=0.18` (`662 → 423 ms`) and **`2.0×` faster** at `h=0.20` (`662 → 335 ms`)!
- **Setup slashed `4×`** (`116 → 27–31 ms`): zero Becke grid construction, zero DF pair-map / J-fit setup; `fill_rho_ion + fill_vbar` takes only `6.1 ms` on GPU!
- **Forces slashed `7×`** (`255 → 32–36 ms`): 1st-derivative-only `gpw_pot_force` (`8.2 ms` GPU) + `force_rho_ion + force_vbar` (`6.8 ms` GPU) + 2-center `T + V_nl` (`14.9 ms` CPU).
- **Fine-grid chain (`2.98M` voxels at `h=0.18`):** only **`18–19 ms/call`** for warm-started DST Poisson + `remove_moment=9` + FD6 PBE XC + 6th-order restrict!

### Table B — Hybrid Functionals (B3LYP & $\omega$B97X): Shadow MD (1 cycle, COSX `K=3`, `cosx_carry=0.05`) [ms]

| Functional | Engine / Basis | Normal [ms] | Profiled [ms] | Setup | GPW / (J+XC) | COSX `SCF: K` | COSX `force: K` | Non-K Force |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B3LYP** | **PySCF GPW** `gth-dzvp-molopt-sr` (`h=0.18`) | 1660 | 1658 | 130 | 292 (`grid` **39.6**) | 552.5 | 571.4 | **38** |
| **B3LYP** | **PySCF AE** `def2-svp` (Becke L2) | 1089 | 1203 | 200 | 274 (`XC_cpu` 70) | 131.6 | 180.4 | 280 |
| **$\omega$B97X** | **PySCF GPW** `gth-dzvp-molopt-sr` (`h=0.18`) | 2375 | 2368 | 134 | 371 (`grid` **123**) | 879.1 | 862.9 | **37** |
| **$\omega$B97X** | **PySCF AE** `def2-svp` (Becke L2) | 1170 | 1241 | 205 | 227 (`wb97` 15.6) | 172.9 | 216.8 | 285 |

---

## 4. Root-Cause Diagnosis: Remaining Gap vs GPAW & vs AE Hybrids

Profiling exposed **three concrete, quantitative reasons** for the remaining time in GPW PBE (`335–423 ms` vs GPAW `65 ms`) and GPW hybrids (`1660 / 2375 ms` vs AE `1089 / 1170 ms`):

1. **COSX on generally contracted `gth-dzvp-molopt-sr` (`1,124 ms` B3LYP / `1,742 ms` $\omega$B97X vs `312 / 390 ms` on segmented `def2-svp` — 3.6–4.5× slower!):**
   - `gth-dzvp-molopt-sr` shares 5 primitives across every shell (`avg_prim = 5.0` → **25 primitive pairs** per shell pair), whereas `def2-svp` is segmented (`avg_prim ≈ 1.8` → ~3 primitive pairs).
   - **Next high-ROI optimization:** Either (a) prune tiny primitive coefficients / split MOLOPT contractions or (b) evaluate COSX exact exchange in a smaller segmented auxiliary basis (ADMM-COSX, CP2K's standard hybrid trick!). Cutting COSX back to `def2-svp` cost would drop **GPW B3LYP shadow to ~850 ms** and **GPW $\omega$B97X shadow to ~1,020 ms** — beating AE on BOTH GGA and hybrids!
2. **Diffuse Gaussian tail (`rc_s = 12.2 Bohr`) & 2-level fine tight blocks in `gth-dzvp-molopt-sr` vs GPAW's confined NAOs (`rcut ≈ 7.5 Bohr`):**
   - On `gth-dzvp-molopt-sr`, every shell has a tight component (`avgMt = 37` vs `8` on `gth-dzvp`) AND a diffuse `0.082` primitive (`avgM = 170` across `900` coarse blocks vs `110` across `450` blocks in GPAW).
   - In `ShadowMD`, `gpw.py:grad()` currently runs a **2nd** `project_density(dm_out, write_X=True)` + `solve_from_rho_f()` (`~115 ms` at `h=0.18`, `~85 ms` at `h=0.20`), because `dm_out != dm_in`. Implementing the exact Harris-Foulkes / XL-BOMD shadow force using `v_eff[dm_in]` (or avoiding `write_X=1` full $M^2$ GEMM via $N_{\text{occ}} = 70$ MO-basis density projection!) would cut PBE GPW shadow MD from **`335–423 ms → ~160–200 ms`**.
3. **Host CPU overhead in ShadowMD (`120 ms` vs GPAW's `20 ms`):**
   - `density extrapolation` (`24 ms`) + `diagonalization` (`14 ms`) + `density to orbitals` (`12 ms`) + `GTH T+V_nl` setup & force (`29 ms`) + `skin/tasks` (`10 ms`) + `other` (`14 ms`) = `~103 ms` on CPU. Porting GPAW's GPU Newton-LCAO (`orbital_step.cl`) + GPU Lowdin extrapolation would remove `~50 ms` of host time.
