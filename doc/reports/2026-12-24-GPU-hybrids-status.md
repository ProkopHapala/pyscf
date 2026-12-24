# GPU hybrids: what works, open issues, plans (2026-12-24)

Overview; numbers and derivations are in the linked reports. Machine: GTX 1650 (4 GB), shared with other programs, so timings vary by up to 50 %. Branch `gpu-exact-exchange`.

## What works

| feature | code | details |
|---|---|---|
| Exact exchange by density fitting, global and range-separated, closed and open shell | `df_k.py`, `k_backend=2` (default) | `../tasks/GPU_exact_exchange.md` |
| Its forces | `k_force.py` | `2026-12-24-wB97M-V-GPU.md` |
| Meta-GGA density and potential, VV10 (wB97M-V) | `xc_grid.py`, `vv10.py` | `2026-12-24-wB97M-V-GPU.md` |
| Seminumerical exchange without a tensor, SCF and forces | `cosx.py`, `k_backend=3` | `2026-12-24-COSX-GPU.md` |
| XC and VV10 on a coarse grid + fine grid correction | `two_grid.py`, `xc_coarse_level=0` | `2026-12-24-two-grid-XC.md` |
| Density extrapolation for MD and optimization | `scf/dm_extrapolate.py` | `2026-12-23-box-gemm-review.md` |

## Which settings

    apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval=..., k_backend=..., xc_coarse_level=...)

| case | settings |
|---|---|
| PBE, PBE0, small molecules | defaults |
| other functionals | `xc_eval='cpu'` (only libxc runs on the CPU) |
| hybrids, about 5 rings and more | `k_backend=3` |
| wB97M-V, meta-GGA | `xc_eval='cpu', xc_coarse_level=0`, and `mf.nlcgrids.level = 1` before the profile |
| degenerate radicals with COSX | `mf.with_df.cosx_levels = (2, 2)` before the profile |

Compare energies only between runs with the same `k_backend`, `cosx_levels[-1]`, `grids.level` and `nlcgrids.level`.

## Relaxation and barrier of malonaldehyde with `symmetric_barrier.py --gpu`

| | barrier CPU | barrier GPU | time CPU | time GPU |
|---|---|---|---|---|
| PBE/def2-TZVP | 32.69 meV | 32.71 meV | 163 s | 11 s |
| PBE0/def2-TZVP | 80.55 | 80.55 | (with Hessian) | 19 s |
| PBE0/def2-SVP | 72.48 | 72.48 | 69 s | 8 s |

Both minimum and barrier top are relaxed. CPU values are from `results/stage1/barriers.csv`; the load of the machine at that time is unknown, so the ratio is only a guide. GPU with 4 threads.
PBE: 32 geometries, 5.7 SCF cycles on average (12 at the start, 4 at the end), SCF including setup 7.2 of 11.3 s: this is what a looser SCF in the first steps could reduce.

## Open issues

- COSX and DF energies differ by 40-300 uHa; barriers agree to 0.1 meV.
- NVE with COSX tested for 44 fs of benzene only. Grid weights are not differentiated.
- Two-grid XC and COSX: energies of a single arbitrary density (`mf.energy_tot(dm)`) are coarse grid values. COSX applies its correction only near convergence too.
- COSX: another SCF solution is possible for degenerate radicals (benzene anion, 0.17 mHa higher).
- DF exchange with the wB97M-V operator stalls at |g| = 1e-5 (benzene); the default threshold 5e-5 is fine.
- PBE0 with `conv_tol_grad=1e-5` follows FP32 noise and can need 40-50 cycles (malonaldehyde).
- Two-grid XC not timed for larger molecules; no gain for MD of benzene.
- Hessians, TDDFT with VV10 and `grid_response=True` run on the CPU.
- `df.py`, `df_k.py` etc. are tested on NVIDIA only.

## Plans, in this order

1. ~~GPU option in the barrier script~~ **done**: `symmetric_barrier.py --gpu` in SPAMMM/ERC2026, results below. Next: the other scripts there, if needed (closed shell only so far).
2. **Fewer SCF cycles**: 12 for malonaldehyde, 15-21 for the ribbons. Better first density, looser SCF during the first steps of a relaxation.
3. **Shadow dynamics**, one SCF step per geometry: prototype works for relaxation (3x fewer Fock builds, 1.0-1.3x in time for malonaldehyde). MD not tested. See `../tasks/Shadow_dynamics.md`.
4. **Setup and first cycle**, now the largest part of a relaxation or MD step of a small molecule (340 of 697 ms for wB97M-V, benzene): COSX grids on the GPU, reuse of plans and buffers between geometries. Forces are done: 1.4-2x faster (XC potential reused, Coulomb beside XC and exchange, nuclear attraction on the GPU for all profiles), see `../tasks/Shadow_dynamics.md`.
5. Several geometries at once on the GPU (scans, finite differences). Measure GPU utilization first.
6. AFM: connect `GTOGridProjector` to the spammm code (`../tasks/Accelerate_pySCF_SCF_setup_and_GTO_grid.md`).

Not worth it at this size: libxc of wB97M-V on the GPU (at most 13 ms of 124 per cycle before the coarse grid), diagonalization on the GPU.
To re-check: `../tasks/Accelerate_DF_cderi_setup.md`; large molecules can now run without `_cderi`.
