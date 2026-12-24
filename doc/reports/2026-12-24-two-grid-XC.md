# XC and VV10 on two grids

`apply_gpu_profile(mf, 'production_box_gemm_gto', xc_eval='cpu', k_backend=3, xc_coarse_level=0)`; off by default. Code `pyscf/OpenCL/two_grid.py`, tests `tests/test_two_grid_xc.py`.

Why: malonaldehyde wB97M-V/def2-TZVP, grid 3, one cycle: XC 124 ms (density 44, libxc 13, potential 32, rest mostly VV10), K 12 ms, J 5 ms. Moving libxc to the GPU could save at most 13 ms; fewer points reduce everything.

Every cycle uses the coarse grid. The fine grid is evaluated once, at the first density D* that changes by less than 1e-2, and enters to first order in D - D* (formula in the module). It is evaluated again if D moves by more than 1e-2.

## Results (malonaldehyde, def2-TZVP, grid 3, VV10 grid 1, COSX, 4 threads; minimum and barrier top)

| | thresholds | SCF fine | SCF coarse 0 | cycles fine / coarse | max energy error | barrier error | max force error |
|---|---|---|---|---|---|---|---|
| wB97M-V | default | 1.77, 1.63 s | 0.69, 0.66 s | 11, 10 / 13, 12 | 0.7 uHa | 0.03 meV | 9e-6 |
| wB97M-V | 1e-5 | 2.27, 1.95 s | 0.80, 0.88 s | 15, 13 / 17, 19 | 0.8 uHa | 0.02 meV | 4e-6 |
| PBE0 | default | 0.56, 0.56 s | 0.46, 0.41 s | 11, 11 / 14, 12 | 1.2 uHa | 0.02 meV | 5e-6 |

Coarse level 1 needs no extra cycles and has smaller errors, but wB97M-V takes 1.1 s.

NVE of benzene, PBE0/def2-SVP, grid 2, 60 steps: E_tot follows the fine grid run to 3.4 uHa (it oscillates by 131 uHa anyway), but a step takes 347 instead of 295 ms, because both grids are rebuilt for every geometry and there are only ~4 cycles.

## Limits
- Use it for meta-GGA + VV10 single points and optimizations; no gain for MD of small molecules with PBE/PBE0.
- Only densities close to convergence are corrected: a single `mf.get_veff(dm=...)` or `mf.energy_tot(dm)` of an arbitrary density gives coarse grid values.
- Not timed for larger molecules.
