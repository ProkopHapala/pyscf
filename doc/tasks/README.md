# doc/tasks

Active performance / feature tasks for the local PySCF fork (FDBM AFM path).

- **Accelerate_pySCF_SCF_setup_and_GTO_grid.md** — GPU SCF setup cost + GTO ρ on FDBM grids; setup screen/rmax fixes; ρ report → `doc/GTO_FDBM_grid_projection.md`
- **Accelerate_DF_cderi_setup.md** — DF `_cderi` residual (~5 s); selective OMP bump tried (**unsatisfactory** vs OMP=4); next = amortize / GPU TRSM / host strip pipeline
