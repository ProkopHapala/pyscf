# doc/tasks

Active performance / feature tasks for the local PySCF fork (FDBM AFM path).

- **Accelerate_pySCF_SCF_setup_and_GTO_grid.md** — GPU SCF setup + GTO ρ on FDBM grids; screen/rmax done; e2e breakdown → `doc/reports/2026-07-SCF_setup_breakdown.md`; ρ → `doc/reports/GTO_FDBM_grid_projection.md`
- **Accelerate_DF_cderi_setup.md** — DF `_cderi`; kernels landed (compact int3c + GPU whiten); harness integration open; e2e+accuracy → `doc/reports/2026-07-SCF_setup_breakdown.md`
- **Shadow_dynamics.md** — idea + inventory (Dec 2026): one SCF step per MD step as in DFTB+ / rust_dftb / GPAW; expected gain, plan
- **GPU_exact_exchange.md** — implemented, waiting for review (Dec 2026): DF exchange matrix K on the GPU for PBE0, closed and open shell; timings, algorithm, tests
