# doc/reports

Dated benchmarks, experience lessons, and session reports. Older chronological passes are not rewritten — append new `YYYY-MM-short-topic.md` files.

Living guides (cookbooks, path docs) stay in [`../`](../). Kernel design rules: [`../opencl-kernel-cookbook.md`](../opencl-kernel-cookbook.md).

## Benchmarks and acceptance

- **CPU_benchmark.md** — benzene PBE scaling, bottleneck waterfall, one-SCF-cycle Amdahl
- **GPU_benchmark.md** — benzene XC stage timings (RTX 3090); hybrid OTF + split-K
- **GPU_benchmark_1650.md** — same methodology on GTX 1650 / i5-12500H
- **dft_profiling_results.md** — early CPU DFT baseline (`profile_dft.py`)
- **dimer_scan_benchmarks.md** — inter-fragment E(z) parity across XC paths
- **acceptance_2026-07-11.md** — CPU/GPU rigor + performance acceptance; large-mol Amdahl

## Experience / session lessons

- **CPU_optimixation_experience.md** — CPU smallDFT strategies, caveats, false premises
- **GPU_optimixation_experience.md** — GPU XC lessons from the benzene arc
- **GPU_1650_lessons_2026-07-17.md** — GTX 1650 day: spills, screening, roadmap
- **GPU_screened_splitk_2026-07-17.md** — RTX 3090 screened split-K session

## Topic reports

- **rho_vmat_vxc_GPU_optimization.report.md** — master XC optimization arc (Parts 1–10)
- **GTO_FDBM_grid_projection.md** — FDBM uniform-grid GTO ρ (tiled Hermite); multi-ζ vs split-ζ; GPU boxes; pentacene **~0.10 s vs 17.7 s** numint (~170×); not XC Becke ρ
- **DF_cderi_setup_and_hygiene.md** — RI/`_cderi` build; `DF.storage` + `prepare_df_for_scf`; selective OMP (~5% vs OMP=4); amortize / GPU TRSM roadmap
- **2026-07-SCF_setup_breakdown.md** — PTCDA e2e setup; GPU DF accuracy bounds; SCF convergence figure `figures/2026-07-gpu-df-scf-convergence.png`

## Chronological passes

| Date | Report | Summary |
|------|--------|---------|
| 2026-03 | [2026-03-rho-itile-host-setup.md](2026-03-rho-itile-host-setup.md) | ρ `iTile` inner loop; pre-SCF `setup_*` |
| 2026-07 | [2026-07-dimer-scan-xc-paths.md](2026-07-dimer-scan-xc-paths.md) | Dimer E(z): all GPU XC paths vs CPU |
| 2026-07 | [GTO_FDBM_grid_projection.md](GTO_FDBM_grid_projection.md) | FDBM GTO ρ (not XC); Hermite tiled + GPU boxes; pentacene ~170× vs numint; multi≈split |
| 2026-07 | [DF_cderi_setup_and_hygiene.md](DF_cderi_setup_and_hygiene.md) | DF `_cderi` setup: RI math, storage hygiene, OMP bump results, GPU TRSM roadmap |
| 2026-07 | [2026-07-SCF_setup_breakdown.md](2026-07-SCF_setup_breakdown.md) | Setup A0→A2: 8.9→2.1 s; GPU DF J parity; **f32 DF SCF ~8 mHa offset** + convergence figure |
