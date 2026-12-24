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
- **2026-12-12-GTX1650-XC-bottleneck-analysis.md** — corrected same-grid GTX 1650 stage re-benchmark; kernel-level rho/vmat bottleneck anatomy; ranked untried-idea list (input for the box-GEMM round)
- **2026-12-12-GTX1650-XC-MD-optimization-report.md** — spatial-box compact-AO GEMM + direct-GTO `native_exp2` XC (**11–12×** vs screened split-K), Tier-1 radial kernel fixes, GPU Becke + fast grid sort (**18×**), hybrid CPU–GPU overlap MD step (**PTCDA 13.3 s → 3.06 s**); current production reference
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
| 2026-12 | [2026-12-12-GTX1650-XC-bottleneck-analysis.md](2026-12-12-GTX1650-XC-bottleneck-analysis.md) | Same-grid fix of the 1650 benches; rho/vmat kernel anatomy; optimization idea list |
| 2026-12 | [2026-12-12-GTX1650-XC-MD-optimization-report.md](2026-12-12-GTX1650-XC-MD-optimization-report.md) | **box_gemm / box_gemm_gto**: XC 550→47 ms on PTCDA (1650); grids 18×; MD step 4.4× vs old GPU / 11.1× vs CPU 4t |
| 2026-12 | [2026-12-23-box-gemm-review.md](2026-12-23-box-gemm-review.md) | Review of box_gemm: re-measured timings, 7 defects + fixes, vmat block fusion + phi cache (PTCDA XC 50 -> 44 ms); J-only DF + overlapped setup; GPU XC, J and nuclear forces, density extrapolation, direct GPU J (PTCDA MD step 15.8 -> ~1.4 s) |
| 2026-12 | [2026-12-24-GPU-hybrids-status.md](2026-12-24-GPU-hybrids-status.md) | **Overview**: what works for hybrids on the GPU, which settings, open issues, plans |
| 2026-12 | [2026-12-24-two-grid-XC.md](2026-12-24-two-grid-XC.md) | XC + VV10 on a coarse grid with a fine grid correction: wB97M-V SCF 2.5x faster |
| 2026-12 | [2026-12-24-COSX-GPU.md](2026-12-24-COSX-GPU.md) | Seminumerical exchange, SCF and forces: 7 rings PBE0 75 -> 29 s |
