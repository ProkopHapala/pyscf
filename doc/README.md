# doc

Notes, architecture, and agent guidance for PySCF OpenCL DFT GPU work and CPU smallDFT.

**Start here:** [`reports/2026-12-24-GPU-hybrids-status.md`](reports/2026-12-24-GPU-hybrids-status.md) (GPU status, settings, open issues, plans) · [`opencl_gpu_paths_cookbook.md`](opencl_gpu_paths_cookbook.md) (GPU path knobs) · [`smallDFT_cpu_path.md`](smallDFT_cpu_path.md) (CPU grid-parallel XC) · [`topical_audit.md`](topical_audit.md) (cross-topic status).

## Layout

| Folder | Contents |
|--------|----------|
| *(root)* | Living guides — edit when code changes |
| [`reports/`](reports/) | Dated benchmarks, experience, session reports |
| [`chats/`](chats/) | Pre-implementation AI discussions (`# USER` / `# GPT`) |
| [`tasks/`](tasks/) | Active fork tasks and next steps |
| [`AGENTS/`](AGENTS/) | Agent skills, protocols, workflows |

## Living guides (root)

- **opencl_gpu_paths_cookbook.md** — SCF integration map, valid backends, named profiles, static pre-SCF prep
- **smallDFT_cpu_path.md** — CPU C/OpenMP XC: layout, kernels, API, parity
- **opencl_xc_architecture.md** — quantities, array layouts, memory budgets, OTF vs precomp
- **OpenCL_XC_execution.md** — one SCF cycle: eval_ao / ρ / vmat; once vs every `get_veff`
- **OpenCL_rho_vmat_how_it_works.md** — how GPU XC hooks into `get_veff` / `XCGridPlan`
- **opencl-xc-developer-guide.md** — hot-path checklist, hoisting, debugging workflow
- **opencl-kernel-cookbook.md** — kernel design rules (gather/scatter, tiling, local mem)
- **opencl_rho_precomp_layout.md** — ρ projection memory layout (precomp GTO path)
- **df_storage_and_benchmark_hygiene.md** — DF `storage`, HDF5 traps, Amdahl hygiene; **GPU f32 DF accuracy / conv_tol floors**; detailed report → [`reports/DF_cderi_setup_and_hygiene.md`](reports/DF_cderi_setup_and_hygiene.md); e2e + SCF figure → [`reports/2026-07-SCF_setup_breakdown.md`](reports/2026-07-SCF_setup_breakdown.md)
- **quintic_hermite_spline.md** — cubic vs quintic Hermite radial spline study
- **Optimization_guidelines.md** — critique / refinement notes for perf skills
- **topical_audit.md** — implementation map, parity status, open issues

## Folders

- **reports/** — CPU/GPU benchmarks, experience lessons, acceptance, FDBM ρ, chronological passes — see [`reports/README.md`](reports/README.md)
- **chats/** — pre-impl discussions (ToOpenCL, smallDFT plans, low-rank notes) — see [`chats/README.md`](chats/README.md)
- **tasks/** — SCF setup / FDBM GTO ρ / DF `_cderi` — see [`tasks/README.md`](tasks/README.md)
- **AGENTS/** — skills (`gpu-optimize`, `numerical-parity`, …), protocols, workflows
