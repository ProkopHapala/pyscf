# doc/chats

Pre-implementation AI discussions (often `# USER` / `# GPT …` turn headers). Not authoritative after the work lands — prefer living guides in `doc/` and evidence in `doc/reports/`.

- **ToOpenCL.chat.md** — early GPU port: what to offload (grid XC vs DF J/K), backend map
- **speedup_dft_small.chat.md** — small-molecule DFT bottlenecks, low-rank SCF motivation
- **CPU_small_DFT.chat.md** — plan for grid-parallel CPU XC (pre-`smallDFT`); host specs
- **GPU_smallDFT_optimization.chat.md** — further vmat/kernel improvement discussion
- **low_rank_perturbation.chat.md** — multigrid / coarse-subspace ideas for electronic structure
