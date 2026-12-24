# Seminumerical exchange (COSX) on the GPU: prototype

Question: can K and its force avoid the nao^2 x naux tensor, which limits DF exchange by matrix products, transfers and card memory?

    F_n(g) = w_g sum_m phi_m(g) (P D)_mn,   G_m(g) = sum_n F_n(g) int m n v(|r - r_g|) dr,   K = P^T sum_g phi(g) G(g)^T,   P = (1 + S_num^-1 S) / 2

Every grid point is one work item that writes its own column of G: no races, no reduction. Integrals: Obara-Saika per primitive pair, contraction, one horizontal recursion per shell pair;
1/r and erf(wr)/r in one pass; shell pairs skipped per 64-point tile. FP32 throughout. Grids: those of `pyscf.sgx`.
Code: `expamples_prokop/cosx_proto_gpu.py` (kernels), `cosx_proto_accuracy.py`, `cosx_proto_bench.py`. Not connected to SCF or gradients.

## Accuracy (PBE0 densities, full exchange; PBE0 uses 1/4 of it)

Barrier error (PySCF CPU COSX, overlap fit), against exact K:

| grid level | malonaldehyde def2-TZVP | formic acid dimer def2-SVP |
|---|---|---|
| 0 | -2.6 meV | -7.9 meV |
| 1 | -0.28 meV | +0.74 meV |
| 2 | -0.11 meV | -0.93 meV |
| 3 | -0.04 meV | -0.04 meV |

GPU integrals against the CPU COSX on the same grid: 0.5-0.8 uHa (malonaldehyde, 3 rings level 1), 5.5 uHa (3 rings level 2).
Without the overlap fit level 1 is off by up to 5.5 meV: the fit is needed.

Max force error against DF [Ha/bohr], grid weights not differentiated:

| | malonaldehyde SVP L1 / L2 | malonaldehyde TZVP L1 / L2 | 3 rings SVP L1 / L2 |
|---|---|---|---|
| as PySCF without grid response | 1.4e-3 / 1.3e-4 | 1.2e-3 / 1.4e-4 | 2.4e-3 / 3.2e-4 |
| + derivative of the overlap fit | 6.5e-4 / 6.5e-5 | 2.3e-4 / 6.3e-5 | 1.4e-3 / 6.7e-5 |

DF itself differs from exact by 2-4e-5. The added term needs only one-electron matrices.

## Time of a complete K build, both spins, def2-SVP anions

| | COSX L1 | of which integrals (GPU) | DF K | DF tensor (once per geometry) |
|---|---|---|---|---|
| 3 rings (nao 331) | 0.18 s | 0.10 s | 0.24 s | 2.1 s |
| 7 rings (nao 595) | 0.76 s | 0.34 s | 1.8 s | 21 s (+3.5 s first K) |

Level 2 costs about twice level 1. The force needs one such build plus grad phi; it was computed here on the CPU and not timed.

## To do for production
- matrix products are dense: use the 64-point box AO lists; K must be summed in blocks of 512 points with FP64 accumulation (8192-point FP32 blocks: 121 uHa error, 512: 15 uHa)
- setup of the prototype runs on the CPU (1.5 s for 3 rings, 9 s for 7 rings): AO values, S_num and grid must move to the GPU
- level 1 for SCF, one level 2 step for the final energy and force; check SCF convergence, NVE drift and barriers with self-consistent densities
