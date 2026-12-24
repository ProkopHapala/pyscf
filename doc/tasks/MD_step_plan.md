# Plan: PTCDA with a range-separated hybrid in about 1 s per step

Goal: relaxation and MD step (new geometry, SCF, forces) of PTCDA, wB97X/def2-SVP, on the GTX 1650. Now about 4.5 s (one run: 4.8 s normal, 4.4 s profiled). Measured 2026-12-24 with `expamples_prokop/profile_md_step.py PTCDA --xc WB97X --warm 2 --steps 1`. Other systems and the choice of tools: `../reports/2026-12-24-MD-step-budget.md`.

## Current cost

| Part, ms | wall | GPU | host + copies |
|---|---|---|---|
| K in the SCF (7 cycles) | 1584 | 1369 | 215 |
| K force | 629 | 566 | 63 |
| J: SCF 442, forces 153 + 69 | 664 | 393 | 271 |
| XC density and matrix 373, force 101 | 474 | 445 | 29 |
| functional (libxc) | 255 | 0 | 255 |
| diagonalization 215, extrapolation 62, DIIS 55, energy and gradient 46 | 378 | 0 | 378 |
| setup of the geometry | 282 | 74 | 208 |
| other | 115 | 0 | 115 |
| **sum** | **4381** | **2848** | **1533** |

What follows from it:
- Without any host work the step would still take 2.8 s. Fewer SCF cycles are necessary.
- Work done once per geometry (setup, forces): 1.24 s. One SCF cycle costs 0.4 s on average; the first one of a geometry more, since K of the whole density is computed and not of a small change.
- GPU time with one cycle, estimated: forces 0.79 + setup 0.07 + SCF 0.28 = 1.15 s. Below 1 s therefore needs a faster K force too.

## Steps, by priority

Gains are estimates from the table. With one cycle per geometry the gains of 1, 3 and 4 shrink to a fraction, so the order is checked with the profiler after every step.

1. **Orbital update on the GPU instead of diagonalization.** Matrix products from the last orbitals, as `gpaw/OpenCL/orbital_step.py`. Up to 0.2 s, more with extrapolation and DIIS on the same matrices. Prerequisite of 2. Check: energy and forces equal to those with diagonalization within the SCF threshold, benzene and PTCDA; small gap and open shell must fail loudly or work.
2. **One SCF cycle per geometry** (`Shadow_dynamics.md`, prototype `expamples_prokop/shadow_relax.py`). 4.4 -> 1.5-2 s. Relaxation first, then MD; closed shell first. Check: same relaxed geometry as with converged SCF; energy drift of a short NVE run of benzene.
3. **wB97X functional on the GPU**, as PBE already. Up to 0.25 s now. Check: energy density and potential against libxc, also at small densities (FP32).
4. **Coulomb preparation.** Density to primitives and back on the GPU (0.18 s in 7 cycles); pair densities of the forces in C (0.07 s). Check: existing J tests.
5. **K force.** 0.57 s GPU, on the fine COSX grid. Try a coarser grid, tighter screening, one pass for both operators. Check: force error against the fine grid and density fitting, below 1e-4 Ha/Bohr.
6. **Setup.** Plans and buffers reused between geometries, overlap fit and pair maps. Up to 0.2 s.

Not planned: one-electron integrals and libcint calls on the GPU (34 ms).

## Rules

One short job at a time, about 4 threads, limited memory; longer MD and larger molecules only after asking. Tests after every step. Results of every step are added here.

## Raw profile

```
== PTCDA WB97X/def2-svp grid 2 coarse None K 3: 460 AOs, 379216 points, 7.0 cycles | normal 4770 ms per MD step, profiled 4381 ms = GPU 2848 + copies 21 + host 1513 | load 4.4
stage                                calls    wall     GPU   copy    host  [ms per MD step]
SCF: K                                14.0  1583.9  1369.3    1.8   212.8
force: K                               1.0   629.4   566.2    0.4    62.8
SCF: J                                 7.0   441.7   253.1    6.1   182.5
SCF: XC density, matrix                7.0   372.7   360.9    0.9    10.8
XC functional                          7.0   255.1     0.0    6.8   248.3
SCF: diagonalization                   6.0   215.2     0.0    0.0   215.2
force: J + nuclei                      1.0   153.3   139.8    1.5    12.1
force: XC                              1.0   101.0    84.5    2.6    13.9
setup: COSX overlap fit               10.0    89.2    55.2    0.3    33.7
force: J pair densities                2.0    68.8     0.0    0.0    68.8
other                                  3.0    64.3     0.0    0.0    64.3
SCF: density extrapolation             2.0    62.2     0.0    0.0    62.2
SCF: Fock, DIIS                       12.0    55.1     0.0    0.0    55.1
setup: grids                           3.0    48.9    15.3    0.2    33.4
SCF: loop, energy, gradient            1.0    45.7     0.0    0.0    45.7
setup: J (DF) other                    1.0    42.8     0.0    0.0    42.8
setup: J pair maps                     1.0    41.6     0.0    0.0    41.6
SCF: one-electron integrals            3.0    33.7     0.0    0.0    33.7
setup: XC plan, buffers                1.0    17.9     3.2    0.0    14.6
setup: COSX pairs                      1.0    17.2     0.0    0.0    17.2
SCF: checkpoint file                   6.0     9.0     0.0    0.0     9.0
setup: COSX boxes, chunks              2.0     8.3     0.0    0.0     8.3
SCF: veff other                        7.0     8.2     0.0    0.0     8.2
setup: AO tables                       3.0     6.0     0.0    0.0     6.0
setup: active AOs of the boxes         3.0     3.6     0.0    0.0     3.6
setup: grid sort                       3.0     3.2     0.0    0.0     3.2
setup: potential matrix tasks          1.0     2.6     0.0    0.0     2.6
setup: other                           1.0     0.4     0.0    0.0     0.4
   sum setup: wall 282, host 207
   sum SCF: wall 2828, host 835
   sum force: wall 953, host 158
```
