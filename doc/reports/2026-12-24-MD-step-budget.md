# Time budget of one MD step (new geometry, SCF, forces)

Measured 2026-12-24, GTX 1650, 4 threads, def2-SVP, XC grid level 2, 0.5 fs, `conv_tol_grad = 1e-5`. Times scatter by 10 % and more.

- Reproduce: `expamples_prokop/profile_md_step.py benzene|PTCDA [--xc PBE0] [--k 3] [--py]`; method as in GPAW (`profile_shadow_md.py`).
- wall = exclusive time of a stage, `queue.finish()` at its borders. GPU, copy = event times of the device. host = the rest: Python, NumPy, LAPACK, starting and waiting.
- The DF setup job runs in a worker thread, so the split between its stages and the others (J pair maps, DF other) is approximate.

## 1. Where the time goes

| ms per step (profiled) | GPU | copies | host |
|---|---|---|---|
| benzene PBE | 43 | 1 | 94 |
| benzene wB97M-V, COSX | 410 | 4 | 233 |
| PTCDA PBE | 749 | 12 | 847 |
| PTCDA PBE0, COSX | 2470 | 14 | 1205 |

Copies do not matter. With PBE the GPU is idle more than half of the step. Little of the host time is Python loops; most is dense linear algebra on one thread and NumPy passes over large arrays.

## 2. Which tool for which part

Test on the box mask of PTCDA (5926 boxes x 204 shells), 4 threads, identical results: NumPy 61 ms, C 1.0 ms, Numba 1.2 ms (+0.6 s compilation), Codon 1.9 ms (+1.3 s, once). The compiled ones are equal in practice. C is used because the repo builds it already; Codon would add a runtime library to ship without being faster. It is an option for longer code with many index loops.

| Part (host ms, PTCDA PBE) | Tool | Status |
|---|---|---|
| active AOs of boxes, grid sort, potential matrix tasks (63 + 35 + 19) | C/OpenMP, `lib/smalldft/box_plan.c` | done: 2 + 2 + 3 |
| COSX grids (CPU: 388 + 1096 ms for the two levels) | GPU, Becke kernel of the XC grid (LKO needs only another distance) | done: 10 + 22 |
| diagonalization (199, 33 per cycle) | GPU: orbital step from the last orbitals, matrix products only, as in GPAW | next. More BLAS threads do not help (24 ms with 1 and 4), nor does computing only the lowest orbitals |
| J in the SCF: density and potential to primitives (156) | GPU, sparse products beside the J kernel | open |
| force: J pair densities (63) | C or Codon: loops over Hermite indices, now NumPy | open |
| density extrapolation (58), DIIS (44), energy, gradient (43) | GPU matrix products, together with the orbital step | open |
| one-electron integrals (30), checkpoint file (9) | CPU, libcint; the file can be switched off (`mf.chkfile = None`) | leave |

Not for the GPU: small tables, integrals of libcint, file access. For hybrids of this size K (1.27 s in the SCF, 0.53 s in the forces) is mostly GPU time: only fewer builds help (shadow dynamics), not less host work.

## 3. Step times before and after the first two rows

| normal step, ms | before | after |
|---|---|---|
| benzene PBE | 137 | 121 |
| benzene wB97M-V | 648 | 603 |
| PTCDA PBE | 1628 | 1570 |

Setup, wall: 36 -> 22, 114 -> 52, 174 -> 98 ms. PTCDA PBE0 was not measured before; its COSX grids alone took about 1.5 s per geometry.

## 4. Raw tables (after)

```
== benzene PBE/def2-svp grid 2 coarse None K 3: 114 AOs, 99480 points, 4.7 cycles | normal 121 ms per MD step, profiled 140 ms = GPU 43 + copies 1 + host 94 | load 7.2
stage                                calls    wall     GPU   copy    host  [ms per MD step]
SCF: XC density, matrix                5.7    29.3    27.0    0.1     2.3
force: J + nuclei                      1.0    22.0     8.8    1.1    12.1
force: J pair densities                2.0    14.3     0.0    0.0    14.3
SCF: J                                 5.7    10.0     0.0    0.0    10.0
SCF: diagonalization                   4.7     9.1     0.0    0.0     9.1
force: XC                              1.0     8.5     6.0    0.2     2.2
setup: XC plan, buffers                1.0     6.9     0.3    0.0     6.6
setup: J (DF) other                    1.0     5.7     0.1    0.0     5.5
SCF: checkpoint file                   4.7     5.4     0.0    0.0     5.4
setup: grids                           1.0     5.4     0.2    0.0     5.1
SCF: loop, energy, gradient            1.0     4.5     0.0    0.0     4.5
SCF: Fock, DIIS                        9.3     3.0     0.0    0.0     3.0
other                                  3.0     3.0     0.0    0.0     3.0
SCF: one-electron integrals            3.0     2.2     0.0    0.0     2.2
XC functional                          5.7     2.1     0.7    0.0     1.4
SCF: density extrapolation             2.0     1.9     0.0    0.0     1.9
setup: AO tables                       2.0     1.8     0.0    0.0     1.8
SCF: veff other                        5.7     1.1     0.0    0.0     1.1
setup: grid sort                       1.0     0.6     0.0    0.0     0.6
setup: potential matrix tasks          1.0     0.5     0.0    0.0     0.5
setup: active AOs of the boxes         1.0     0.5     0.0    0.0     0.5
   sum setup: wall 22, host 21
   sum SCF: wall 67, host 40
   sum force: wall 45, host 29
```

```
== benzene wB97M-V/def2-svp grid 2 coarse None K 3: 114 AOs, 99480 points, 4.0 cycles | normal 603 ms per MD step, profiled 645 ms = GPU 410 + copies 4 + host 233 | load 6.2
stage                                calls    wall     GPU   copy    host  [ms per MD step]
VV10                                   5.0   180.7   146.0    0.5    34.2
SCF: XC density, matrix               10.0   122.5   117.5    0.1     5.0
SCF: K                                10.0    65.4    59.7    0.1     5.6
XC functional                         10.0    64.1     0.0    2.2    61.9
force: K                               1.0    39.2    36.1    0.1     3.0
force: XC                              2.0    38.7    34.5    0.3     3.9
force: J + nuclei                      1.0    24.8    11.0    0.7    13.1
SCF: J                                 5.0    15.1     0.0    0.0    15.1
force: J pair densities                2.0    14.2     0.0    0.0    14.2
setup: grids                           4.0    13.2     0.5    0.0    12.6
setup: XC plan, buffers                3.0    10.4     0.6    0.0     9.8
SCF: diagonalization                   4.0     9.0     0.0    0.0     9.0
setup: J (DF) other                    1.0     7.2     0.2    0.0     7.1
setup: COSX overlap fit                8.0     5.7     3.7    0.0     2.0
setup: AO tables                       5.0     5.4     0.0    0.0     5.4
SCF: checkpoint file                   4.0     4.9     0.0    0.0     4.9
SCF: loop, energy, gradient            1.0     4.8     0.0    0.0     4.8
other                                  3.0     3.3     0.0    0.0     3.3
setup: COSX pairs                      1.0     2.8     0.0    0.0     2.8
SCF: Fock, DIIS                        8.0     2.8     0.0    0.0     2.8
setup: COSX boxes, chunks              2.0     2.7     0.0    0.0     2.7
SCF: one-electron integrals            3.0     2.3     0.0    0.0     2.3
SCF: density extrapolation             2.0     2.0     0.0    0.0     2.0
setup: grid sort                       4.0     1.9     0.0    0.0     1.9
setup: active AOs of the boxes         4.0     1.6     0.0    0.0     1.6
SCF: veff other                        5.0     1.3     0.0    0.0     1.3
setup: potential matrix tasks          2.0     0.7     0.0    0.0     0.7
setup: other                           1.0     0.3     0.0    0.0     0.3
   sum setup: wall 52, host 47
   sum SCF: wall 230, host 53
   sum force: wall 117, host 34
```

```
== PTCDA PBE/def2-svp grid 2 coarse None K 3: 460 AOs, 379216 points, 6.2 cycles | normal 1570 ms per MD step, profiled 1608 ms = GPU 749 + copies 12 + host 847 | load 4.8
stage                                calls    wall     GPU   copy    host  [ms per MD step]
SCF: XC density, matrix                7.0   377.0   367.6    0.9     8.5
SCF: J                                 7.0   350.9   181.1    6.0   163.8
SCF: diagonalization                   6.0   216.3     0.0    0.0   216.3
force: J + nuclei                      1.0   113.9   100.9    1.5    11.5
force: XC                              1.0   100.1    82.8    2.9    14.3
force: J pair densities                2.0    66.2     0.0    0.0    66.2
other                                  3.0    65.3     0.0    0.0    65.3
SCF: density extrapolation             2.0    64.5     0.0    0.0    64.5
SCF: Fock, DIIS                       12.0    51.6     0.0    0.0    51.6
SCF: loop, energy, gradient            1.0    46.4     0.0    0.0    46.4
SCF: one-electron integrals            3.0    33.4     0.0    0.0    33.4
setup: J pair maps                     1.0    30.6     3.2    0.0    27.5
setup: grids                           1.0    20.3     5.0    0.1    15.3
setup: XC plan, buffers                1.0    19.7     0.0    0.0    19.7
SCF: checkpoint file                   6.0    14.0     0.0    0.0    14.0
setup: J (DF) other                    1.0    12.9     5.0    0.1     7.8
setup: AO tables                       2.0     7.6     0.0    0.0     7.6
XC functional                          7.0     5.0     3.0    0.0     2.0
SCF: veff other                        7.0     4.4     0.0    0.0     4.4
setup: potential matrix tasks          1.0     2.6     0.0    0.0     2.6
setup: grid sort                       1.0     2.2     0.0    0.0     2.2
setup: active AOs of the boxes         1.0     2.1     0.0    0.0     2.1
setup: other                           1.0     0.4     0.0    0.0     0.4
   sum setup: wall 98, host 85
   sum SCF: wall 1159, host 603
   sum force: wall 280, host 92
```

```
== PTCDA PBE0/def2-svp grid 2 coarse None K 3: 460 AOs, 379216 points, 7.0 cycles | normal 4035 ms per MD step, profiled 3689 ms = GPU 2470 + copies 14 + host 1205 | load 4.1
stage                                calls    wall     GPU   copy    host  [ms per MD step]
SCF: K                                14.0  1266.1  1062.0    1.8   202.3
force: K                               1.0   534.4   472.6    0.4    61.4
SCF: J                                 7.0   440.2   259.3    6.2   174.7
SCF: XC density, matrix                7.0   393.7   384.6    0.9     8.1
SCF: diagonalization                   6.0   204.0     0.0    0.0   204.0
force: J + nuclei                      1.0   143.6   130.0    1.5    12.1
force: XC                              1.0   100.2    83.9    2.4    14.0
setup: COSX overlap fit               10.0    89.1    55.9    0.3    33.0
force: J pair densities                2.0    65.9     0.0    0.0    65.9
other                                  3.0    62.1     0.0    0.0    62.1
SCF: density extrapolation             2.0    61.4     0.0    0.0    61.4
setup: grids                           3.0    53.3    15.6    0.2    37.6
SCF: loop, energy, gradient            1.0    45.6     0.0    0.0    45.6
setup: J pair maps                     1.0    40.4     0.0    0.0    40.4
SCF: Fock, DIIS                       12.0    38.4     0.0    0.0    38.4
setup: J (DF) other                    1.0    35.2     0.0    0.0    35.2
SCF: one-electron integrals            3.0    33.7     0.0    0.0    33.7
setup: XC plan, buffers                1.0    18.0     3.2    0.0    14.8
setup: COSX pairs                      1.0    17.3     0.0    0.0    17.3
SCF: checkpoint file                   6.0     9.5     0.0    0.0     9.5
SCF: veff other                        7.0     8.0     0.0    0.0     8.0
setup: COSX boxes, chunks              2.0     8.0     0.0    0.0     8.0
setup: AO tables                       3.0     5.8     0.0    0.0     5.8
XC functional                          7.0     4.7     3.0    0.0     1.7
setup: grid sort                       3.0     3.8     0.0    0.0     3.8
setup: active AOs of the boxes         3.0     3.8     0.0    0.0     3.8
setup: potential matrix tasks          1.0     2.6     0.0    0.0     2.6
setup: other                           1.0     0.5     0.0    0.0     0.5
   sum setup: wall 278, host 203
   sum SCF: wall 2501, host 786
   sum force: wall 844, host 153
```
