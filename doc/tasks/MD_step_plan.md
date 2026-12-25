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

## Check of the one-cycle step (2026-12-25, before building it)

Prototype `shadow_relax.py:Shadow` (scalar extrapolation from 2 geometries, one Fock build, no second-build force term), PTCDA wB97X/def2-SVP, grid 2, six geometries in a straight line (0.008 Bohr rms per coordinate and step), other programs running (load 7-10):

- one-cycle step 2.42-2.55 s, of it forces 1.02-1.06 s; converged SCF at the same geometries 3.35-4.45 s (4-7 cycles; 6.5 s for the first one).
- So 1.4-1.8x, not the 2.2-3x estimated above. The rest, 1.4 s, is setup and one Fock build: the first build of a geometry is a full K, much more expensive than the average cycle.
- Error of the forces 1.5e-3 to 4.7e-3 Ha/Bohr (0.08-0.24 eV/A) at residuals of 0.8-15e-2. Too large for the end of a relaxation (fmax 0.01 eV/A) unless it falls with the step length, as it did for malonaldehyde. Not tested for PTCDA.

**Consequence: work done once per geometry comes first.** New order: K force and K of the first build (5), setup (6), then the one-cycle step (2), then 3 and 4.

## Relaxation of PTCDA with one SCF cycle per geometry (2026-12-25)

wB97X/def2-SVP, grid 2, BFGS, fmax 0.01 eV/A, from `data/xyz/PTCDA.xyz`; cooling pauses not counted. `shadow_relax.py relax shadow1-bfgs|bfgs data/xyz/PTCDA.xyz WB97X def2-svp .01 .4 2 .03 3 .1|0 2`. Single runs.

| | geometries | Fock builds | time | converged SCF at the end: E, max force |
|---|---|---|---|---|
| one cycle, `cosx_carry = 0.1` | 23 | 50 | 50.8 s | -1369.4939794, 0.0097 eV/A |
| converged SCF, final grid | 23 | 153 | 101.8 s | -1369.4939796, 0.0087 eV/A |

- Same minimum: rmsd 0.0008 A (largest 0.0023 A), bond lengths within 0.0004 A; the start was 0.056 A away.
- A step with one Fock build: 1.51-1.59 s, 2.7 s when the K correction was renewed (once, at geometry 18, among the steps with one build). Converged: 2.9-7.7 s, some steps disturbed by other programs; the same run before, stopped by the error below, took 81 s for 20 geometries, so ~90 s undisturbed (estimate). Speedup 1.8-2x.
- The first 7 geometries need up to 7 builds (residual > 0.03, large steps), later always one.

**Open: one run with converged SCF stopped at geometry 21 with "LinAlgError: Singular matrix".** The traceback was lost and it did not happen again (the same run again, 23 geometries; 35 PTCDA and 188 benzene geometries with small steps). Found on the way and fixed: the density extrapolation failed if all geometries so far are identical; that cannot be the cause at geometry 21. The COSX overlap fit was well conditioned in 280 grids; it now checks its GPU result and raises a clear error.

## Now (2026-12-25, evening)

PTCDA wB97X/def2-SVP, one cycle per geometry, `cosx_carry = 0.1`: **1.44-1.57 s per step** (relaxation and MD; before the changes of the next section). GPU kernels take ~1.0 s of it: exchange 0.50 (SCF 0.24, force 0.26), Coulomb 0.27, XC 0.20. Host work of ~0.5 s is spread over many parts of 20-50 ms. Below 1 s needs faster exchange and Coulomb kernels or a faster GPU, not more tuning of the host.

## Exchange (2026-12-25, night)

**Fewer integrals helped, faster kernels hardly.** PTCDA wB97X/def2-SVP, `ShadowScanner`, BFGS to 0.01 eV/A:

| | step with 1 Fock build | whole relaxation |
|---|---|---|
| medium grid + carried correction, max_residual 0.03 | 1.46 s | 53 s, 23 geometries, 50 builds |
| **coarse grid** + carried correction | **1.25 s** | 45 s, 24 geometries, 51 builds |
| the same, `max_residual = 0.1` (new default), first SCF to 1e-3 | 1.25 s | **40 s**, 24 geometries, 39 builds |

Same minimum in all runs: energy to 2e-7 Ha, bond lengths to 0.0002 A, max force of a converged SCF there 0.007-0.010 eV/A. Single runs; on a hot GPU (78 C) the same step takes up to 1.6 s.

- Force error along this path, max, Ha/Bohr: coarse grid 1e-3, medium 3e-4; with a correction from 0.05 Bohr away 7e-5 and 4e-5, from 0.1 Bohr 1.3e-4 and 8e-5. So the coarse grid (28k instead of 52k points) loses little. The error is ~2e-3 Ha/Bohr^2 x distance.
- `ShadowScanner` keeps a correction up to 10 Bohr^2/Ha x largest force of the last geometry (error ~2 % of the force), at least `cosx_carry`. Recommended `cosx_carry = 0.05`: same number of renewals for PTCDA as 0.1 and more accurate at the end. Energies of early geometries are off by up to ~1e-4 Ha: use optimizers that need only forces (BFGS, FIRE), or `cosx_carry = 0`.
- `max_residual = 0.1` also tested for malonaldehyde and distorted benzene, PBE0 and wB97X: same minima, up to 20 % fewer builds.

Integral kernels, 187 ms for one K on the medium grid, split with crippled kernels: arithmetic of the primitives ~100, memory ~64 (at the bandwidth limit), screening 22. The parts overlap, so removing one hides behind the others; the card also runs at its power limit (35 W).
- Screening shared by the 64 work items of a tile (bit mask) + factors of the second operator precomputed: 199 -> 190 ms. Kept, exact.
- Blocks of rows in local memory: 214 ms, slower, fewer threads fit. Removed.
- Dropping small primitives per tile: only 10 % of them. Not done.
- Not done: the tight primitives of a contracted s shell replaced by 2 points of a Gauss quadrature in 1/p for distant tiles; estimated 20-25 % of the integrals, about 50 ms per step.

## Coulomb (2026-12-25, night)

FP64 was 234 of the 286 ms GPU time of J and its force per one-cycle step (GTX 1650: FP64 at 1/32 of the FP32 speed). Now compensated FP32 sums, FP64 only for contributions above 1e-2 (before 1e-4), and above 3e-4 for the density fit (`j_engine.py`: `FP64_CUT`, `DirectJ.FP64_FIT`).
- PTCDA step, old and new alternating in one process: 1221 -> 1119 ms, forces 490 -> 419 ms.
- The fit needs the lower threshold: the inverse metric (eigenvalues 4e-11..1e3 for H2S def2-TZVP + f) amplifies rounding errors; with 1e-2 errors of J up to 9e-6, with 3e-4 1e-7. The J step itself is not sensitive.
- Next: XC (~0.22 s GPU per step), then the pair maps and grids on the host (~40 ms each).

## Steps, by priority

Gains are estimates from the table. With one cycle per geometry the gains of 1, 3 and 4 shrink to a fraction, so the order is checked with the profiler after every step.

1. **Orbital update instead of diagonalization: done 2026-12-25**, on the CPU in FP64 (`pyscf/scf/orbital_update.py`, `mf.orbital_update`, on in the box profiles for scanners; tests `tests/test_orbital_update.py`). The occupied-empty block of the Fock matrix is removed by iteration, to 1e-9, so the density is that of a diagonalization (1e-11), not an approximation. No GPU: only products with the occupied orbitals are needed, 0.4 ms each for PTCDA. The overlap matrix is also diagonalized once per geometry instead of twice, and the products of the density extrapolation are threaded.
   PTCDA PBE, alternating runs in one process, busy machine: orbitals + overlap 239 -> 126 ms per step (117 with `orbital_update = 2`), step 1426 -> 1337 ms, same cycles, max |dF| 1e-6. Benzene: 7.3 -> 6.3 ms.
   `orbital_update = 1` (default of the profiles) makes the empty orbitals canonical at the end of every geometry; 2 leaves them approximate, enough for MD and relaxation, not for a Hessian or response. Not for ROHF.
2. **One SCF cycle per geometry: relaxation done 2026-12-25**, `pyscf/scf/shadow.py`, results above; the library version repeated the PTCDA relaxation with the same path (58.9 s on a busier machine). MD done as well: `ShadowMD`, see `Shadow_dynamics.md`.
3. **wB97X functional on the GPU: done 2026-12-25**, whole wB97 family, closed and open shells, FP64, derivatives by dual numbers (`pyscf/OpenCL/wb97.cl`); agrees with libxc to 1e-9 for densities 1e-9..1e3. Used by default, `xc_eval='cpu'` gives libxc.
   Alternating runs, fastest step: benzene 183 -> 163 ms, open shell 254 -> 214 ms, PTCDA converged 2289 -> 2245 ms, PTCDA one-cycle 1463 -> 1438 ms (within the noise). Less than the 0.25 s expected: probably because the GPU does the Coulomb part while the CPU evaluates the functional, so most of that time was hidden.
4. **Coulomb preparation.** Density to primitives and back on the GPU (0.18 s in 7 cycles); pair densities of the forces in C (0.07 s). Check: existing J tests.
5. **K force and first K of a geometry: done 2026-12-25 as an option**, `mf.with_df.cosx_carry = 0.1` (Bohr, set before `apply_gpu_profile`; off by default). K and its force are computed on the medium grid (level 1, 52k points for PTCDA instead of 115k), and the difference to the final grid is taken from an earlier geometry while no atom has moved more than `cosx_carry` since. After that both grids are computed once. Tests `tests/test_cosx_gpu.py:test_carried_correction`.
   Measured for PTCDA wB97X/def2-SVP, reference: final grid of the same geometry.

   | grid | force, ms | max / rms error of the force, Ha/Bohr | K, ms | max error of K |
   |---|---|---|---|---|
   | final (2) | 575 | - | 481-534 | - |
   | medium (1) | 310 | 2.1e-4 / 6e-5 | 263 | 5.8e-5 |
   | medium + correction, atoms moved 0.026 Bohr | 310 | 3e-5 / 6e-6 | 263 | 3.0e-5 |
   | medium + correction, 0.10 Bohr | 310 | 9e-5 / 1.8e-5 | 263 | 3.2e-5 |
   | coarse (0) + correction, 0.10 Bohr | 240 | 2.1e-4 / 5e-5 | 164 | 1.3e-4 |

   (Medium-grid force at the 1e-7 threshold interpolated from 342 ms at 1e-8 and 284 ms at 1e-6.)
   One-cycle step: 2.6-2.8 s -> **1.86 s**, 3.3 s in a step that renews the correction; energy within 2e-5 Ha, forces within 6e-5 (rms 8e-6). Good for relaxation, where the atoms soon move little. For MD the energy may jump by up to ~2e-5 Ha when the correction is renewed: NVE of benzene over 100 fs with `ShadowMD`: same drift with and without the option (-1.7 and -1.8 meV/atom/ps).
   Without the option: K of later cycles is K_final(D0) + K_coarse(D - D0), which saves the coarse K of the first density and lowers the FP32 noise (benzene, median |g| of a stalled SCF 3e-6 -> 7e-7). Computing only the change is hardly cheaper (PTCDA 150 -> 120 ms, with the threshold needed for convergence ~140): few integrals can be skipped in a molecule of this size.
   Force threshold 1e-8 -> 1e-7: 630 -> 575 ms, same error.
6. **Setup and small host work: partly done 2026-12-25.** Forces: if the GPU gives the nuclear attraction force, only the kinetic and overlap terms are left; they are contracted once for all atoms instead of a full matrix per atom (`df/grad/rks.py:grad_elec_nuc_in_veff`). PTCDA one-cycle step, old and new alternating in one process at 78 C: forces 846 -> 784 ms, same to 4e-15 Ha/Bohr. `ShadowScanner` no longer diagonalizes the density it carries over (twice purified before).
   Tried, no gain, removed: J setup (metric, pair maps) in the background while XC and K of the first cycle run: rest of the step 1051 -> 1063 ms. Not found out why; probably J and K then wait for the same GPU and CPU threads.
   Measured alone, 4 threads, ms: 2-center integrals of the metric 68-79, its Cholesky factor 42-60 (blocked or threaded versions slower: 84-196), DirectJ 56, pair distances for J 68, XC grid 32, one-electron integrals 33, COSX pairs 25.
   Pair densities of the Coulomb force in C (`lib/smalldft/j_pairs.c`, `tests/test_j_pairs.py`): 68 -> 37 ms. The pair maps (38 ms) are left: mostly assembly of sparse matrices.
   The laptop GPU stays at 77-78 C and lowers its clock (1710 -> 1590 MHz): the same step takes 1.65 to 2.2 s. Compare only alternating runs.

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
