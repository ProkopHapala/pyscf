'''Named GPU/CPU execution profiles for OpenCL DFT (RKS + DF).

Cookbook: doc/opencl_gpu_paths_cookbook.md
DF storage / benchmark hygiene: doc/df_storage_and_benchmark_hygiene.md
DF setup how-to / roadmap: doc/reports/DF_cderi_setup_and_hygiene.md
DF setup threads task: doc/tasks/Accelerate_DF_cderi_setup.md

Usage:
    mf = dft.RKS(mol, xc='PBE').density_fit()
    from pyscf.OpenCL.gpu_profiles import apply_gpu_profile, prepare_df_for_scf
    apply_gpu_profile(mf, 'production_otf')
    # or CPU-only explicit DF prep with forced RAM tensor:
    # prepare_df_for_scf(mf, storage='incore', require_incore=True)
    mf.kernel()

Open issues / caveats:
- DF.storage='auto' can silently spill to HDF5 when AO/GPU buffers eat max_memory;
  benchmarks should use storage='incore' + require_incore=True.
- prepare_df_for_scf default ``build_mode='full'`` is the reference host `_cderi` path.
  ``build_mode='compact_gpu'`` (env ``PYSCF_DF_BUILD_MODE``) skips host tensor and builds
  screened B on GPU; requires ``with_df.backend & 2`` (J-only). See
  ``doc/reports/2026-07-SCF_setup_breakdown.md``.
- During DF.build, temporarily raise OMP+BLAS threads (PYSCF_DF_BUILD_THREADS);
  restore BLAS=1 afterward so SCF XC OpenMP does not nest with threaded BLAS.
'''
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

# Profile record keys:
#   label, description, mf_backend, df_backend, xc_path, setup_kw, scf_kw, accuracy

# |g| is what limits forces (max|dF| ~ 1e-5 at 5e-5); E has ~2e-6 Ha FP32 noise, so a tighter conv_tol only adds cycles.
# conv_check is an extra undamped diagonalization: costs a cycle and makes the forces of small-gap molecules worse.
J_MODES = ('j_only', 'j_direct', 'j_auto')  # DF build modes without a whitened `_cderi`
BOX_SCF_KW = {'conv_tol': 1e-5, 'conv_tol_grad': 5e-5, 'conv_check': False, 'dm_extrapolation': 6, 'orbital_update': 1, 'overlap_j_xc': True}

GPU_PROFILES = {
    'cpu_reference': {
        'label': 'cpu_reference',
        'description': 'PySCF CPU libxc + CPU DF J; parity reference.',
        'mf_backend': 1,
        'df_backend': 1,
        'xc_path': None,
        'setup_kw': {},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': 0.0,
            'energy_note': 'Reference.',
            'converges_default_scf': True,
        },
    },
    'debug_compare': {
        'label': 'debug_compare',
        'description': 'Run CPU and GPU XC each cycle; log nelec/exc/vxc errors (slow).',
        'mf_backend': 3,
        'df_backend': 3,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5, 'max_cycle': 5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6 typical',
            'energy_note': 'Not for production; max_cycle kept low.',
            'converges_default_scf': False,
        },
    },
    'debug_xc_libxc': {
        'label': 'debug_xc_libxc',
        'description': 'GPU rho/vmat + CPU libxc (rho D2H each cycle). XC parity debug.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'precomputed',
        'setup_kw': {'fused': 'coalesced', 'ao_proj': 'auto', 'xc_eval': 'cpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6 (f32 rho)',
            'energy_note': 'Matches cpu_reference when converged.',
            'converges_default_scf': True,
        },
    },
    'production_otf': {
        'label': 'production_otf',
        'description': 'Hermite OTF rho/vmat + GPU PBE; CPU DF J (f64), overlapped with GPU XC via mf.overlap_j_xc. Default for medium/large molecules. For faster veff XC use production_otf_radial_vmat.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5, 'overlap_j_xc': True},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6',
            'energy_note': 'Converges; final E within ~1e-6 Ha of CPU.',
            'converges_default_scf': True,
        },
    },
    'production_otf_quintic': {
        'label': 'production_otf_quintic',
        'description': 'Hermite OTF quintic spline (2× coarser du, analytic GTO d²R); GPU PBE; CPU DF J.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'spline_order': 'quintic'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6 (compare vs cubic OTF)',
            'energy_note': 'Half radial table size vs cubic; parity test expamples_prokop/test_quintic_rho_otf.py',
            'converges_default_scf': True,
        },
    },
    'production_otf_radial_vmat': {
        'label': 'production_otf_radial_vmat',
        'description': 'OTF Hermite rho + radial-precomp vmat (R,dR gather); GPU PBE; CPU DF J.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'vmat_mode': 'radial_precomp'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6',
            'energy_note': 'Hybrid: OTF rho_gga_tiled + vmat_gga_radial_precomp_pair',
            'converges_default_scf': True,
        },
    },
    'production_otf_radial_vmat_splitk': {
        'label': 'production_otf_radial_vmat_splitk',
        'description': 'OTF Hermite rho + split-K radial-precomp vmat; GPU PBE; CPU DF J. WGS_VMAT=128 + splits=64 from benzene 1-neighborhood sweep.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'vmat_mode': 'radial_precomp', 'vmat_grid_splits': 64},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-5',
            'energy_note': 'Split grid dimension in vmat_gga_radial_precomp_pair_splitk; reduce partial vmat on GPU.',
            'converges_default_scf': True,
        },
    },
    'production_radial_screened': {
        'label': 'production_radial_screened',
        'description': 'NEW: radial-precomp R,dR + grid_screen active atoms/pairs for rho+vmat; GPU PBE; CPU DF J. Targets PTCDA-scale sparsity.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'rho_mode': 'radial_screened', 'vmat_mode': 'radial_screened'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5, 'overlap_j_xc': True},
        'accuracy': {
            'vxc_max_vs_cpu': 'verify vs OTF (~1e-5 expected; screen_eps dependent)',
            'energy_note': 'Kernels: rho_gga_radial_screened + vmat_gga_radial_screened_pair',
            'converges_default_scf': True,
        },
    },
    'production_radial_screened_splitk': {
        'label': 'production_radial_screened_splitk',
        'description': 'NEW: screened radial rho + split-K screened vmat (gTile list sharded across WGs); GPU PBE; CPU DF J. Better occupancy on large-CU GPUs (3090: 82 CUs).',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'rho_mode': 'radial_screened', 'vmat_mode': 'radial_screened', 'vmat_grid_splits': 16, 'splitk_wgs': 64},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5, 'overlap_j_xc': True},
        'accuracy': {
            'vxc_max_vs_cpu': 'verify vs OTF (~1e-5 expected; screen_eps dependent)',
            'energy_note': 'Kernels: rho_gga_radial_screened + vmat_gga_radial_screened_pair_splitk + reduce_split_vmat',
            'converges_default_scf': True,
        },
    },
    'production_box_gemm': {
        'label': 'production_box_gemm',
        'description': 'Spatial-box compact-AO 64x64x16 GEMM + species-deduplicated L1 Hermite OTF + per-shell screening + micro-tile skip + sparse c2s; GPU PBE; CPU DF J.',
        'mf_backend': 2,
        'df_backend': 1,
        'df_build_mode': 'j_auto',
        'k_backend': 2,
        'gpu_grids': True,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'rho_mode': 'box_gemm', 'vmat_mode': 'box_gemm', 'vmat_grid_splits': 256},
        'scf_kw': BOX_SCF_KW,
        'accuracy': {
            'vxc_max_vs_cpu': '~1e-6 (physical DM), ~3e-5 (random DM)',
            'energy_note': 'Kernels: box_gemm.cl (rho_gga_box_gemm + vmat_gga_box_gemm) + reduce_split_vmat',
            'converges_default_scf': True,
        },
    },
    'production_box_gemm_gto': {
        'label': 'production_box_gemm_gto',
        'description': 'Spatial-box compact-AO 64x64x16 GEMM + direct contracted GTO (native_exp2, zero Hermite tables, zero sqrt/log1p/1/r) + micro-tile skip + sparse c2s.',
        'mf_backend': 2,
        'df_backend': 1,
        'df_build_mode': 'j_auto',
        'k_backend': 2,
        'gpu_grids': True,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'rho_mode': 'box_gemm_gto', 'vmat_mode': 'box_gemm_gto', 'vmat_grid_splits': 256},
        'scf_kw': BOX_SCF_KW,
        'accuracy': {
            'vxc_max_vs_cpu': 'expected ~1e-6 (f32 machine precision; verify native_exp2 parity)',
            'energy_note': 'Kernels: box_gemm.cl (-DGTO_FAST_EXP=1) + reduce_split_vmat; skips Hermite setup.',
            'converges_default_scf': True,
        },
    },
    'production_box_gemm_gto_exact': {
        'label': 'production_box_gemm_gto_exact',
        'description': 'Same as production_box_gemm_gto but with IEEE exp2() instead of native_exp2() for accuracy A/B.',
        'mf_backend': 2,
        'df_backend': 1,
        'df_build_mode': 'j_auto',
        'k_backend': 2,
        'gpu_grids': True,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto', 'rho_mode': 'box_gemm_gto_exact', 'vmat_mode': 'box_gemm_gto_exact', 'vmat_grid_splits': 256},
        'scf_kw': BOX_SCF_KW,
        'accuracy': {
            'vxc_max_vs_cpu': '~1e-6 (exact f32 exp2)',
            'energy_note': 'Kernels: box_gemm.cl (exp2) + reduce_split_vmat.',
            'converges_default_scf': True,
        },
    },
    'production_coalesced': {
        'label': 'production_coalesced',
        'description': 'Precomp chi[iAO,iG] + coalesced rho/vmat + GPU PBE; CPU DF J. Best for small/fixed geometry.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'precomputed',
        'setup_kw': {'fused': 'coalesced', 'ao_proj': 'auto', 'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6 (Hermite chi) or ~2.6e-6 (GTO chi)',
            'energy_note': 'Hermite AO: same as OTF. Requires chi ~4*ncomp*nao*ngrids f32 bytes.',
            'converges_default_scf': True,
        },
    },
    'production_radial': {
        'label': 'production_radial',
        'description': 'Precomp R,dR only + radial rho; coalesced/Hermite chi for vmat; GPU PBE; CPU DF J.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'precomputed',
        'setup_kw': {'fused': 'radial_precomp', 'ao_proj': 'hermite_gpu', 'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6',
            'energy_note': 'Low chi memory; fast rho. vmat still uses Hermite chi.',
            'converges_default_scf': True,
        },
    },
    'production_gto_exact': {
        'label': 'production_gto_exact',
        'description': 'Exact PySCF GTO chi on grid (slow setup); coalesced + GPU PBE. Small molecules only.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'precomputed',
        'setup_kw': {'fused': 'coalesced', 'ao_proj': 'cpu', 'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~2.6e-6',
            'energy_note': 'Best rho/chi vs CPU GTO; setup ~CPU eval_ao.',
            'converges_default_scf': True,
        },
    },
    'fast_full_gpu': {
        'label': 'fast_full_gpu',
        'description': 'OTF + GPU PBE + GPU DF J (f32). Relaxed SCF tol (conv_tol=1e-3) matches ~mHa DF offset; not for tight-energy AFM.',
        'mf_backend': 2,
        'df_backend': 2,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-3, 'conv_tol_grad': 1e-3},
        'df_build_mode': 'full',
        'accuracy': {
            'vxc_max_vs_cpu': '~8e-6 per veff',
            'energy_note': '|ΔE| vs CPU DF ~8 mHa; conv_tol>=1e-3 required for GPU DF-J',
            'converges_default_scf': False,  # oscillates; ‖g‖~1e-3 plateau (pentacene 2026-07)
            'gpu_df_j_rel_vs_cpu': '~5e-6',
            'gpu_df_energy_offset_ha': '~8e-3',
        },
    },
    'fast_full_gpu_compact': {
        'label': 'fast_full_gpu_compact',
        'description': 'OTF + GPU PBE + compact GPU DF (screened int3c + FP32 whitening). Same f32 DF accuracy envelope as fast_full_gpu; conv_tol>=1e-3.',
        'mf_backend': 2,
        'df_backend': 2,
        'xc_path': 'onthefly',
        'setup_kw': {'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-3, 'conv_tol_grad': 1e-3},
        'df_build_mode': 'compact_gpu',
        'accuracy': {
            'vxc_max_vs_cpu': 'same class as fast_full_gpu',
            'energy_note': '|ΔE| vs CPU DF ~6–8 mHa; see doc/reports/2026-07-SCF_setup_breakdown.md',
            'converges_default_scf': False,  # oscillates; ‖g‖~1e-3 plateau (pentacene 2026-07)
            'gpu_df_j_rel_vs_cpu': '~5e-6',
            'gpu_df_energy_offset_ha': '~6e-3',
        },
    },
    'legacy_tiled_rowmajor': {
        'label': 'legacy_tiled_rowmajor',
        'description': 'Row-major chi[iG,iAO] + tiled precomp kernels. Prefer production_coalesced.',
        'mf_backend': 2,
        'df_backend': 1,
        'xc_path': 'precomputed',
        'setup_kw': {'fused': 'tiled', 'ao_proj': 'auto', 'xc_eval': 'gpu', 'gpu_xc': 'auto'},
        'scf_kw': {'conv_tol': 1e-8, 'conv_tol_grad': 1e-5},
        'accuracy': {
            'vxc_max_vs_cpu': '~3e-6',
            'energy_note': 'Correct but slow rho on GPU; use coalesced instead.',
            'converges_default_scf': True,
        },
    },
}

DEFAULT_PROFILE = 'production_otf'

# Synergy groups: subsets that should be chosen together
PATH_SYNERGY = {
    'full_gpu_xc_chain': {
        'rho': ('gpu',),
        'xc_eval': ('gpu',),
        'vmat': ('gpu',),
        'note': 'If rho on GPU with precomp path, keep wv on GPU (xc_eval=gpu).',
    },
    'hermite_otf': {
        'xc_path': ('onthefly',),
        'ao_setup': ('none',),
        'fused': (None,),
        'note': 'OTF evaluates AOs in rho/vmat kernels; no chi upload.',
    },
    'precomp_coalesced': {
        'xc_path': ('precomputed',),
        'fused': ('coalesced',),
        'ao_proj': ('auto', 'hermite_gpu', 'cpu'),
        'note': 'Needs chi on GPU at setup; coalesced layout matches vmat gather.',
    },
    'precomp_radial': {
        'xc_path': ('precomputed',),
        'fused': ('radial_precomp',),
        'ao_proj': ('hermite_gpu',),
        'note': 'R,dR on GPU for rho; Hermite chi still built for vmat.',
    },
}


def list_profiles():
    return {k: v['description'] for k, v in GPU_PROFILES.items()}


def get_profile(name):
    if name not in GPU_PROFILES:
        raise KeyError(f'Unknown GPU profile {name!r}; choose from {sorted(GPU_PROFILES)}')
    return GPU_PROFILES[name]


def apply_scf_kw(mf, scf_kw):
    for k, v in scf_kw.items():
        setattr(mf, k, v)


def _df_build_nthreads(nthreads=None):
    '''Resolve thread count for DF `_cderi` build (int3c OpenMP + BLAS TRSM).'''
    if nthreads is not None:
        return max(1, int(nthreads))
    env = os.environ.get('PYSCF_DF_BUILD_THREADS', '').strip()
    if env:
        return max(1, int(env))
    # Cap: oversubscription past ~physical cores rarely helps TRSM and can
    # destabilize some BLAS/OpenMP mixes. Override with PYSCF_DF_BUILD_THREADS.
    ncpu = os.cpu_count() or 4
    return max(1, min(int(ncpu), 8))


def _set_blas_threads(n):
    '''Best-effort runtime BLAS thread set.

    Prefer env-free ``lib.num_threads`` (OpenMP) for DF build — on this host
    scipy TRSM tracks OMP, and ctypes ``mkl_set_num_threads`` on a second
    ``CDLL('libmkl_rt.so')`` handle has SIGSEGV'd. Only poke OpenBLAS if MKL
    is not the active libblas (optional, best-effort).
    '''
    import ctypes
    n = int(n)
    # Detect MKL as active BLAS without calling into a fresh mkl_rt handle.
    try:
        blas = ctypes.CDLL('libblas.so.3')
        # If libblas is MKL, leave thread control to OpenMP (lib.num_threads).
        # Identifying MKL: mkl_rt defines mkl_set_num_threads on the same link.
        if hasattr(blas, 'mkl_set_num_threads'):
            return 'mkl-via-omp'
    except OSError:
        pass
    try:
        ob = ctypes.CDLL('libopenblas.so.0')
        if hasattr(ob, 'openblas_set_num_threads'):
            ob.openblas_set_num_threads.argtypes = [ctypes.c_int]
            ob.openblas_set_num_threads(n)
            return 'openblas'
    except OSError:
        pass
    return None


@contextmanager
def with_df_build_threads(nthreads=None, blas_after=1):
    '''Raise OMP + BLAS threads for DF.build; restore OMP and pin BLAS after.

    Why: SCF wants BLAS=1 (avoid nested OMP XC + threaded BLAS), but DF setup
    is dominated by libcint int3c (OpenMP) + TRSM on `_cderi` (MKL/OpenBLAS).
    See ``doc/tasks/Accelerate_DF_cderi_setup.md``.

    ``nthreads``: int or None → ``PYSCF_DF_BUILD_THREADS`` or ``os.cpu_count()``.
    ``blas_after``: BLAS threads to leave after the context (default 1).
    '''
    from pyscf import lib
    n = _df_build_nthreads(nthreads)
    omp_prev = lib.num_threads()
    try:
        lib.num_threads(n)
        _set_blas_threads(n)
        yield n
    finally:
        lib.num_threads(omp_prev)
        _set_blas_threads(blas_after)


def prepare_df_for_scf(mf, storage=None, require_incore=False, build_threads=None,
                       build_mode=None, compact_cutoff=None, panel_pairs=None):
    '''Prepare invariant DF data and GPU buffers before ``mf.kernel()``.

    Lifetime / storage hygiene plus optional DF **build algorithm** switch:

    - ``build_mode='full'`` (default, also ``PYSCF_DF_BUILD_MODE``): reference
      host ``df.build()`` → `_cderi` → GPU upload when ``backend & 2``.
    - ``build_mode='j_only'``: raw int3c2e + metric factor, no TRSM (``DF.build_j_only``);
      same J as ``full`` to FP64 rounding, CPU DF-J only. Uses ``full`` instead for hybrids (K needs `_cderi`),
      ``storage='outcore'``, ``_cderi_to_save`` or an existing `_cderi`.
    - ``build_mode='j_direct'``: J on the GPU without storing int3c2e (``DF.build_j_direct``), same exceptions as ``j_only``;
      ``'j_auto'``: ``j_direct`` for large, ``j_only`` for small molecules.
    - ``build_mode='compact_gpu'``: screened compact FP64 int3c + GPU FP32
      whitening; no host `_cderi`; requires GPU DF-J. J-only.

    Parameters
    ----------
    mf : SCF
        Must already have ``mf.with_df`` (``density_fit()``).
    storage : {None, 'auto', 'incore', 'outcore'}
        If set, assigns ``mf.with_df.storage`` before build. ``None`` leaves
        the current value (default ``'auto'``). Ignored for ``compact_gpu``
        (no host tensor). See ``doc/df_storage_and_benchmark_hygiene.md``.
    require_incore : bool
        After ``full`` build, raise unless ``_cderi`` is an in-RAM ndarray.
        For ``compact_gpu``, requires a live device-resident compact plan.
    build_threads : int or None
        Temporary OMP/BLAS threads for host DF work only.
    build_mode : {None, 'full', 'compact_gpu', 'j_only'}
        ``None`` → env ``PYSCF_DF_BUILD_MODE`` or ``'full'``.
    compact_cutoff, panel_pairs :
        Compact-path Schwarz cutoff and int3c panel width.

    Returns
    -------
    mf
    '''
    from pyscf.OpenCL.df_jk import (
        resolve_df_build_mode, prepare_df_jk_plan, clear_df_jk_plan_cache,
        uses_gpu_df_j, apply_gpu_df_scf_tolerances)
    from pyscf.OpenCL.df_k import uses_gpu_rsh_k, rsh_exchange_df, k_operators

    dfobj = getattr(mf, 'with_df', None)
    if dfobj is None:
        return mf
    mode = resolve_df_build_mode(build_mode)
    if mode in J_MODES:
        if getattr(dfobj, 'backend', 1) & 2:
            raise ValueError(f'build_mode={mode!r} needs with_df.backend=1 (backend 2 is the stored-tensor GPU DF-J)')
        want_file = dfobj._cderi_to_save is not None or 'outcore' in (storage, getattr(dfobj, 'storage', 'auto'))
        if dfobj._cderi is not None or want_file or (mf._numint.libxc.is_hybrid_xc(mf.xc) and not uses_gpu_rsh_k(mf)):
            mode = 'full'  # whitened tensor already there, requested on disk, or needed for exact exchange
    if mode == 'j_auto':
        from pyscf.OpenCL.j_engine import use_direct_j
        from pyscf.df.addons import make_auxmol
        mode = 'j_direct' if use_direct_j(mf.mol, make_auxmol(mf.mol, dfobj.auxbasis)) else 'j_only'
    dfobj._df_build_mode = mode
    clear_df_jk_plan_cache(dfobj)

    if mode == 'j_direct':
        if dfobj._j_direct is None:
            dfobj.build_j_direct()
        kind, detail, nbytes = 'direct', 'three-center integrals not stored', 0
    elif mode == 'j_only':
        if dfobj._j_only is None:
            from pyscf import lib
            omp = lib.num_threads()
            lib.num_threads(_df_build_nthreads(build_threads))
            try:
                dfobj.build_j_only()
            finally:
                lib.num_threads(omp)
        j3c = dfobj._j_only[0]
        kind, detail, nbytes = 'incore', f'raw int3c2e{j3c.shape} {j3c.dtype}', int(j3c.nbytes)
    elif mode == 'compact_gpu':
        if not (getattr(dfobj, 'backend', 1) & 2):
            raise ValueError(
                "prepare_df_for_scf(build_mode='compact_gpu') needs "
                "with_df.backend & 2. Use build_mode='full' for CPU DF / reference.")
        with with_df_build_threads(build_threads):
            plan = prepare_df_jk_plan(
                dfobj, mf.mol.nao_nr(), build_mode='compact_gpu',
                cutoff=compact_cutoff, panel_pairs=panel_pairs)
        mf._gpu_df_jk_plan = plan
        meta = getattr(dfobj, '_cderi_compact_meta', {}) or {}
        kind, detail, nbytes = 'device', (
            f"compact_f32({meta.get('naux')},{meta.get('ncompact')}) "
            f"retain={meta.get('retain_frac', 0):.3f}"), int(meta.get('nbytes', 0))
        if require_incore and plan.bufCderi is None:
            raise RuntimeError('compact_gpu DF plan missing device B buffer')
    else:
        if storage is not None:
            dfobj.storage = storage
        if dfobj._cderi is None:
            with with_df_build_threads(build_threads):
                dfobj.build()
        kind, detail, nbytes = dfobj.describe_cderi()
        if require_incore and kind != 'incore':
            raise RuntimeError(
                f'prepare_df_for_scf(require_incore=True) but _cderi is {kind} '
                f'({detail}). Raise max_memory, set storage="incore", or free '
                f'competing buffers. See doc/df_storage_and_benchmark_hygiene.md')
        if dfobj.backend & 2:
            mf._gpu_df_jk_plan = prepare_df_jk_plan(
                dfobj, mf.mol.nao_nr(), build_mode='full')
    if uses_gpu_rsh_k(mf) and dfobj.k_backend == 2:  # K has its own tensor, J above needs none
        with with_df_build_threads(build_threads):
            rsh_exchange_df(dfobj, k_operators(mf))
    mf._df_prepared = True
    mf._df_storage_kind = kind
    mf._df_cderi_detail = detail
    mf._df_cderi_nbytes = nbytes
    mf._df_build_mode = mode
    if uses_gpu_df_j(dfobj):
        apply_gpu_df_scf_tolerances(mf)
    return mf


def assert_df_incore(mf, where='assert_df_incore'):
    '''Fail loud if DF tensor is missing or on disk (benchmark guard).

    Accepts device-resident compact GPU B when ``_df_build_mode='compact_gpu'``.
    '''
    dfobj = getattr(mf, 'with_df', None)
    if dfobj is None:
        raise RuntimeError(f'{where}: mf has no with_df')
    mode = getattr(mf, '_df_build_mode', getattr(dfobj, '_df_build_mode', 'full'))
    if mode == 'compact_gpu':
        plan = mf.__dict__.get('_gpu_df_jk_plan')
        if plan is None or getattr(plan, 'bufCderi', None) is None:
            raise RuntimeError(f'{where}: compact_gpu mode but no device DF plan')
        return 'device', getattr(dfobj, '_cderi_compact_meta', {})
    if mode == 'j_direct' and dfobj._j_direct is not None:
        return 'direct', mf._df_cderi_detail
    if mode == 'j_only' and dfobj._j_only is not None:
        return 'incore', mf._df_cderi_detail
    kind, detail, _ = dfobj.describe_cderi()
    if kind != 'incore':
        raise RuntimeError(
            f'{where}: expected incore _cderi, got {kind} ({detail}). '
            f'storage={getattr(dfobj, "storage", None)!r} '
            f'max_memory={dfobj.max_memory}. '
            f'See doc/df_storage_and_benchmark_hygiene.md')
    return kind, detail


def _ensure_splitk_tile_config(setup_kw, quiet=True):
    '''Recompile kernels with profile-specified WGS_VMAT for split-K pair vmat.

    Default WGS_VMAT=128 (OTF split-K benzene sweep winner).
    Screened split-K uses WGS_VMAT=64 (screened sweep winner for PTCDA).
    Override via setup_kw['splitk_wgs'].
    '''
    if setup_kw.get('vmat_grid_splits', 1) <= 1 or str(setup_kw.get('vmat_mode', '')).startswith('box_gemm'):
        return
    from pyscf.OpenCL import init_device, reset_opencl
    from pyscf.OpenCL.tile_config import get_active_tile_config, TileConfig
    tc = get_active_tile_config()
    target_wgs = setup_kw.pop('splitk_wgs', 128)
    if tc.WGS_VMAT == target_wgs:
        return
    changes = {'WGS_VMAT': target_wgs}
    if target_wgs < tc.NPTILE * tc.NATILE:
        changes['NATILE'] = 1  # NATILE only affects tiled rho, not screened
    reset_opencl()
    init_device(tile_config=replace(tc, **changes), force_rebuild=True, quiet=quiet)


def _build_nlcgrids(mf):
    '''NLC grid on the GPU; reuses the points of mf.grids if both have the same settings, then VV10 shares its density and Vxc integration.'''
    from pyscf.OpenCL.box_gemm import build_grids_gpu, can_build_grids_gpu
    g, n = mf.grids, mf.nlcgrids
    keys = ('level', 'atom_grid', 'prune', 'radi_method', 'becke_scheme', 'radii_adjust', 'alignment', 'cutoff')
    if type(g) is type(n) and g.coords is not None and all(getattr(g, k) == getattr(n, k) for k in keys) and np.array_equal(g.atomic_radii, n.atomic_radii):
        for k in ('coords', 'weights', 'atm_idx', 'quadrature_weights', 'non0tab', 'screen_index'):
            setattr(n, k, getattr(g, k))
    elif can_build_grids_gpu(n):
        build_grids_gpu(n)


def apply_gpu_profile(mf, name=DEFAULT_PROFILE, setup=True, dm=None,
                      df_storage=None, require_df_incore=False, df_build_mode=None, xc_eval=None, k_backend=None, xc_coarse_level=None, keep_scf_kw=False, **gpw_kw):
    '''Configure mf and prepare invariant XC/DF state before SCF.

    With ``name='gpw'``, attaches the 2-level uniform-grid GPW GPU engine for GTH pseudopotentials
    (``pyscf.OpenCL.gpw.apply_gpw_gpu``); extra kwargs (``h``, ``vacuum``, ``cosx_carry``, ...) are forwarded.

    With ``setup=True``, grids, GPU XC state, DF tensors, and GPU DF-J
    buffers are prepared before ``mf.kernel()``. Density-dependent XC/J/K
    contractions remain inside each SCF cycle.

    ``df_storage`` / ``require_df_incore`` are forwarded to
    :func:`prepare_df_for_scf` (see ``doc/df_storage_and_benchmark_hygiene.md``).
    ``df_build_mode`` overrides profile / env: ``full`` (reference) or
    ``compact_gpu``. Profile key ``df_build_mode`` is used when this arg is None.
    ``xc_eval='cpu'`` overrides the profile: rho/vmat on GPU, functional by CPU
    libxc. Required for anything but PBE and its global hybrids (PBE0).
    ``k_backend``: exact exchange of hybrids on the GPU (2, density fitting, ``OpenCL/df_k.py``; 3, seminumerical, ``OpenCL/cosx.py``, faster for large molecules) or CPU (1); None takes the profile's choice.
    ``xc_coarse_level``: grid level (e.g. 0) for XC and VV10 in the SCF cycles, corrected once or twice to ``mf.grids``, see ``OpenCL/two_grid.py``.
    ``keep_scf_kw``: leave conv_tol etc. of ``mf`` alone (used when rebuilding after ``mf.reset(mol)``).
    '''
    if name == 'gpw':
        from pyscf.OpenCL.gpw import apply_gpw_gpu
        kw = dict(gpw_kw)
        if k_backend is not None:
            kw['k_backend'] = k_backend
        mf._gpu_profile_name = 'gpw'
        return apply_gpw_gpu(mf, keep_scf_kw=keep_scf_kw, **kw)
    from pyscf.OpenCL.box_gemm import build_grids_gpu, can_build_grids_gpu
    prof = get_profile(name)
    mf.backend = prof['mf_backend']
    if not keep_scf_kw:
        apply_scf_kw(mf, prof.get('scf_kw', {}))
    df_backend = prof.get('df_backend')
    mode = df_build_mode if df_build_mode is not None else prof.get('df_build_mode')
    if mode is not None:
        from pyscf.OpenCL.df_jk import resolve_df_build_mode
        mode = resolve_df_build_mode(mode)
    if mode == 'compact_gpu':
        # Compact path has no host `_cderi`; force GPU DF-J.
        df_backend = 2 if df_backend is None else (int(df_backend) | 2)
    if df_backend is not None and 'with_df' in mf.__dict__ and mf.with_df is not None:
        mf.with_df.backend = df_backend
    k = k_backend if k_backend is not None else prof.get('k_backend', 1)
    dfobj = mf.__dict__.get('with_df')
    gpu_k = k in (2, 3) and dfobj is not None and dfobj.backend == 1 and not mf.only_dfj and mf._numint.libxc.is_hybrid_xc(mf.xc)
    if dfobj is not None:
        dfobj.k_backend = k if gpu_k else 1
    xc_path = prof.get('xc_path')
    df_job = None
    if setup and mode in J_MODES:  # CPU integrals (GIL released in libcint) overlap with GPU grid + XC setup below
        pool = ThreadPoolExecutor(max_workers=1)
        df_job = pool.submit(prepare_df_for_scf, mf, storage=df_storage, require_incore=require_df_incore, build_mode=mode)
        pool.shutdown(wait=False)
    if setup and xc_path and (prof['mf_backend'] & 2):
        mol = mf.mol
        if prof.get('gpu_grids') and mf.grids.coords is None and mf.small_rho_cutoff <= 1e-20 and can_build_grids_gpu(mf.grids):
            build_grids_gpu(mf.grids)
        nlc = mf.do_nlc() and xc_path == 'onthefly' and str(prof['setup_kw'].get('rho_mode')).startswith('box_gemm')  # VV10 on the GPU
        if nlc and mf.nlcgrids.coords is None and mf.small_rho_cutoff <= 1e-20:
            _build_nlcgrids(mf)
        mf.initialize_grids(mol, dm)
        setup_kw = dict(prof.get('setup_kw', {}))
        if xc_eval is not None:
            setup_kw['xc_eval'] = xc_eval
        gpu_xc = setup_kw.pop('gpu_xc', 'auto')
        _ensure_splitk_tile_config(setup_kw)
        if xc_path == 'precomputed':
            if xc_coarse_level is not None:
                raise NotImplementedError('xc_coarse_level needs an on-the-fly profile')
            from pyscf.OpenCL.xc_grid import setup_precomputed_gto
            mf._xc_gpu_plan = setup_precomputed_gto(
                mol, mf.grids, mf.xc, gpu_only=True, gpu_xc=gpu_xc, **setup_kw)
            mf._gpu_xc_path = 'precomputed'
        elif xc_path == 'onthefly':
            from pyscf.OpenCL.xc_grid import setup_xc_grid_gpu
            mf._xc_gpu_plan = setup_xc_grid_gpu(
                mol, mf.grids, mf.xc, gpu_xc=gpu_xc, **setup_kw)
            if nlc or mf._xc_gpu_plan.nlc is not None:
                mf._xc_gpu_plan.setup_nlc(mf.nlcgrids, (mf.xc if mf._numint.libxc.is_nlc(mf.xc) else mf.nlc) if nlc else None, **setup_kw)
            if xc_coarse_level is not None:
                from pyscf.OpenCL.two_grid import TwoGridXC, coarse_grids
                g = coarse_grids(mf.grids, xc_coarse_level)
                coarse = setup_xc_grid_gpu(mol, g, mf.xc, gpu_xc=gpu_xc, **setup_kw)
                coarse.setup_nlc(g, (mf.xc if mf._numint.libxc.is_nlc(mf.xc) else mf.nlc) if nlc else None, **setup_kw)
                mf._xc_gpu_plan = TwoGridXC(mf._xc_gpu_plan, coarse, mf.get_ovlp())
            mf._gpu_xc_path = 'onthefly'
        else:
            raise ValueError(f'profile {name!r}: xc_path={xc_path!r}')
    if df_job is not None:
        df_job.result()
    elif setup:
        prepare_df_for_scf(mf, storage=df_storage, require_incore=require_df_incore,
                           build_mode=mode)
    if setup and gpu_k and k == 3:
        from pyscf.OpenCL.cosx import cosx_plan
        cosx_plan(mf)
    elif setup and gpu_k:
        from pyscf.OpenCL.df_k import DFKPlan, uses_gpu_rsh_k
        kdf = dfobj._k_df if uses_gpu_rsh_k(mf) else dfobj
        kdf._k_plan = DFKPlan(kdf)  # uploads B
    mf._gpu_profile_name = name
    if setup:
        mf._gpu_profile_args = dict(name=name, df_storage=df_storage, require_df_incore=require_df_incore, df_build_mode=df_build_mode, xc_eval=xc_eval, k_backend=k_backend, xc_coarse_level=xc_coarse_level)
    return mf


def profile_accuracy_note(name):
  return get_profile(name).get('accuracy', {})
