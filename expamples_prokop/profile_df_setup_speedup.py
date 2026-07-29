#!/usr/bin/env python3
'''End-to-end DF / pre-SCF setup speedup: baseline vs compact+GPU whitening.

Compares the production `_cderi` build (+ GPU upload) against the new
low-level path assembled for timing. Does not wire a new SCF profile.

Usage:
  PYTHONPATH=/home/prokop/git/pyscf OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \\
    python3 -u expamples_prokop/profile_df_setup_speedup.py
'''
from __future__ import annotations

import argparse
import os
import re
import time

import numpy as np
import scipy.linalg
import pyopencl as cl

from pyscf import dft, df, gto, lib
from pyscf.scf import _vhf


_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_XYZ = os.path.join(_REPO, 'data', 'xyz')


def read_xyz(name):
    lines = open(os.path.join(_XYZ, f'{name}.xyz')).readlines()
    n = int(lines[0])
    return '; '.join(
        ' '.join(x.split()[:4]) for x in lines[2:2 + n]
        if re.match(r'^[A-Z][a-z]?\s', x))


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def make_mol(name, basis):
    return gto.M(atom=read_xyz(name), basis=basis, verbose=0)


def baseline_df_build(mol, auxbasis, max_memory, build_threads):
    from pyscf.OpenCL.gpu_profiles import with_df_build_threads
    from pyscf.OpenCL.df_jk import prepare_df_jk_plan
    from pyscf.OpenCL import init_device

    mf = dft.RKS(mol, xc='PBE').density_fit(auxbasis=auxbasis)
    mf.with_df.storage = 'incore'
    mf.with_df.max_memory = max_memory
    mf.max_memory = max_memory
    stages = {}

    with with_df_build_threads(build_threads):
        t0 = time.perf_counter()
        mf.with_df.build()
        stages['df_build'] = time.perf_counter() - t0

    kind, detail, nbytes = mf.with_df.describe_cderi()
    if kind != 'incore':
        raise RuntimeError(f'baseline _cderi not incore: {kind} {detail}')
    stages['cderi_GB'] = nbytes / 1e9
    stages['naux'], stages['nao_pair'] = mf.with_df._cderi.shape

    init_device(quiet=True)
    t0 = time.perf_counter()
    plan = prepare_df_jk_plan(mf.with_df, mol.nao_nr())
    stages['gpu_upload_plan'] = time.perf_counter() - t0
    stages['total'] = stages['df_build'] + stages['gpu_upload_plan']
    stages['B_f32_GB'] = plan.cderi.nbytes / 1e9
    return mf, plan, stages


def staged_baseline_cholesky(mol, auxmol, max_memory):
    '''Instrument cholesky_eri-like stages without changing production code.'''
    from pyscf.df.outcore import _guess_shell_ranges

    stages = {}
    j2c, stages['j2c'] = timed(lambda: auxmol.intor('int2c2e', hermi=1))
    low, stages['chol'] = timed(lambda: scipy.linalg.cholesky(j2c, lower=True, check_finite=False))
    naux = low.shape[0]
    nao = mol.nao_nr()
    nao_pair = nao * (nao + 1) // 2

    int3c = gto.moleintor.ascint3(mol._add_suffix('int3c2e'))
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                      auxmol._atm, auxmol._bas, auxmol._env)
    ao_loc = gto.moleintor.make_loc(bas, int3c)
    cintopt = gto.moleintor.make_cintopt(atm, bas[:mol.nbas], env, int3c)

    t0 = time.perf_counter()
    cderi = np.empty((naux, nao_pair), order='C')
    stages['alloc_cderi'] = time.perf_counter() - t0

    max_words = max_memory * .98e6 / 8 - low.size - cderi.size
    buflen = min(max(int(max_words / naux / 3), 8), nao_pair)
    shranges = _guess_shell_ranges(mol, buflen, 's2ij')
    bufs1 = np.empty((max(x[2] for x in shranges), naux), order='F')
    bufs2 = np.empty_like(bufs1)

    t_int3c = t_layout = t_trsm = t_assign = 0.0
    p1 = 0
    for bstart, bend, nrow in shranges:
        shls = (bstart, bend, 0, mol.nbas, mol.nbas, mol.nbas + auxmol.nbas)
        t0 = time.perf_counter()
        ints = gto.moleintor.getints3c(
            int3c, atm, bas, env, shls, aosym='s2ij', ao_loc=ao_loc,
            cintopt=cintopt, out=bufs1)
        t_int3c += time.perf_counter() - t0

        t0 = time.perf_counter()
        if ints.ndim == 3 and ints.flags.f_contiguous:
            ints = lib.transpose(ints.T, axes=(0, 2, 1), out=bufs2).reshape(naux, -1)
            bufs1, bufs2 = bufs2, bufs1
        else:
            ints = ints.reshape((-1, naux)).T
        t_layout += time.perf_counter() - t0

        p0, p1 = p1, p1 + nrow
        t0 = time.perf_counter()
        if ints.flags.c_contiguous:
            trsm, = scipy.linalg.get_blas_funcs(('trsm',), (low, ints))
            dat = trsm(1.0, low, ints.T, lower=True, trans_a=1, side=1,
                       overwrite_b=True).T
        else:
            dat = scipy.linalg.solve_triangular(
                low, ints, lower=True, overwrite_b=True, check_finite=False)
        if dat.flags.f_contiguous:
            dat = lib.transpose(dat.T, out=bufs2)
        t_trsm += time.perf_counter() - t0

        t0 = time.perf_counter()
        cderi[:, p0:p1] = dat
        t_assign += time.perf_counter() - t0

    stages.update(dict(
        int3c=t_int3c, layout=t_layout, trsm=t_trsm, assign=t_assign,
        n_strips=len(shranges), buflen=buflen,
        total=stages['j2c'] + stages['chol'] + stages['alloc_cderi']
              + t_int3c + t_layout + t_trsm + t_assign))
    return cderi, low, stages


def new_compact_gpu_build(mol, auxmol, cutoff=1e-14, panel_pairs=4096):
    from pyscf.OpenCL import init_device, get_ctx, get_queue
    from pyscf.OpenCL.df_jk import df_whiten_f32_gpu_buf

    stages = {}
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                      auxmol._atm, auxmol._bas, auxmol._env)
    intor = 'int3c2e_sph'
    ao_loc = gto.moleintor.make_loc(bas, intor)
    shls = (0, mol.nbas, 0, mol.nbas, mol.nbas, mol.nbas + auxmol.nbas)
    cintopt = gto.moleintor.make_cintopt(atm, bas[:mol.nbas], env, intor)

    t0 = time.perf_counter()
    vopt = _vhf.VHFOpt(mol, 'int2e', 'CVHFnrs8_prescreen',
                       'CVHFsetnr_direct_scf', 'CVHFsetnr_direct_scf_dm')
    q = vopt.get_q_cond()
    stages['q_cond'] = time.perf_counter() - t0

    j2c, stages['j2c'] = timed(lambda: auxmol.intor('int2c2e', hermi=1))
    t0 = time.perf_counter()
    L = scipy.linalg.cholesky(j2c, lower=True, check_finite=False)
    Q = scipy.linalg.solve_triangular(
        L, np.eye(L.shape[0]), lower=True, check_finite=False, overwrite_b=True)
    stages['chol_Linv'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ad = np.sqrt(np.abs(np.diag(j2c)))
    aloc = auxmol.ao_loc
    aux_q = np.asarray([ad[a:b].max() for a, b in zip(aloc[:-1], aloc[1:])],
                       dtype=np.float64)
    qmax = float(aux_q.max()) if aux_q.size else 0.0
    pairs = np.asarray(
        [(i, j) for i in range(mol.nbas) for j in range(i + 1)
         if q[i, j] * qmax > cutoff], dtype=np.int32)
    pair_q = np.asarray([q[i, j] for i, j in pairs], dtype=np.float64)
    stages['pair_list'] = time.perf_counter() - t0
    stages['n_shell_pairs'] = len(pairs)

    # Expand AO-pair map for size report
    t0 = time.perf_counter()
    counts = []
    for i, j in pairs:
        di = ao_loc[i + 1] - ao_loc[i]
        dj = ao_loc[j + 1] - ao_loc[j]
        counts.append(di * (di + 1) // 2 if i == j else di * dj)
    ncompact = int(np.sum(counts)) if counts else 0
    stages['pair_map'] = time.perf_counter() - t0
    stages['ncompact'] = ncompact
    stages['nao_pair_full'] = mol.nao_nr() * (mol.nao_nr() + 1) // 2
    stages['retain_frac'] = ncompact / max(stages['nao_pair_full'], 1)

    init_device(quiet=True)
    ctx, queue = get_ctx(), get_queue()
    mf = cl.mem_flags
    naux = Q.shape[0]
    Q32 = np.ascontiguousarray(Q, dtype=np.float32)
    t0 = time.perf_counter()
    buf_q = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Q32)
    buf_b = cl.Buffer(ctx, mf.WRITE_ONLY, naux * ncompact * 4)
    queue.finish()
    stages['upload_Q_alloc_B'] = time.perf_counter() - t0

    t_int3c = t_cast = t_h2d = t_whiten = 0.0
    col0 = 0
    # Single panel if small enough; else stream by shell-pair blocks
    n_panels = max(1, (len(pairs) + panel_pairs - 1) // panel_pairs)
    for ip in range(n_panels):
        p0 = ip * panel_pairs
        p1 = min(len(pairs), p0 + panel_pairs)
        panel = pairs[p0:p1]
        pq = pair_q[p0:p1]
        t0 = time.perf_counter()
        G = gto.moleintor.getints3c_compact(
            intor, atm, bas, env, panel, shls, ao_loc=ao_loc, cintopt=cintopt,
            pair_q_cond=pq, aux_q_cond=aux_q, cutoff=cutoff)
        t_int3c += time.perf_counter() - t0
        ncol = G.shape[1]

        t0 = time.perf_counter()
        G32 = np.ascontiguousarray(G, dtype=np.float32)
        t_cast += time.perf_counter() - t0

        t0 = time.perf_counter()
        buf_g = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=G32)
        queue.finish()
        t_h2d += time.perf_counter() - t0

        t0 = time.perf_counter()
        df_whiten_f32_gpu_buf(buf_q, buf_g, buf_b, naux, ncol, naux,
                              cderi_ld=ncompact, cderi_col0=col0)
        queue.finish()
        t_whiten += time.perf_counter() - t0
        buf_g.release()
        col0 += ncol

    stages.update(dict(
        int3c_compact=t_int3c, cast_f32=t_cast, h2d_G=t_h2d, gpu_whiten=t_whiten,
        n_panels=n_panels, B_f32_GB=naux * ncompact * 4 / 1e9,
        total=(stages['q_cond'] + stages['j2c'] + stages['chol_Linv']
               + stages['pair_list'] + stages['pair_map']
               + stages['upload_Q_alloc_B'] + t_int3c + t_cast + t_h2d + t_whiten)))
    return buf_b, stages


def full_gpu_setup(mol, auxbasis, max_memory, profile='production_otf_radial_vmat_splitk'):
    from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
    from pyscf.OpenCL import init_device

    mf = dft.RKS(mol, xc='PBE').density_fit(auxbasis=auxbasis)
    mf.with_df.storage = 'incore'
    mf.with_df.max_memory = max_memory
    mf.max_memory = max_memory
    mf.grids.level = 3
    init_device(quiet=True)
    t0 = time.perf_counter()
    apply_gpu_profile(mf, profile, setup=True, df_storage='incore',
                      require_df_incore=True)
    wall = time.perf_counter() - t0
    return mf, wall


def fmt(stages, keys=None):
    skip = {'retain_frac'}
    keys = keys or [k for k in stages if k not in skip]
    for k in keys:
        v = stages[k]
        if isinstance(v, float) and (k.endswith('_GB') or k.endswith('_frac')):
            print(f'  {k:22s} {v:8.3f} GB' if k.endswith('_GB') else f'  {k:22s} {v:8.3f}')
        elif isinstance(v, float):
            print(f'  {k:22s} {v:8.3f} s')
        else:
            print(f'  {k:22s} {v}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mol', default='PTCDA')
    ap.add_argument('--basis', default='def2-svp')
    ap.add_argument('--auxbasis', default='def2-universal-jfit')
    ap.add_argument('--max-memory', type=float, default=8000)
    ap.add_argument('--build-threads', type=int, default=8)
    ap.add_argument('--cutoff', type=float, default=1e-14)
    ap.add_argument('--panel-pairs', type=int, default=4096)
    ap.add_argument('--repeat', type=int, default=2)
    ap.add_argument('--full-setup', action='store_true',
                    help='also time apply_gpu_profile(setup=True) production path')
    args = ap.parse_args()

    lib.num_threads(args.build_threads)
    mol = make_mol(args.mol, args.basis)
    auxmol = df.addons.make_auxmol(mol, args.auxbasis)
    print(f'mol={args.mol} basis={args.basis} aux={args.auxbasis}')
    print(f'nao={mol.nao_nr()} nbas={mol.nbas} naux={auxmol.nao_nr()} '
          f'aux_nbas={auxmol.nbas} OMP={lib.num_threads()}')
    print(f'max_memory={args.max_memory} MB  cutoff={args.cutoff:g}  '
          f'repeat={args.repeat}')
    print()

    # ---- Warm libcint / BLAS ----
    _ = auxmol.intor('int2c2e', hermi=1)

    base_best = None
    for r in range(args.repeat):
        print(f'=== Baseline staged cholesky_eri  (rep {r}) ===')
        cderi, low, st = staged_baseline_cholesky(mol, auxmol, args.max_memory)
        fmt(st)
        print(f'  shape                 {cderi.shape}')
        if base_best is None or st['total'] < base_best['total']:
            base_best = dict(st)
            base_cderi = cderi
            base_L = low
        del cderi
        print()

    print('=== Baseline production df.build + GPU upload ===')
    mf, plan, pst = baseline_df_build(
        mol, args.auxbasis, args.max_memory, args.build_threads)
    fmt(pst)
    print()

    new_best = None
    for r in range(args.repeat):
        print(f'=== New compact int3c + GPU whitening  (rep {r}) ===')
        buf_b, st = new_compact_gpu_build(
            mol, auxmol, cutoff=args.cutoff, panel_pairs=args.panel_pairs)
        fmt(st)
        if new_best is None or st['total'] < new_best['total']:
            new_best = dict(st)
        buf_b.release()
        print()

    print('=== Numerical spot-check (top-q shell pairs) ===')
    from pyscf.OpenCL import get_ctx, get_queue, init_device
    from pyscf.OpenCL.df_jk import df_whiten_f32_gpu_buf
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                      auxmol._atm, auxmol._bas, auxmol._env)
    ao_loc = gto.moleintor.make_loc(bas, 'int3c2e_sph')
    vopt = _vhf.VHFOpt(mol, 'int2e', 'CVHFnrs8_prescreen',
                       'CVHFsetnr_direct_scf', 'CVHFsetnr_direct_scf_dm')
    q = vopt.get_q_cond()
    j2c = auxmol.intor('int2c2e', hermi=1)
    ad = np.sqrt(np.abs(np.diag(j2c)))
    aloc = auxmol.ao_loc
    aux_q = np.asarray([ad[a:b].max() for a, b in zip(aloc[:-1], aloc[1:])])
    qmax = float(aux_q.max())
    ranked = sorted(
        ((q[i, j], i, j) for i in range(mol.nbas) for j in range(i + 1)
         if q[i, j] * qmax > args.cutoff), reverse=True)
    sub = np.asarray([(i, j) for _, i, j in ranked[:32]], dtype=np.int32)
    pair_q = np.asarray([q[i, j] for i, j in sub])
    shls = (0, mol.nbas, 0, mol.nbas, mol.nbas, mol.nbas + auxmol.nbas)
    G = gto.moleintor.getints3c_compact(
        'int3c2e_sph', atm, bas, env, sub, shls, ao_loc=ao_loc)
    Bref = scipy.linalg.solve_triangular(
        base_L, G.copy(), lower=True, check_finite=False)
    init_device(quiet=True)
    ctx, queue = get_ctx(), get_queue()
    mf_flags = cl.mem_flags
    Q = scipy.linalg.solve_triangular(
        base_L, np.eye(base_L.shape[0]), lower=True, check_finite=False,
        overwrite_b=True)
    Q32 = np.ascontiguousarray(Q, dtype=np.float32)
    G32 = np.ascontiguousarray(G, dtype=np.float32)
    out = np.empty_like(G32)
    bq = cl.Buffer(ctx, mf_flags.READ_ONLY | mf_flags.COPY_HOST_PTR, hostbuf=Q32)
    bg = cl.Buffer(ctx, mf_flags.READ_ONLY | mf_flags.COPY_HOST_PTR, hostbuf=G32)
    bo = cl.Buffer(ctx, mf_flags.WRITE_ONLY, out.nbytes)
    df_whiten_f32_gpu_buf(bq, bg, bo, out.shape[0], out.shape[1], G.shape[0])
    cl.enqueue_copy(queue, out, bo).wait()
    rel = np.linalg.norm(out - Bref) / np.linalg.norm(Bref)
    print(f'  top shell_pairs={len(sub)} cols={G.shape[1]}  ||G||={np.linalg.norm(G):.3g}')
    print(f'  B_f32 vs Linv@G_f64: rel_frob={rel:.3e}  max_abs={np.max(np.abs(out-Bref)):.3e}')
    Gs = gto.moleintor.getints3c_compact(
        'int3c2e_sph', atm, bas, env, sub, shls, ao_loc=ao_loc,
        pair_q_cond=pair_q, aux_q_cond=aux_q, cutoff=args.cutoff)
    print(f'  screened vs dense G: max_abs={np.max(np.abs(Gs-G)):.3e}')
    print()

    print('=== SPEEDUP SUMMARY (best of repeats) ===')
    btot = base_best['total']
    ntot = new_best['total']
    print(f'  baseline staged DF build:     {btot:8.3f} s')
    print(f'    int3c                       {base_best["int3c"]:8.3f} s')
    print(f'    TRSM                        {base_best["trsm"]:8.3f} s')
    print(f'    layout+assign+alloc         {base_best["layout"]+base_best["assign"]+base_best["alloc_cderi"]:8.3f} s')
    print(f'  production build+GPU upload:  {pst["total"]:8.3f} s  '
          f'(build {pst["df_build"]:.3f} + upload {pst["gpu_upload_plan"]:.3f})')
    print(f'  new compact+GPU whitening:    {ntot:8.3f} s')
    print(f'    int3c_compact               {new_best["int3c_compact"]:8.3f} s')
    print(f'    cast+H2D+whiten             {new_best["cast_f32"]+new_best["h2d_G"]+new_best["gpu_whiten"]:8.3f} s')
    print(f'    retain AO pairs             {new_best["ncompact"]}/{new_best["nao_pair_full"]} '
          f'({100*new_best["retain_frac"]:.1f}%)')
    print(f'  speedup vs staged baseline:   {btot/ntot:6.2f}×')
    print(f'  speedup vs build+upload:      {pst["total"]/ntot:6.2f}×')
    print(f'  B size: baseline f64 {base_cderi.nbytes/1e9:.3f} GB → '
          f'new f32 compact {new_best["B_f32_GB"]:.3f} GB')

    if args.full_setup:
        print()
        print('=== Full GPU SCF setup (production apply_gpu_profile) ===')
        # Fresh mol to avoid leftover plans
        mol2 = make_mol(args.mol, args.basis)
        mf2, wall = full_gpu_setup(mol2, args.auxbasis, args.max_memory)
        print(f'  apply_gpu_profile(setup=True): {wall:8.3f} s')
        print('  (includes grids + XC plan + DF build + GPU DF-J upload)')
        print(f'  new DF core alone would leave ~{wall - pst["df_build"] + ntot:.3f} s '
              f'if DF were replaced (estimate)')


if __name__ == '__main__':
    main()
