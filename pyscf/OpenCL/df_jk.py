'''GPU DF-J/K plans — full host `_cderi` upload (reference) or compact GPU whitening.

Switch: ``PYSCF_DF_BUILD_MODE=full|compact_gpu`` or ``prepare_df_for_scf(..., build_mode=...)``.
Default ``full`` preserves the original CPU cholesky_eri + upload path.
Compact path: screened FP64 int3c → GPU FP32 ``df_whiten_f32`` → resident B; J-only.
'''
import os

import numpy as np
import pyopencl as cl
import scipy.linalg

from . import get_ctx, get_queue, get_prg, round_up
from .xc_grid import matmul_gpu_buf, _knl

TILE = 32
DF_GEMM_TM = 64
DF_GEMM_TN = 64
DF_GEMM_WGX = 32
DF_GEMM_WGY = 8
DF_BUILD_MODES = ('full', 'compact_gpu', 'j_only', 'j_direct', 'j_auto')
_DEFAULT_COMPACT_CUTOFF = 1e-14
_DEFAULT_PANEL_PAIRS = 4096

# === GPU f32 DF-J accuracy envelope (pentacene/def2-SVP; see doc/reports/2026-07-SCF_setup_breakdown.md)
# J matrix vs CPU DF is ~1e-6 relative, but Coulomb energy offset is ~mHa because J enters SCF.
GPU_DF_J_REL_VS_CPU = 5e-6          # Frobenius rel; typical 3–5e-6
GPU_DF_J_MAX_ABS_VS_CPU = 3e-4      # Ha·Bohr⁻¹ scale
GPU_DF_DELTA_ECOUL_HA = 9e-3          # upper bound |ΔE_Coul| vs CPU DF at init-guess DM
GPU_DF_ENERGY_OFFSET_HA = 8e-3        # typical converged-path offset vs CPU-XC+CPU-DF
# SCF: do not request energy/gradient precision below the f32 DF noise floor.
GPU_DF_SCF_CONV_TOL = 1e-3            # Ha — minimum sensible conv_tol with GPU DF-J
GPU_DF_SCF_CONV_TOL_GRAD = 1e-3       # Ha·Bohr⁻¹ — ‖g‖ plateaus ~1e-3 (f32 XC+J)
GPU_DF_DOC = 'doc/reports/2026-07-SCF_setup_breakdown.md'


def uses_gpu_df_j(dfobj):
    '''True when OpenCL DF-J contraction runs on device (f32 B).'''
    return bool(getattr(dfobj, 'backend', 1) & 2)


def gpu_df_accuracy_summary():
    '''Human-readable accuracy envelope for docs and warnings.'''
    return dict(
        j_rel_vs_cpu=GPU_DF_J_REL_VS_CPU,
        j_max_abs_vs_cpu=GPU_DF_J_MAX_ABS_VS_CPU,
        dEcoul_ha=GPU_DF_DELTA_ECOUL_HA,
        energy_offset_ha=GPU_DF_ENERGY_OFFSET_HA,
        scf_conv_tol=GPU_DF_SCF_CONV_TOL,
        scf_conv_tol_grad=GPU_DF_SCF_CONV_TOL_GRAD,
    )


def apply_gpu_df_scf_tolerances(mf, strict=False):
    '''Raise SCF tolerances to the GPU f32 DF-J achievable floor unless ``strict``.

    With ``strict=True``, only warn — for parity tests that intentionally use
  tight CPU tolerances with GPU DF (expected non-convergence).
    '''
    dfobj = getattr(mf, 'with_df', None)
    if dfobj is None or not uses_gpu_df_j(dfobj):
        return mf
    from pyscf import lib
    log = lib.logger.new_logger(mf)
    old_tol, old_grad = float(mf.conv_tol), float(mf.conv_tol_grad)
    need_tol = old_tol < GPU_DF_SCF_CONV_TOL
    need_grad = old_grad < GPU_DF_SCF_CONV_TOL_GRAD
    if not (need_tol or need_grad):
        return mf
    msg = (
        f'GPU f32 DF-J: Coulomb offset ~{GPU_DF_ENERGY_OFFSET_HA*1e3:.0f} mHa vs CPU DF '
        f'(J rel ~{GPU_DF_J_REL_VS_CPU:.0e}). '
    )
    if strict:
        log.warn(msg + 'conv_tol/conv_tol_grad tighter than GPU DF floor — SCF may not converge. '
                 f'Recommended conv_tol>={GPU_DF_SCF_CONV_TOL:.0e}, '
                 f'conv_tol_grad>={GPU_DF_SCF_CONV_TOL_GRAD:.0e}. See {GPU_DF_DOC}')
        return mf
    new_tol = max(old_tol, GPU_DF_SCF_CONV_TOL)
    new_grad = max(old_grad, GPU_DF_SCF_CONV_TOL_GRAD)
    log.warn(msg + f'Raising conv_tol {old_tol:.1e}→{new_tol:.1e}, '
             f'conv_tol_grad {old_grad:.1e}→{new_grad:.1e}. '
             f'For reference energy use with_df.backend=1 (CPU DF). See {GPU_DF_DOC}')
    mf.conv_tol = new_tol
    mf.conv_tol_grad = new_grad
    mf._gpu_df_scf_tol_adjusted = dict(old_tol=old_tol, old_grad=old_grad,
                                       new_tol=new_tol, new_grad=new_grad)
    return mf


def resolve_df_build_mode(mode=None):
    '''Return ``full`` (reference) or ``compact_gpu``. Default: env or ``full``.'''
    if mode is None or mode == '':
        mode = os.environ.get('PYSCF_DF_BUILD_MODE', 'full').strip() or 'full'
    mode = str(mode).lower().replace('-', '_')
    if mode in ('ref', 'reference', 'cpu', 'host'):
        mode = 'full'
    if mode in ('compact', 'gpu_compact', 'fast'):
        mode = 'compact_gpu'
    if mode not in DF_BUILD_MODES:
        raise ValueError(f'df build_mode must be one of {DF_BUILD_MODES}, got {mode!r}')
    return mode


def df_whiten_f32_gpu_buf(buf_q, buf_j3c, buf_cderi, nmode, npair, naux,
                          cderi_ld=None, cderi_col0=0):
    '''Apply an FP32 metric transform to compact int3c on device.

    ``Q[nmode,naux] @ j3c[naux,npair] -> cderi[nmode,npair]``.
    Metric decomposition and sensitive low modes remain host responsibilities.
    '''
    if cderi_ld is None:
        cderi_ld = npair
    if cderi_col0 < 0 or cderi_col0 + npair > cderi_ld:
        raise ValueError('cderi panel exceeds output leading dimension')
    if nmode == 0 or npair == 0:
        return buf_cderi
    gx = ((int(npair) + DF_GEMM_TN - 1) // DF_GEMM_TN) * DF_GEMM_WGX
    gy = ((int(nmode) + DF_GEMM_TM - 1) // DF_GEMM_TM) * DF_GEMM_WGY
    _knl(get_prg(), 'df_whiten_f32')(
        get_queue(), (gx, gy), (DF_GEMM_WGX, DF_GEMM_WGY),
        buf_q, buf_j3c, buf_cderi,
        np.int32(nmode), np.int32(npair), np.int32(naux),
        np.int32(cderi_ld), np.int32(cderi_col0))
    return buf_cderi


def build_compact_pair_tables(mol, auxmol, cutoff=_DEFAULT_COMPACT_CUTOFF):
    '''Schwarz-screened unique lower AO shell pairs + packed↔compact maps.'''
    from pyscf.scf import _vhf
    nao = mol.nao_nr()
    nao_pair = nao * (nao + 1) // 2
    ao_loc = mol.ao_loc_nr()
    vopt = _vhf.VHFOpt(mol, 'int2e', 'CVHFnrs8_prescreen',
                       'CVHFsetnr_direct_scf', 'CVHFsetnr_direct_scf_dm')
    q = vopt.get_q_cond()
    j2c = auxmol.intor('int2c2e', hermi=1)
    ad = np.sqrt(np.abs(np.diag(j2c)))
    aloc = auxmol.ao_loc
    aux_q = np.asarray([ad[a:b].max() for a, b in zip(aloc[:-1], aloc[1:])], dtype=np.float64)
    qmax = float(aux_q.max()) if aux_q.size else 0.0
    cut = float(cutoff)
    pairs = np.asarray(
        [(i, j) for i in range(mol.nbas) for j in range(i + 1) if q[i, j] * qmax > cut],
        dtype=np.int32)
    pair_q = np.asarray([q[i, j] for i, j in pairs], dtype=np.float64) if len(pairs) else np.zeros(0)
    pair_map = []
    for i, j in pairs:
        ia0, ia1 = int(ao_loc[i]), int(ao_loc[i + 1])
        ja0, ja1 = int(ao_loc[j]), int(ao_loc[j + 1])
        if i == j:
            for ia in range(ia0, ia1):
                for ja in range(ja0, ia + 1):
                    pair_map.append(ia * (ia + 1) // 2 + ja)
        else:
            for ia in range(ia0, ia1):
                for ja in range(ja0, ja1):
                    pair_map.append(ia * (ia + 1) // 2 + ja)
    pair_map = np.asarray(pair_map, dtype=np.int64)
    pair_lookup = np.full(nao_pair, -1, dtype=np.int32)
    if pair_map.size:
        pair_lookup[pair_map] = np.arange(pair_map.size, dtype=np.int32)
    return dict(shl_pairs=pairs, pair_q=pair_q, aux_q=aux_q, j2c=j2c,
                pair_map=pair_map, pair_lookup=pair_lookup,
                nao=nao, nao_pair=nao_pair, ncompact=int(pair_map.size), cutoff=cut)


def build_compact_cderi_gpu(mol, auxmol, cutoff=_DEFAULT_COMPACT_CUTOFF,
                            panel_pairs=_DEFAULT_PANEL_PAIRS):
    '''CPU FP64 compact int3c + GPU FP32 whitening → resident ``buf_cderi``.'''
    from pyscf import gto
    from pyscf.OpenCL import init_device

    init_device(quiet=True)
    tables = build_compact_pair_tables(mol, auxmol, cutoff=cutoff)
    pairs, pair_q, aux_q, j2c = tables['shl_pairs'], tables['pair_q'], tables['aux_q'], tables['j2c']
    ncompact = tables['ncompact']
    L = scipy.linalg.cholesky(j2c, lower=True, check_finite=False)
    Q = scipy.linalg.solve_triangular(
        L, np.eye(L.shape[0], dtype=np.float64), lower=True, check_finite=False, overwrite_b=True)
    naux = int(Q.shape[0])
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                      auxmol._atm, auxmol._bas, auxmol._env)
    intor = 'int3c2e_sph'
    ao_loc = gto.moleintor.make_loc(bas, intor)
    shls = (0, mol.nbas, 0, mol.nbas, mol.nbas, mol.nbas + auxmol.nbas)
    cintopt = gto.moleintor.make_cintopt(atm, bas[:mol.nbas], env, intor)

    ctx, queue = get_ctx(), get_queue()
    mf = cl.mem_flags
    Q32 = np.ascontiguousarray(Q, dtype=np.float32)
    buf_q = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Q32)
    buf_b = cl.Buffer(ctx, mf.READ_WRITE, max(naux * max(ncompact, 1) * 4, 4))
    panel_pairs = max(1, int(panel_pairs))
    n_panels = max(1, (len(pairs) + panel_pairs - 1) // panel_pairs) if len(pairs) else 0
    col0 = 0
    for ip in range(n_panels):
        p0 = ip * panel_pairs
        p1 = min(len(pairs), p0 + panel_pairs)
        G = gto.moleintor.getints3c_compact(
            intor, atm, bas, env, pairs[p0:p1], shls, ao_loc=ao_loc, cintopt=cintopt,
            pair_q_cond=pair_q[p0:p1], aux_q_cond=aux_q, cutoff=cutoff)
        ncol = int(G.shape[1])
        G32 = np.ascontiguousarray(G, dtype=np.float32)
        buf_g = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=G32)
        df_whiten_f32_gpu_buf(buf_q, buf_g, buf_b, naux, ncol, naux,
                              cderi_ld=ncompact, cderi_col0=col0)
        queue.finish()
        buf_g.release()
        col0 += ncol
    assert col0 == ncompact, f'compact column mismatch {col0} vs {ncompact}'
    buf_q.release()
    tables.update(naux=naux, buf_cderi=buf_b, nbytes=naux * max(ncompact, 1) * 4)
    return tables


class DFJKPlan:
    '''GPU DF J/K plan. ``build_mode='full'`` uploads host `_cderi`; ``compact_gpu`` keeps screened B on device.'''

    def __init__(self, dfobj, nao, build_mode='full', cutoff=None, panel_pairs=None):
        self.dfobj = dfobj
        self.nao = int(nao)
        self.build_mode = resolve_df_build_mode(build_mode)
        self.ctx = get_ctx()
        self.queue = get_queue()
        self.prg = get_prg()
        self.fbytes = np.dtype(np.float32).itemsize
        self.tril_idx = np.tril_indices(self.nao)
        idx = np.arange(self.nao)
        self.diag_pack_idx = idx * (idx + 1) // 2 + idx
        self.nao_pair_full = self.nao * (self.nao + 1) // 2
        self.nset_alloc = 0
        self.bufDmtril = None
        self.bufTmp = None
        self.bufVjPacked = None
        self.bufVjFull = None
        self.vj_full = None
        self.bufCderiFull = None
        self.bufDmAll = None
        self.bufBuf1All = None
        self.bufBuf1RAll = None
        self.bufVkAll = None
        self.vk_all = None
        self.nset_k_alloc = 0
        self.bufPairLookup = None
        self.pair_map = None
        self.pair_lookup = None
        self.cderi = None  # host mirror only for full mode
        if self.build_mode == 'full':
            self._init_full()
        else:
            self._init_compact(cutoff=cutoff, panel_pairs=panel_pairs)

    def _init_full(self):
        if self.dfobj._cderi is None:
            self.dfobj.build()
        from pyscf.df import addons
        with addons.load(self.dfobj._cderi, self.dfobj._dataname) as feri:
            if isinstance(feri, np.ndarray):
                cderi = np.asarray(feri, dtype=np.float32)
            else:
                cderi = np.asarray(feri[:], dtype=np.float32)
        self.cderi = np.ascontiguousarray(cderi, dtype=np.float32)
        self.nao_pair = self.cderi.shape[1]
        self.naux = self.cderi.shape[0]
        self.ncompact = self.nao_pair
        assert self.nao_pair == self.nao_pair_full, (
            f'nao_pair mismatch: {self.nao_pair} vs {self.nao_pair_full}')
        self.bufCderi = cl.Buffer(
            self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
            self.cderi.nbytes, self.cderi)
        self.cutoff = None

    def _init_compact(self, cutoff=None, panel_pairs=None):
        from pyscf.df import addons
        if cutoff is None:
            cutoff = float(os.environ.get('PYSCF_DF_COMPACT_CUTOFF', _DEFAULT_COMPACT_CUTOFF))
        if panel_pairs is None:
            panel_pairs = int(os.environ.get('PYSCF_DF_COMPACT_PANEL_PAIRS', _DEFAULT_PANEL_PAIRS))
        mol = self.dfobj.mol
        auxmol = self.dfobj.auxmol
        if auxmol is None:
            auxmol = self.dfobj.auxmol = addons.make_auxmol(mol, self.dfobj.auxbasis)
        tables = build_compact_cderi_gpu(mol, auxmol, cutoff=cutoff, panel_pairs=panel_pairs)
        self.bufCderi = tables['buf_cderi']
        self.naux = tables['naux']
        self.ncompact = tables['ncompact']
        self.nao_pair = self.ncompact  # contraction width
        self.pair_map = tables['pair_map']
        self.pair_lookup = tables['pair_lookup']
        self.cutoff = tables['cutoff']
        self.nbytes = tables['nbytes']
        self.bufPairLookup = cl.Buffer(
            self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
            hostbuf=np.ascontiguousarray(self.pair_lookup, dtype=np.int32))
        # No host full `_cderi` — mark mode on dfobj for describe / CPU guards.
        self.dfobj._df_build_mode = 'compact_gpu'
        self.dfobj._cderi_compact_meta = {
            'naux': self.naux, 'ncompact': self.ncompact,
            'nao_pair_full': self.nao_pair_full, 'nbytes': self.nbytes,
            'cutoff': self.cutoff, 'retain_frac': self.ncompact / max(self.nao_pair_full, 1),
        }

    def ensure_nset(self, nset):
        if nset <= self.nset_alloc:
            return
        for name in ('bufDmtril', 'bufTmp', 'bufVjPacked', 'bufVjFull'):
            buf = getattr(self, name)
            if buf is not None:
                buf.release()
        self.nset_alloc = int(nset)
        width = self.nao_pair  # full packed or compact columns
        self.bufDmtril = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY, self.nset_alloc * width * self.fbytes)
        self.bufTmp = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, self.nset_alloc * self.naux * self.fbytes)
        self.bufVjPacked = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, self.nset_alloc * width * self.fbytes)
        self.bufVjFull = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, self.nset_alloc * self.nao * self.nao * self.fbytes)
        self.vj_full = np.empty((self.nset_alloc, self.nao, self.nao), dtype=np.float32)

    def ensure_k_buffers(self, nset=1):
        if self.build_mode != 'full':
            raise NotImplementedError(
                'compact_gpu DF plan supports J-only; use build_mode=full for K')
        if self.bufCderiFull is None:
            self.bufCderiFull = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, self.naux * self.nao * self.nao * self.fbytes)
            _unpack_tril_batched_to_buf_gpu(self.prg, self.queue, self.ctx, self.bufCderi, self.bufCderiFull, self.naux, self.nao, self.nao_pair)
        if nset <= self.nset_k_alloc:
            return
        for name in ('bufDmAll', 'bufBuf1All', 'bufBuf1RAll', 'bufVkAll'):
            buf = getattr(self, name)
            if buf is not None:
                buf.release()
        self.nset_k_alloc = int(nset)
        ns = self.nset_k_alloc
        self.bufDmAll = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY, ns * self.nao * self.nao * self.fbytes)
        self.bufBuf1All = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, self.naux * self.nao * ns * self.nao * self.fbytes)
        self.bufBuf1RAll = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, ns * self.nao * self.naux * self.nao * self.fbytes)
        self.bufVkAll = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, ns * self.nao * self.nao * self.fbytes)
        self.vk_all = np.empty((ns, self.nao, self.nao), dtype=np.float32)

    def get_jk(self, dm, hermi=0, with_j=True, with_k=True):
        dms = np.asarray(dm)
        dm_shape = dms.shape
        nao = dm_shape[-1]
        assert nao == self.nao, f'nao mismatch: {nao} vs {self.nao}'
        dms = dms.reshape(-1, nao, nao)
        nset = dms.shape[0]
        self.ensure_nset(nset)
        vj = None
        vk = None

        if with_j:
            dm_sym = dms + dms.conj().transpose(0, 2, 1)
            dmtril = np.ascontiguousarray(dm_sym[:, self.tril_idx[0], self.tril_idx[1]], dtype=np.float32)
            dmtril[:, self.diag_pack_idx] *= 0.5
            if self.build_mode == 'compact_gpu':
                dm_use = np.ascontiguousarray(dmtril[:, self.pair_map], dtype=np.float32)
            else:
                dm_use = dmtril
            cl.enqueue_copy(self.queue, self.bufDmtril, dm_use).wait()
            matmul_gpu_buf(self.bufDmtril, self.bufCderi, self.bufTmp, nset, self.naux, self.nao_pair, transpose_B=True)
            matmul_gpu_buf(self.bufTmp, self.bufCderi, self.bufVjPacked, nset, self.nao_pair, self.naux)
            if self.build_mode == 'compact_gpu':
                _unpack_tril_compact_batched_to_buf_gpu(
                    self.prg, self.queue, self.bufVjPacked, self.bufPairLookup,
                    self.bufVjFull, nset, nao, self.ncompact)
            else:
                _unpack_tril_batched_to_buf_gpu(self.prg, self.queue, self.ctx, self.bufVjPacked, self.bufVjFull, nset, nao, self.nao_pair)
            cl.enqueue_copy(self.queue, self.vj_full[:nset], self.bufVjFull).wait()
            vj = self.vj_full[:nset].astype(np.float64)

        if with_k:
            self.ensure_k_buffers(nset)
            dm_all = np.ascontiguousarray(dms.transpose(1, 0, 2).reshape(nao, nset * nao), dtype=np.float32)
            cl.enqueue_copy(self.queue, self.bufDmAll, dm_all).wait()
            matmul_gpu_buf(self.bufCderiFull, self.bufDmAll, self.bufBuf1All, self.naux * nao, nset * nao, nao)
            _knl(self.prg, 'transpose_k_buf1_batched')(
                self.queue, (round_up(nao, TILE), round_up(self.naux * nao, TILE), nset), (TILE, TILE, 1),
                self.bufBuf1All, self.bufBuf1RAll,
                np.int32(self.naux), np.int32(nao), np.int32(nset)
            )
            matmul_gpu_buf(self.bufBuf1RAll, self.bufCderiFull, self.bufVkAll, nset * nao, nao, self.naux * nao)
            cl.enqueue_copy(self.queue, self.vk_all[:nset], self.bufVkAll).wait()
            vk = self.vk_all[:nset].astype(np.float64)

        if vj is not None:
            vj = vj.reshape(dm_shape)
        if vk is not None:
            vk = vk.reshape(dm_shape)
        return vj, vk

    def release(self):
        for name in ('bufCderi', 'bufDmtril', 'bufTmp', 'bufVjPacked', 'bufVjFull',
                     'bufCderiFull', 'bufDmAll', 'bufBuf1All', 'bufBuf1RAll', 'bufVkAll',
                     'bufPairLookup'):
            buf = getattr(self, name, None)
            if buf is not None:
                buf.release()
                setattr(self, name, None)


_df_plan_cache = {}


def clear_df_jk_plan_cache(dfobj=None):
    '''Drop cached GPU DF plans (all, or for one ``dfobj``).'''
    if dfobj is None:
        for plan in list(_df_plan_cache.values()):
            try:
                plan.release()
            except Exception:
                pass
        _df_plan_cache.clear()
        return
    dead = [k for k in _df_plan_cache if k[0] == id(dfobj)]
    for k in dead:
        try:
            _df_plan_cache.pop(k).release()
        except Exception:
            _df_plan_cache.pop(k, None)


def get_df_jk_plan(dfobj, nao, build_mode=None, cutoff=None, panel_pairs=None):
    mode = resolve_df_build_mode(build_mode if build_mode is not None else getattr(dfobj, '_df_build_mode', 'full'))
    key = (id(dfobj), int(nao), mode)
    plan = _df_plan_cache.get(key)
    if plan is not None and plan.nao == int(nao) and plan.build_mode == mode:
        return plan
    clear_df_jk_plan_cache(dfobj)
    plan = DFJKPlan(dfobj, nao, build_mode=mode, cutoff=cutoff, panel_pairs=panel_pairs)
    _df_plan_cache[key] = plan
    return plan


def prepare_df_jk_plan(dfobj, nao, build_mode=None, cutoff=None, panel_pairs=None):
    '''Build DF data and upload/create the GPU J/K plan before entering SCF.

    ``build_mode='full'`` (default): host ``df.build()`` + f32 upload (reference).
    ``build_mode='compact_gpu'``: screened compact int3c + GPU whitening; no host `_cderi`.
    '''
    mode = resolve_df_build_mode(build_mode if build_mode is not None else getattr(dfobj, '_df_build_mode', None))
    dfobj._df_build_mode = mode
    if mode == 'full':
        if dfobj._cderi is None:
            dfobj.build()
    else:
        if not (getattr(dfobj, 'backend', 1) & 2):
            raise ValueError(
                "build_mode='compact_gpu' requires with_df.backend & 2 (GPU DF-J). "
                "Reference CPU DF path: build_mode='full'.")
        # Do not materialize host `_cderi` for the fast path.
        dfobj._cderi = None
    plan = get_df_jk_plan(dfobj, nao, build_mode=mode, cutoff=cutoff, panel_pairs=panel_pairs)
    plan.ensure_nset(1)
    if uses_gpu_df_j(dfobj):
        from pyscf import lib
        lib.logger.new_logger(dfobj).info(
            'GPU f32 DF-J plan ready (build_mode=%s). Accuracy envelope: J rel~%.0e, '
            '|ΔE_Coul|~%.0f mHa; use conv_tol>=%.0e. %s',
            mode, GPU_DF_J_REL_VS_CPU, GPU_DF_ENERGY_OFFSET_HA * 1e3,
            GPU_DF_SCF_CONV_TOL, GPU_DF_DOC)
    return plan


def df_jk_gpu(dfobj, dm, hermi=0, with_j=True, with_k=True):
    '''DF J/K contraction on GPU using tiled GEMM.

    All computation in float32. Returns vj, vk as float64 arrays.

    J: vj = unpack_tril( dmtril * cderi^T * cderi )
    K: vk = sum_P cderi_P[i,j] * dm[j,k] * cderi_P[k,i]
         = einsum('pij,jk->pki', cderi, dm) then einsum('pki,pkj->ij', ...)
    Compact mode supports J only.
    '''
    dm_arr = np.asarray(dm)
    mode = getattr(dfobj, '_df_build_mode', 'full')
    return get_df_jk_plan(dfobj, dm_arr.shape[-1], build_mode=mode).get_jk(
        dm_arr, hermi=hermi, with_j=with_j, with_k=with_k)

def _pack_tril_cpu(mat):
    '''Pack lower triangular of a symmetric matrix.'''
    nao = mat.shape[0]
    idx = np.tril_indices(nao)
    return mat[idx]

def _unpack_tril_gpu(prg, queue, ctx, tril, nao):
    '''Unpack triangular packed to full symmetric matrix on GPU.'''
    return _unpack_tril_batched_gpu(prg, queue, ctx, tril, nao)[0]

def _unpack_tril_batched_gpu(prg, queue, ctx, tril, nao):
    tril_f32 = np.ascontiguousarray(tril, dtype=np.float32)
    if tril_f32.ndim == 1:
        tril_f32 = tril_f32.reshape(1, -1)
    nbatch, nao_pair = tril_f32.shape
    bufTril = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, tril_f32.nbytes, tril_f32)
    full = _unpack_tril_batched_from_buf_gpu(prg, queue, ctx, bufTril, nbatch, nao, nao_pair)
    bufTril.release()
    return full

def _unpack_tril_batched_from_buf_gpu(prg, queue, ctx, bufTril, nbatch, nao, nao_pair):
    full = np.empty((nbatch, nao, nao), dtype=np.float32)
    bufFull = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, full.nbytes)
    _unpack_tril_batched_to_buf_gpu(prg, queue, ctx, bufTril, bufFull, nbatch, nao, nao_pair)
    cl.enqueue_copy(queue, full, bufFull).wait()
    bufFull.release()
    return full

def _unpack_tril_batched_to_buf_gpu(prg, queue, ctx, bufTril, bufFull, nbatch, nao, nao_pair):
    _knl(prg, 'unpack_tril_batched')(
        queue, (round_up(nao, TILE), round_up(nao, TILE), nbatch), (TILE, TILE, 1),
        bufTril, bufFull,
        np.int32(nbatch), np.int32(nao), np.int32(nao_pair)
    )
    return bufFull

def _unpack_tril_compact_batched_to_buf_gpu(prg, queue, buf_compact, buf_lookup,
                                             buf_full, nbatch, nao, ncompact):
    _knl(prg, 'unpack_tril_compact_batched')(
        queue, (round_up(nao, TILE), round_up(nao, TILE), nbatch), (TILE, TILE, 1),
        buf_compact, buf_lookup, buf_full,
        np.int32(nbatch), np.int32(nao), np.int32(ncompact))
    return buf_full
