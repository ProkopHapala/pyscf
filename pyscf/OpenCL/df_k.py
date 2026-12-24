'''DF exchange matrix on the GPU from occupied orbitals (FP32 GEMM, FP64 accumulation); kernels in df_k.cl.

    X[P,m,i] = sum_n B[P,mn] C[n,i],   K[m,n] = sum_Pi s_i X[P,m,i] X[P,n,i],   D = C diag(s) C^T,  s_i = +-1
B = `_cderi` is kept on the card as FP32 lower triangles, one buffer per auxiliary block; blocks above B_MEM_FRAC of the device
memory are uploaded again in every call. Switched on by ``with_df.k_backend = 2``; J is not computed here (FP32 J has a mHa offset).
'''
import os

import h5py
import numpy as np
import pyopencl as cl
import scipy.linalg

from pyscf import lib
from pyscf.df import addons, incore
from pyscf.df.df import DF, _load_from_h5g
from . import get_ctx, get_queue

_SRC = os.path.join(os.path.dirname(__file__), 'df_k.cl')
TILE_K = (8, 8, 8, 8, 16)  # TX, TY, RTX, RTY, TK; sweep: expamples_prokop/bench_df_k_gemm.py
K_SUM = 512                # terms of K summed in FP32 before the FP64 accumulation; longer sums lose small terms and bias K (73 uHa at 8448, 3 rings)
BLOCK = 128                # auxiliary functions per block
B_MEM_FRAC = 0.6           # of the device memory, for resident B
OCC_CUT = 1e-8             # |eigenvalue| of a density matrix without orbitals below which it is dropped
_prg_cache = {}


def build_df_k_program(tile=TILE_K):
    key = get_ctx(), tile
    if key not in _prg_cache:
        opts = ['-cl-mad-enable'] + [f'-D{k}={v}' for k, v in zip(('TX', 'TY', 'RTX', 'RTY', 'TK'), tile)]
        with open(_SRC) as f:
            _prg_cache[key] = cl.Program(get_ctx(), f.read()).build(options=opts)
    return _prg_cache[key]


def occupied_orbitals(dm):
    '''[(C_k, s_k)] with D_k = C_k diag(s_k) C_k^T for each density matrix (s = +1 first, then -1), and where they came from.'''
    dms = np.asarray(dm)
    if np.iscomplexobj(dms):
        raise NotImplementedError('GPU DF-K: complex density matrices; set with_df.k_backend = 1')
    nao = dms.shape[-1]
    dms = dms.reshape(-1, nao, nao)
    if getattr(dm, 'mo_coeff', None) is not None:  # as in df/df_jk.py
        occ = np.asarray(dm.mo_occ)
        nmo = occ.shape[-1]
        C, occ = np.asarray(dm.mo_coeff).reshape(-1, nao, nmo), occ.reshape(-1, nmo)
        if occ.shape[0] * 2 == len(dms):  # ROHF
            C, occ = np.concatenate((C, C)), np.concatenate((occ > 0, occ == 2)).astype(float)
        assert len(occ) == len(dms)
        return [(c[:, o > 0] * np.sqrt(o[o > 0]), np.ones((o > 0).sum())) for c, o in zip(C, occ)], 'orbitals'
    out = []
    for d in dms:
        if abs(d - d.T).max() > 1e-8 * max(1., abs(d).max()):
            raise NotImplementedError('GPU DF-K: density matrix is not symmetric; set with_df.k_backend = 1')
        e, v = scipy.linalg.eigh(d)
        order = np.argsort(-e)
        order = order[abs(e[order]) > OCC_CUT]
        out.append((v[:, order] * np.sqrt(abs(e[order])), np.sign(e[order])))
    return out, 'factorized density matrix'


class DFKPlan:
    '''B on the device and work buffers. ``get_k(dm)`` takes one or several symmetric density matrices, best with orbital tags.'''

    def __init__(self, dfobj, block=BLOCK, mem_frac=B_MEM_FRAC):
        if dfobj.mol.omega:
            raise NotImplementedError('GPU DF-K of a single range-separated term; use get_k_rsh or set with_df.k_backend = 1')
        if dfobj._cderi is None:
            dfobj.build()
        self.cderi = dfobj._cderi
        self.dfobj, self.nao, self.naux = dfobj, dfobj.mol.nao_nr(), dfobj.get_naoaux()
        self.npair = self.nao * (self.nao + 1) // 2
        self.ctx, self.queue, self.prg = get_ctx(), get_queue(), build_df_k_program()
        dev = self.ctx.devices[0]
        self.block = min(block, self.naux, dev.max_mem_alloc_size // (4 * self.nao**2))
        if self.block < 1:
            raise MemoryError(f'GPU DF-K: nao={self.nao} too large for this device')
        self.kern = {k: cl.Kernel(self.prg, k) for k in ('unpack_tril', 'swap12', 'df_x', 'df_xx', 'df_k_add')}
        self.bufs = {}
        nres = int(mem_frac * dev.global_mem_size / (4 * self.block * self.npair))  # resident blocks
        self.nblk = -(-self.naux // self.block)
        self.resident = [self._upload(b) for b in dfobj.loop(self.block)] if nres >= self.nblk else [self._upload(b) for _, b in zip(range(nres), dfobj.loop(self.block))]
        self.queue.finish()
        lib.logger.info(dfobj, 'GPU DF-K: naux=%d nao=%d, B %.2f GB in %d blocks of %d, %d resident on the device', self.naux, self.nao, 4e-9 * self.naux * self.npair, self.nblk, self.block, len(self.resident))

    def _upload(self, b, buf=None):
        b = np.ascontiguousarray(b, dtype=np.float32)
        assert b.shape[1] == self.npair, b.shape
        if buf is None:
            buf = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY, b.nbytes)
        cl.enqueue_copy(self.queue, buf, b)  # blocking
        return buf

    def _buf(self, name, nbytes):
        '''Work buffer, reallocated only when it has to grow.'''
        if name not in self.bufs or self.bufs[name].size < nbytes:
            self.bufs.pop(name, None)
            self.bufs[name] = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, nbytes)
        return self.bufs[name]

    def _blocks(self):
        '''(P count, buffer with the triangles) of every block.'''
        n = len(self.resident)
        for i, buf in enumerate(self.resident):
            yield min(self.block, self.naux - i * self.block), buf
        if n < self.nblk:
            tmp = self._buf('stream', 4 * self.block * self.npair)
            for p0, b in self._host_blocks(n * self.block):
                yield len(b), self._upload(b, tmp)

    def _host_blocks(self, start):
        with addons.load(self.dfobj._cderi, self.dfobj._dataname) as feri:
            for p0 in range(start, self.naux, self.block):
                p1 = min(self.naux, p0 + self.block)
                yield p0, _load_from_h5g(feri, p0, p1) if isinstance(feri, h5py.Group) else np.asarray(feri[p0:p1])

    def get_k(self, dm):
        log = lib.logger.new_logger(self.dfobj)
        t0 = log.init_timer()
        orb, source = occupied_orbitals(dm)
        nao, nset, q, k = self.nao, len(orb), self.queue, self.kern
        C = np.ascontiguousarray(np.hstack([c for c, s in orb]), dtype=np.float32)
        N = C.shape[1]
        if N == 0:
            return np.zeros(np.shape(dm))
        seg, i0 = [], 0  # (set, sign, first orbital, last)
        for iset, (_, s) in enumerate(orb):
            for sign, n in ((1., int((s > 0).sum())), (-1., int((s < 0).sum()))):
                if n:
                    seg.append((iset, sign, i0, i0 + n))
                i0 += n
        TX, TY, RTX, RTY, TK = TILE_K
        W, L, i32 = TX * RTX, TX * TY, np.int32
        nt = -(-nao // W)
        loc = cl.LocalMemory(4 * W * TK), cl.LocalMemory(4 * W * TK)
        maxX = self.ctx.devices[0].max_mem_alloc_size // (4 * nao * N)  # auxiliary functions per X buffer
        if maxX < self.block:
            raise MemoryError(f'GPU DF-K: X of {N} orbitals does not fit; use a smaller df_k.BLOCK than {self.block}')
        bC, bB, bX = self._buf('C', C.nbytes), self._buf('B', 4 * self.block * nao**2), self._buf('X', 4 * self.block * nao * N)
        nsplit = lambda nP, n: -(-nP * n // K_SUM)  # workgroups sharing the k-sum of one tile
        bKp, bK = self._buf('Kpart', 4 * nsplit(self.block, max(b - a for _, _, a, b in seg)) * nao**2), self._buf('K', 8 * nset * nao**2)
        cl.enqueue_copy(q, bC, C)
        cl.enqueue_fill_buffer(q, bK, np.float64(0), 0, 8 * nset * nao**2)
        for nP, tril in self._blocks():
            M = nP * nao
            k['unpack_tril'](q, (nao, nao, nP), None, tril, bB, i32(nP), i32(nao))
            k['df_x'](q, (-(-M // W) * -(-N // W) * L,), (L,), bB, bC, bX, i32(M), i32(nao), i32(N), *loc)
            for iset, sign, a, b in seg:
                ns = nsplit(nP, b - a)
                k['df_xx'](q, (nt * (nt + 1) // 2 * ns * L,), (L,), bX, bKp, i32(nP), i32(nao), i32(N), i32(a), i32(b), i32(ns), *loc)
                k['df_k_add'](q, (nao, nao), None, bKp, bK, i32(nao), i32(ns), i32(iset), np.float64(sign))
            q.flush()
        K = np.empty((nset, nao, nao))
        cl.enqueue_copy(q, K, bK)
        for m in K:
            lib.hermi_triu(m, inplace=True)
        log.timer(f'GPU DF-K ({source}, {N} orbitals)', *t0)
        return K.reshape(np.shape(dm))


    def occ_pairs(self, C):
        '''C^T B_P C for orbitals C (nao,no): lower triangles (naux, no(no+1)/2), FP32 on the device.'''
        nao, no, q, k, i32 = self.nao, C.shape[1], self.queue, self.kern, np.int32
        C = np.ascontiguousarray(C, dtype=np.float32)
        TX, TY, RTX, RTY, TK = TILE_K
        W, L = TX * RTX, TX * TY
        loc = cl.LocalMemory(4 * W * TK), cl.LocalMemory(4 * W * TK)
        nx = 4 * self.block * nao * no
        if nx > self.ctx.devices[0].max_mem_alloc_size:
            raise MemoryError(f'GPU DF-K: {no} orbitals do not fit; use a smaller df_k.BLOCK than {self.block}')
        bC, bB, bX, bY = self._buf('C', C.nbytes), self._buf('B', 4 * self.block * nao**2), self._buf('X', nx), self._buf('Y', nx)
        cl.enqueue_copy(q, bC, C)
        out, p0 = np.empty((self.naux, no * (no + 1) // 2)), 0
        for nP, tril in self._blocks():
            host = np.empty((nP, no, no), dtype=np.float32)
            k['unpack_tril'](q, (nao, nao, nP), None, tril, bB, i32(nP), i32(nao))
            k['df_x'](q, (-(-nP * nao // W) * -(-no // W) * L,), (L,), bB, bC, bX, i32(nP * nao), i32(nao), i32(no), *loc)
            k['swap12'](q, (no, nao, nP), None, bX, bY, i32(nao), i32(nao), i32(0))  # [P][m][i] -> [P][i][m]
            k['df_x'](q, (-(-nP * no // W) * -(-no // W) * L,), (L,), bY, bC, bX, i32(nP * no), i32(nao), i32(no), *loc)
            cl.enqueue_copy(q, host, bX)
            out[p0:p0+nP] = lib.pack_tril(host.astype(np.float64))
            p0 += nP
        return out


def k_operators(mf):
    '''Exact exchange of the functional of mf as an interaction sum_t f_t erf(w_t r)/r, w = 0 meaning 1/r: ((f, w), ...).'''
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    if omega == 0:
        return ((hyb, 0.),)
    if omega < 0 or alpha < 0 or hyb < 0:
        raise NotImplementedError(f'GPU DF-K: {mf.xc} with omega={omega} alpha={alpha} hyb={hyb} is not a positive operator; use k_backend=1')
    return tuple((float(f), float(w)) for f, w in ((hyb, 0.), (alpha - hyb, omega)) if f != 0)


class RSHExchangeDF(DF):
    '''Density fitting with the interaction v = [hyb + (alpha-hyb) erf(w r)]/r of a range-separated hybrid in both metric and integrals.

    v is positive definite for hyb, alpha >= 0, so one tensor gives the complete K = hyb K_full + (alpha-hyb) K_LR, prefactors included.
    PySCF fits the two terms separately; both ways have the same error against four-center integrals (within 5 uHa of each other),
    but v is better conditioned than erf(w r)/r alone.
    '''
    _keys = {'ops', 'kind', 'low'}

    def __init__(self, dfobj, ops):
        DF.__init__(self, dfobj.mol, dfobj.auxbasis)
        self.max_memory, self.stdout, self.verbose, self.ops = dfobj.max_memory, dfobj.stdout, dfobj.verbose, ops

    def build(self):
        self.auxmol = addons.make_auxmol(self.mol, self.auxbasis)
        need, left = self.cderi_nbytes_estimate() / 1e6, self.max_memory - lib.current_memory()[0]
        if need > .9 * left:
            raise MemoryError(f'exchange tensor needs {need:.0f} MB in RAM, {left:.0f} MB left under max_memory={self.max_memory}')
        # Cholesky of erf(w r)/r succeeds or fails by rounding, and two factorizations of it differ: decide by the eigenvalues, factorize once
        j2c = self._int2c()
        self.kind = 'eig' if scipy.linalg.eigvalsh(j2c, subset_by_index=(0, 0))[0] < incore.LINEAR_DEP_THR else 'cd'
        self.low = incore._eig_decompose(self.mol, j2c) if self.kind == 'eig' else scipy.linalg.cholesky(j2c, lower=True)
        self._cderi = incore.cholesky_eri(self.mol, int3c=self.mol._add_suffix('int3c2e'), int2c=self.mol._add_suffix('int2c2e'), auxmol=self.auxmol, max_memory=left, verbose=self.verbose, ops=self.ops, decompose_j2c=self.kind, low=self.low)
        return self

    def _factor_metric(self):
        return ((self.low, True) if self.kind == 'cd' else self.low), self.kind

    def _int2c(self):
        return sum(f * incore._int2c_omega(self.auxmol, 'int2c2e', w, hermi=1) for f, w in self.ops)


def rsh_exchange_df(dfobj, ops):
    '''RSHExchangeDF of dfobj for these operators, built on first use and kept until ``reset()``.'''
    if dfobj._k_df is None or dfobj._k_df.ops != ops:
        dfobj._k_df = RSHExchangeDF(dfobj, ops).build()
    return dfobj._k_df


def uses_gpu_k(mf):
    dfobj = getattr(mf, 'with_df', None)
    return dfobj is not None and getattr(dfobj, 'k_backend', 1) in (2, 3) and dfobj.backend == 1 and not mf.only_dfj


def uses_gpu_rsh_k(mf):
    '''K comes from get_k_rsh() with all prefactors and without `_cderi`: range-separated hybrids, and every hybrid with COSX.'''
    return uses_gpu_k(mf) and (mf.with_df.k_backend == 3 or mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)[0] != 0)


def get_k_rsh(mf, dm):
    '''hyb K_full + (alpha-hyb) K_LR of the functional of mf.'''
    if mf.with_df.k_backend == 3:
        from .cosx import cosx_plan
        return cosx_plan(mf).get_k(dm)
    return get_k(rsh_exchange_df(mf.with_df, k_operators(mf)), dm)


def overlaps_cpu_j(mf):
    '''True if a hybrid SCF object can run DF-J on a worker thread while this one does XC and then K on the GPU.'''
    if not uses_gpu_k(mf):
        return False
    d = mf.with_df
    return d._cderi is not None or (uses_gpu_rsh_k(mf) and (d._j_only is not None or d._j_direct is not None))


def k_plan(dfobj):
    '''DFKPlan of ``dfobj``, cached on it until ``reset()`` or a new `_cderi`.'''
    plan = dfobj._k_plan
    if not isinstance(plan, DFKPlan) or plan.ctx is not get_ctx() or plan.cderi is not dfobj._cderi:
        plan = dfobj._k_plan = DFKPlan(dfobj)
    return plan


def get_k(dfobj, dm):
    return k_plan(dfobj).get_k(dm)
