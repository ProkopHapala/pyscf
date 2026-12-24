'''VV10 non-local correlation on the GPU: the O(ngrids^2) pair sum of ``numint._vv10nlc``; everything linear in ngrids stays on the CPU in FP64.'''
import os
import numpy as np
import pyopencl as cl
from pyscf.dft import numint, xc_deriv
from . import get_ctx, get_queue

BLK = 128  # as in vv10.cl
MAX_PAIRS = 2_000_000_000  # per kernel launch (~50 ms on GTX 1650), keeps the display responsive
_krn = {}


def _kernel(ctx):
    if id(ctx) not in _krn:
        with open(os.path.join(os.path.dirname(__file__), 'vv10.cl')) as f:
            _krn[id(ctx)] = cl.Kernel(cl.Program(ctx, f.read()).build(), 'vv10_pairs')
    return _krn[id(ctx)]


def pair_sum(vvcoords, coords, W0p, W0, K, Kp, RpW):
    '''F, U, W of ``VXC_vv10nlc`` (lib/dft/nr_numint.c), same arguments.'''
    ctx, queue = get_ctx(), get_queue()
    ni, nj = len(coords), len(vvcoords)
    if ni == 0 or nj == 0:
        return np.zeros((3, ni))
    npad = -nj % BLK
    x0 = vvcoords.mean(axis=0)
    pi = np.column_stack([coords - x0, W0]).astype(np.float32)
    pj = np.column_stack([vvcoords - x0, W0p]).astype(np.float32)
    kj = np.column_stack([Kp, RpW]).astype(np.float32)
    pj = np.vstack([pj, np.ones((npad, 4), dtype=np.float32)])
    kj = np.vstack([kj, np.tile(np.float32([1, 0]), (npad, 1))])  # zero weight
    mf = cl.mem_flags
    bufs = [cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a)) for a in (pi, K.astype(np.float32), pj, kj)]
    out = np.empty((ni, 4))
    buf_out = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)
    krn, wg = _kernel(ctx), 64
    step = max(wg, MAX_PAIRS // len(pj) // wg * wg)
    for i0 in range(0, ni, step):
        n = -(-min(step, ni - i0) // wg) * wg
        krn(queue, (n,), (wg,), *bufs, buf_out, np.int32(ni), np.int32(len(pj)), global_offset=(i0,))
        queue.flush()
    cl.enqueue_copy(queue, out, buf_out).wait()
    return out[:, 0] * -1.5, out[:, 1], out[:, 2]


def exc_vxc(rho, coords, weights, nlc_coefs):
    '''Energy per electron and potential (4, ngrids) of the terms ``nlc_coefs`` (``NumInt.nlc_coeff``) for the total density rho (4, ngrids).'''
    exc, vxc = 0., 0.
    for pars, fac in nlc_coefs:
        e, v = numint._vv10nlc(rho, coords, rho, weights, coords, pars, pair_sum=pair_sum)
        exc, vxc = exc + e * fac, vxc + v * fac
    return exc, xc_deriv.transform_vxc(rho, vxc, 'GGA', spin=0)
