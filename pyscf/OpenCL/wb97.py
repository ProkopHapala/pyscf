'''wB97 family of functionals on the GPU in FP64 (wb97.cl).'''
import os

import numpy as np
import pyopencl as cl

from pyscf.dft import libxc
from . import round_up

# libxc id: c_x, c_ss, c_ab, omega (libxc src/hyb_gga_xc_wb97.c)
PARAMS = {
    463: ((1., 1.13116, -2.74915, 12.09, -5.71642), (1., -2.55352, 11.8926, -26.9452, 17.0927), (1., 3.99051, -17.0066, 1.07292, 8.88211), .4),          # wB97
    464: ((.842294, .726479, 1.0476, -5.70635, 13.2794), (1., -4.33879, 18.2308, -31.743, 17.2901), (1., 2.37031, -11.3995, 6.58405, -3.78132), .3),       # wB97X
    466: ((.833, .603, 1.194, 0., 0.), (.556, -.257, 0., 0., 0.), (1.219, -1.85, 0., 0., 0.), .3),                                                         # wB97X-V
    471: ((.777964, .66116, .574541, -5.25671, 11.6386), (1., -6.90539, 31.3343, -51.0533, 26.4423), (1., 1.79413, -12.0477, 14.0847, -8.50809), .2),      # wB97X-D
    399: ((.804272, .6989, .50894, -3.744903, 10.06079), (1., -4.868902, 21.295726, -36.020866, 19.177018), (1., 2.433266, -15.446008, 17.64439, -8.879494), .25)}  # wB97X-D3
_knl = {}


def func_id(xc_code):
    '''libxc id if xc_code is one functional of the family, else None.'''
    fn = libxc.parse_xc(xc_code)[1]
    return int(fn[0][0]) if len(fn) == 1 and fn[0][1] == 1 and int(fn[0][0]) in PARAMS else None


def _kernel(queue, xc_code, spin, name):
    fid = func_id(xc_code)
    key = queue.context.int_ptr, fid, spin, name
    if key not in _knl:
        cx, css, cab, om = PARAMS[fid]
        opt = [f'-DSPIN={spin}', f'-DOMEGA={om!r}'] + [f'-D{n}=' + ','.join(repr(x) for x in c) for n, c in (('CX', cx), ('CSS', css), ('CAB', cab))]
        with open(os.path.join(os.path.dirname(__file__), 'wb97.cl')) as f:
            _knl[key] = cl.Kernel(cl.Program(queue.context, f.read()).build(options=opt), name)
    return _knl[key]


def eval_xc_eff(queue, xc_code, rho, spin=0):
    '''Host arrays in FP64, as NumInt.eval_xc_eff: energy per electron (ng,) and potential, same shape as rho: (4, ng), spin=1: (2, 4, ng).'''
    mf, ng, rho = cl.mem_flags, rho.shape[-1], np.ascontiguousarray(rho, dtype=np.float64)
    exc, v = np.empty(ng), np.empty_like(rho)
    b_rho, b_exc, b_v = cl.Buffer(queue.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rho), cl.Buffer(queue.context, mf.WRITE_ONLY, exc.nbytes), cl.Buffer(queue.context, mf.WRITE_ONLY, v.nbytes)
    _kernel(queue, xc_code, spin, 'wb97')(queue, (round_up(ng, 64),), (64,), b_rho, b_exc, b_v, np.int32(ng))
    cl.enqueue_copy(queue, exc, b_exc, is_blocking=False)
    cl.enqueue_copy(queue, v, b_v)
    return exc, v


def eval_buffers(queue, xc_code, rho, weight64, wv, buf_rho, ng):
    '''FP32 densities (list of 1 or 2 spins) -> weighted potentials in the buffers wv, functional in FP64; the total density goes to buf_rho for 2 spins. Returns nelec, excsum.'''
    spin, sums = len(rho) - 1, np.empty((round_up(ng, 64) // 64, 2))
    b = cl.Buffer(queue.context, cl.mem_flags.WRITE_ONLY, sums.nbytes)
    _kernel(queue, xc_code, spin, 'wb97_buf')(queue, (round_up(ng, 64),), (64,), rho[0], rho[-1], weight64, wv[0], wv[-1], buf_rho, b, cl.LocalMemory(64 * 16), np.int32(ng))
    cl.enqueue_copy(queue, sums, b)
    return tuple(sums.sum(axis=0).tolist())
