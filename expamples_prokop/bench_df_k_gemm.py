"""GEMM rates of the DF-K kernels (pyscf/OpenCL/df_k.cl) in the shapes of the 3- and 5-ring ribbons; tile sweep.

  PYTHONPATH=$PWD python3 expamples_prokop/bench_df_k_gemm.py
Useful GFlop only: X counts 2 nP nao^2 N, K counts the triangle, nP nao (nao+1) nocc. Checked against NumPy.
"""
import time
import numpy as np
import pyopencl as cl
from pyscf.OpenCL import get_ctx, get_queue, init_device
from pyscf.OpenCL.df_k import build_df_k_program

init_device(quiet=True)
ctx, q, mf = get_ctx(), get_queue(), cl.mem_flags
buf = lambda a: cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=a)
rng = np.random.default_rng(0)
print(q.device.name, 'max alloc %.2f GB' % (q.device.max_mem_alloc_size / 1e9))

def best(launch, n=4, warm=0.3):
    t, t0 = [], time.time()
    while time.time() - t0 < warm: launch().wait()  # GPU clock ramp-up
    for _ in range(n):
        e = launch(); e.wait(); t.append((e.profile.end - e.profile.start) * 1e-9)
    return min(t)

for nP, nao, nocc in ((128, 331, (66, 65)), (128, 463, (92, 91))):
    N = sum(nocc)
    B, C = rng.normal(size=(nP * nao, nao)).astype('f4'), rng.normal(size=(nao, N)).astype('f4')
    Xr = B @ C
    Y = Xr.reshape(nP, nao, N)[:, :, :nocc[0]].transpose(1, 0, 2).reshape(nao, -1)
    Kr = np.tril(Y @ Y.T)
    bB, bC, bX = buf(B), buf(C), cl.Buffer(ctx, mf.READ_WRITE, Xr.nbytes)
    print(f'nP={nP} nao={nao} nocc={nocc}')
    for tile in ((8, 8, 8, 8, 16), (8, 8, 8, 8, 32), (8, 8, 4, 4, 16), (16, 8, 4, 8, 16), (8, 4, 8, 8, 16), (12, 12, 4, 4, 16), (8, 8, 8, 8, 8)):
        TX, TY, RTX, RTY, TK = tile
        WM, WN, L = TY * RTY, TX * RTX, TX * TY
        prg = build_df_k_program(tile)
        loc = cl.LocalMemory(4 * WM * TK), cl.LocalMemory(4 * WN * TK)
        k = cl.Kernel(prg, 'df_x')
        g = -(-nP * nao // WM) * -(-N // WN) * L
        t = best(lambda: k(q, (g,), (L,), bB, bC, bX, np.int32(nP * nao), np.int32(nao), np.int32(N), *loc))
        X = np.empty_like(Xr); cl.enqueue_copy(q, X, bX).wait()
        line = f'  {tile}: X {2e-9 * nP * nao**2 * N / t:5.0f} GFlop/s err {abs(X - Xr).max() / abs(Xr).max():.0e} | K'
        if WM == WN:
            nt = -(-nao // WM)
            for ns in (1, 4, 8, 16):
                bK = buf(np.zeros((ns, nao, nao), 'f4'))
                k2 = cl.Kernel(prg, 'df_xx')
                t = best(lambda: k2(q, (nt * (nt + 1) // 2 * ns * L,), (L,), bX, bK, *map(np.int32, (nP, nao, N, 0, nocc[0], ns)), *loc))
                K = np.empty((ns, nao, nao), 'f4'); cl.enqueue_copy(q, K, bK).wait()
                line += f'  split{ns} {1e-9 * nP * nao * (nao + 1) * nocc[0] / t:4.0f} ({abs(K.sum(0) - Kr).max() / abs(Kr).max():.0e})'
        print(line, flush=True)
