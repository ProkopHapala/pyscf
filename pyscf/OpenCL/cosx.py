"""Seminumerical exchange (COSX) on the GPU: K and its force without a three-index tensor.

    F_n(g) = w_g sum_m phi_m(g) (P D)_mn,   G_m(g) = sum_n F_n(g) int m n v(|r-r_g|) dr,   K = sym[ P^T sum_g phi(g) G(g)^T ]
    v = f0/r + f1 erf(w r)/r in one pass, prefactors of the functional included;   P = (1 + Sn^-1 S)/2, Sn = numerical overlap (overlap fit, as pyscf.sgx)

Sparsity:
  - points come in superboxes of SB = 512 with a list of active AOs: both matrix products run over active AOs only (cosx.cl)
  - shell pairs are skipped per 64 points by |F| times a bound of the integral
Precision: FP32, K summed in FP64 over superboxes. 
Two grids: K(D) = K_coarse(D) + [K_fine(D*) - K_coarse(D*)]; the bracket is computed once, at the first density D* that is close to convergence.
The error is that of the coarse grid for D - D* only. K of the density change alone (incremental SCF) saves little and stalls the SCF: it drops the same terms every time.
Force: derivative of the AOs and of the overlap fit, not of the grid weights. Without the fit term errors are 2-5 times larger.

Switched on by ``apply_gpu_profile(mf, ..., k_backend=3)``. Report: doc/reports/2026-12-24-COSX-GPU.md
"""
import os
from math import pi

import numpy as np
import pyopencl as cl

from pyscf import lib
from . import get_ctx, get_queue
from .box_gemm import build_box_ao_mask_64, build_grids_gpu, build_species_gto, can_build_grids_gpu, split_coords4
from .df_k import TILE_K
from .j_engine import T_MAX, T_STEP, boys_table, cart_list
from .k_force import contracted_shells

SB = 512             # points per superbox
KSUM = 64            # points of K summed in plain FP32, then compensated (Kahan) up to SB
LEVELS = (0, 2)      # sgx grid levels: coarse, fine
CARRY_FORCE = 10.    # with_df.cosx_force (Ha/Bohr) known: corrections are kept up to CARRY_FORCE * cosx_force Bohr if that is more than cosx_carry; their error is ~2e-3 Ha/Bohr^2 * distance, so 2 % of the force
SWITCH = 2e-3        # max |dD| between cycles below which K is computed on the final grid; computed again if D moves by 5 times that
IDEM = 1e-3          # max |DSD - D| of a first density that is good enough for the final grid
CUT = 1e-8           # skip shell pairs that contribute less than this to G
CUT_FORCE = 1e-7     # the same for the forces
CUT_CHANGE = .1      # factor of CUT for a change of the density; with 1 the SCF stalls at |g| = 2e-5 on the final grid
PAIR_CUT = 1e-10     # drop primitive pairs with a smaller integral bound
W_CUT = 1e-10        # drop grid points with a smaller weight
AO_EPS = 1e-6        # AO cutoff of the active lists
CHUNK_BYTES = 2**27  # size of the F and G buffers; more points are done in several chunks
PHI_BYTES = 2**28    # AO values are kept on the card up to this size
_prg_cache = {}


def _e(a): return 'e_%d%d%d' % tuple(a)


def gen_integrals(la, lb, nop, ns):
    '''OpenCL source of cosx_<la><lb>: G += A F for all shell pairs of the class. One work item per grid point, so no two of them write the same element.
    The 64 points of a work group share the screening: every work item tests another pair, the result is a bit mask.'''
    L = la + lb; na, nb = len(cart_list(la)), len(cart_list(lb)); c = []; w = c.append
    w(f'''__kernel __attribute__((reqd_work_group_size(64,1,1))) void cosx_{la}{lb}(__global const float4 *gr, __global const float4 *pr, __global const float4 *ab, __global const int *pq, __global const float *qb, __global const float *Fm,
    __global const float *F, __global float *G, __global const float *boys, int ng, int nt, int nc, int g0, int np, float cut) {{
  const int g = get_global_id(0), t = get_group_id(0), lid = get_local_id(0); __local uint mask[2];
  const float4 chi = gr[2*(g0+g)], clo = gr[2*(g0+g)+1]; int acur = -1;
  float {", ".join(f"ga{i}_{n}=0, fa{i}_{n}=0" for i in range(na) for n in range(ns))};
  for (int kb = 0; kb < np; kb += 64) {{
    if (lid < 2) mask[lid] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    {{ const int k = kb + lid; if (k < np && qb[k] * fmax(Fm[pq[6*k+4]*nt+t], Fm[pq[6*k+5]*nt+t]) >= cut) atomic_or(mask + lid/32, 1u << (lid & 31)); }}
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint m2[2] = {{mask[0], mask[1]}};
    barrier(CLK_LOCAL_MEM_FENCE);  // mask is reset only after all have read it
  for (int mw = 0; mw < 2; mw++) for (uint mb = m2[mw]; mb; mb &= mb - 1) {{
    const int k = kb + 32*mw + 31 - clz(mb & -mb);
    __global const int *s = pq + 6*k;  // prim0, prim1, ao a, ao b, shell a, shell b
    if (s[2] != acur) {{
      if (acur >= 0) {{ {" ".join(f"G[(size_t)(acur+{i}+{n}*nc)*ng+g] += ga{i}_{n};" for i in range(na) for n in range(ns))} }}
      acur = s[2]; {" ".join(f"ga{i}_{n} = 0; fa{i}_{n} = F[(size_t)(acur+{i}+{n}*nc)*ng+g];" for i in range(na) for n in range(ns))}
    }}''')
    es = [a for l in range(la, L + 1) for a in cart_list(l)]
    w('    float ' + ', '.join(_e(a) + '=0' for a in es) + ';')
    w(f'''    for (int ip = s[0]; ip < s[1]; ip++) {{
      const float4 P = pr[4*ip], Pl = pr[4*ip+1], A = pr[4*ip+2], O = pr[4*ip+3];  // P,p | P lo,- | P-A, 1/2p | w^2/(w^2+p), coefficients of the two operators
      const float x = (P.x-chi.x)+(Pl.x-clo.x), y = (P.y-chi.y)+(Pl.y-clo.y), z = (P.z-chi.z)+(Pl.z-clo.z), T0 = P.w*(x*x+y*y+z*z), h = A.w;
      float {", ".join(f"r000_{m}=0" for m in range(L+1))};
      for (int op = 0; op < {nop}; op++) {{
        const float s2 = op ? O.x : 1, T = T0*s2; float u = op ? O.z : O.y;
        float {", ".join(f"F{m}" for m in range(L+1))};
        if (T < {T_MAX}f) {{
          const int i = (int)(T*{1/T_STEP}f+0.5f); const float d = i*{T_STEP}f-T; __global const float *f = boys+i*{L+6};
          F{L} = f[{L}]+d*(f[{L+1}]+d*(0.5f*f[{L+2}]+d*(0.16666667f*f[{L+3}])));''')
    if L: w('          const float e = native_exp(-T), T2 = 2*T;')
    for m in range(L, 0, -1): w(f'          F{m-1} = (T2*F{m}+e)*{1.0/(2*m-1)!r}f;')
    w(f'        }} else {{ const float ti = 1/T; F0 = {.5*pi**.5!r}f*sqrt(ti);' + ' '.join(f'F{m+1} = {m+.5}f*ti*F{m};' for m in range(L)) + ' }')
    for m in range(L + 1): w(f'        r000_{m} += u*F{m};' + (' u *= s2;' if m < L else ''))
    w('      }')
    v = lambda a, m: 'r%d%d%d_%d' % (*a, m)
    for deg in range(1, L + 1):
        for a in cart_list(deg):
            ax = min((i for i in range(3) if a[i]), key=lambda i: a[i]); b = list(a); b[ax] -= 1
            for m in range(L - deg + 1):
                e = f'A.{"xyz"[ax]}*{v(b,m)} - {"xyz"[ax]}*{v(b,m+1)}'
                if b[ax]:
                    d = list(b); d[ax] -= 1; e += f' + {b[ax]}*h*({v(d,m)} - {v(d,m+1)})'
                w(f'      const float {v(a,m)} = {e};')
    w('      ' + ' '.join(f'{_e(a)} += {v(a,0)};' for a in es) + '\n    }')
    if lb: w('    const float4 R = ab[k];')
    h = {(tuple(a), (0, 0, 0)): _e(a) for a in es}
    for l2 in range(1, lb + 1):
        for l1 in range(la, L - l2 + 1):
            for a in cart_list(l1):
                for b in cart_list(l2):
                    ax = min((i for i in range(3) if b[i]), key=lambda i: b[i]); b1 = list(b); b1[ax] -= 1; a1 = list(a); a1[ax] += 1
                    n = 'h_%d%d%d_%d%d%d' % (*a, *b); w(f'    const float {n} = {h[tuple(a1), tuple(b1)]} + R.{"xyz"[ax]}*{h[tuple(a), tuple(b1)]};'); h[tuple(a), tuple(b)] = n
    H = lambda i, j: h[tuple(cart_list(la)[i]), tuple(cart_list(lb)[j])]
    for n in range(ns):
        w(f'    {{ __global float *gb = G+(size_t)(s[3]+{n}*nc)*ng+g; __global const float *fb = F+(size_t)(s[3]+{n}*nc)*ng+g;')
        w('      ' + ' '.join(f'const float fb{j} = fb[(size_t){j}*ng];' for j in range(nb)))
        for i in range(na): w(f'      ga{i}_{n} += ' + ' + '.join(f'{H(i,j)}*fb{j}' for j in range(nb)) + ';')
        for j in range(nb): w(f'      gb[(size_t){j}*ng] += ' + ' + '.join(f'{H(i,j)}*fa{i}_{n}' for i in range(na)) + '; ' )
        w('    }')
    w('  } }')
    w(f'  if (acur >= 0) {{ {" ".join(f"G[(size_t)(acur+{i}+{n}*nc)*ng+g] += ga{i}_{n};" for i in range(na) for n in range(ns))} }}\n}}')
    return '\n'.join(c)


def shell_pairs(mol, sh, f):
    '''Primitive pairs grouped by contracted shell pair for the operators f = f0, f1, w^2, {(la, lb): (prim (n,4,4), AB, idx (npair,6), bound)}, la >= lb.'''
    ns = [s[3].size for s in sh]
    ish = np.repeat(np.arange(len(sh)), ns)
    ls, loc = (np.array([s[k] for s in sh], dtype=np.int32) for k in (1, 2))
    R = mol.atom_coords()[[s[0] for s in sh]]
    e, c = np.concatenate([s[3] for s in sh]), np.concatenate([s[4] for s in sh])
    i, j = np.nonzero(ish[:, None] >= ish)
    swap = ls[ish[i]] < ls[ish[j]]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    a, b = ish[i], ish[j]
    p = e[i] + e[j]
    q = c[i] * c[j] * np.exp(-e[i] * e[j] / p * ((R[a] - R[b])**2).sum(1)) * 2 * pi / p * np.where(a == b, .5, 1.)  # a == b: both orders, G gets A and A^T
    keep = np.abs(q) > PAIR_CUT
    i, j, a, b, p, q = (x[keep] for x in (i, j, a, b, p, q))
    out = {}
    for la, lb in sorted(set(zip(ls[a].tolist(), ls[b].tolist()))):
        k = np.flatnonzero((ls[a] == la) & (ls[b] == lb))
        k = k[np.lexsort((b[k], a[k]))]
        A, B = a[k], b[k]
        first = np.flatnonzero(np.r_[True, (A[1:] != A[:-1]) | (B[1:] != B[:-1])])
        P = (e[i[k], None] * R[A] + e[j[k], None] * R[B]) / p[k, None]
        prim = np.zeros((k.size, 4, 4), dtype=np.float32)
        prim[:, 0], prim[:, 1] = split_coords4(P)
        prim[:, 2, :3] = P - R[A]
        s2 = f[2] / (f[2] + p[k])
        prim[:, 0, 3], prim[:, 2, 3], prim[:, 3, :3] = p[k], .5 / p[k], np.stack([s2, q[k] * f[0], q[k] * f[1] * np.sqrt(s2)], axis=1)
        A, B = A[first], B[first]
        AB = np.zeros((A.size, 4), dtype=np.float32)
        AB[:, :3] = R[A] - R[B]
        idx = np.stack([first, np.r_[first[1:], k.size], loc[A], loc[B], A, B], axis=1).astype(np.int32)
        out[la, lb] = prim, AB, idx, np.add.reduceat(np.abs(q[k]), first).astype(np.float32)
    return out


def _program(ctx, classes, nop, ns):
    key = ctx, classes, nop, ns
    if key not in _prg_cache:
        src = ''.join(open(os.path.join(os.path.dirname(__file__), f)).read() + '\n' for f in ('box_gemm.cl', 'df_k.cl', 'cosx.cl')) + '\n'.join(gen_integrals(la, lb, nop, ns) for la, lb in classes)
        opts = ['-cl-mad-enable', '-DGTO_FAST_EXP=1', f'-DSB={SB}', f'-DKSUM={KSUM}', f'-DNSET={ns}'] + [f'-D{k}={v}' for k, v in zip(('TX', 'TY', 'RTX', 'RTY', 'TK'), TILE_K)]
        prg = cl.Program(ctx, src).build(options=opts)
        _prg_cache[key] = {k: cl.Kernel(prg, k) for k in ['cosx_phi', 'cosx_dense', 'cosx_f', 'cosx_k', 'cosx_add', 'cosx_fmax', 'cosx_y', 'cosx_grad'] + ['cosx_%d%d' % k for k in classes]}
    return _prg_cache[key]


class _Chunk:
    '''Superboxes s0 .. s0+ns with their K tasks and the rows of Kpart of every AO.'''
    def __init__(self, s0, s1, off, lst, nc, ro):
        self.s0, self.ng, self.nact = s0, (s1 - s0) * SB, int(off[s1] - off[s0])
        W = TILE_K[0] * TILE_K[2]
        task = [(s, i) for s in range(s0, s1) for i in range(off[s], off[s+1], W)]
        m = lst[off[s0]:off[s1]]
        self.o0, self.sb = int(off[s0]), ro(np.repeat(np.arange(s0, s1), np.diff(off[s0:s1+1])).astype(np.int32))
        self.ntask, self.task = len(task), ro(np.array(task, dtype=np.int32))
        self.rows, self.row_off = ro(np.argsort(m, kind='stable').astype(np.int32)), ro(np.r_[0, np.cumsum(np.bincount(m, minlength=nc))].astype(np.int32))


class _Grid:
    '''Points, active AOs and overlap fit P of one grid level.'''
    def __init__(self, plan, level):
        from pyscf.sgx.sgx_jk import init_gridss
        mol, ro = plan.mol, plan.ro
        g = init_gridss(mol, level, True)
        g = build_grids_gpu(g) if can_build_grids_gpu(g) else g.build()
        k = abs(g.weights) > W_CUT
        X, w = g.coords[k], g.weights[k]
        pad = -len(w) % SB
        X, w = np.vstack([X, np.repeat(X[-1:], pad, axis=0)]), np.append(w, np.zeros(pad))
        self.level, self.size, self.nsb = level, len(w), len(w) // SB
        act = build_box_ao_mask_64(X, plan.gto['sh_pos'], plan.gto['sh_rcut'], plan.gto['sh_cart_owner'])[0].reshape(self.nsb, SB // 64, -1).any(axis=1)
        off, lst = np.r_[0, np.cumsum(act.sum(1))].astype(np.int32), np.nonzero(act)[1].astype(np.int32)
        self.fill, self.lst = act.mean(), lst
        self.gr, self.w, self.off, self.list = ro(np.stack(split_coords4(X), axis=1)), ro(w.astype(np.float32)), ro(off), ro(lst)
        n = max(1, CHUNK_BYTES // (4 * 2 * plan.nc * SB))  # same chunks for one and two density matrices
        self.chunks = [_Chunk(s, min(s + n, self.nsb), off, lst, plan.nc, ro) for s in range(0, self.nsb, n)]
        self.phi = None
        self.keep_phi = 4 * SB * lst.size <= PHI_BYTES
        self.P = None


class CosxPlan:
    def __init__(self, mol, ops, levels=None, cut=None):
        self.ctx, self.queue, self.mol, self.ops = get_ctx(), get_queue(), mol, tuple(ops)
        mf = cl.mem_flags
        self.ro = ro = lambda x: cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x))
        ops = sorted(ops, key=lambda x: x[1])
        if ops[0][1] != 0:
            ops = [(0., 0.)] + ops
        if len(ops) > 2 or ops[-1][1] < 0:
            raise NotImplementedError(f'COSX: operators {ops}')
        self.nop, self.f = len(ops), (np.float32(ops[0][0]), np.float32(ops[-1][0]), np.float32(ops[-1][1]**2))
        self.levels, self.cut = tuple(levels or LEVELS), CUT if cut is None else cut
        self.sh, self.T = contracted_shells(mol)
        self.nc = self.T.shape[0]
        self.gto = build_species_gto(mol, eps=AO_EPS)
        assert self.gto['ncart'] == self.nc
        self.S = mol.intor_symmetric('int1e_ovlp')
        self.bao = ro(np.stack(split_coords4(mol.atom_coords()), axis=1)), *(ro(self.gto[k]) for k in ('sp_gto_range', 'sp_gto_prim', 'cart_meta'))
        self.bshell = ro(np.array([(s[2], (s[1]+1)*(s[1]+2)//2) for s in self.sh], dtype=np.int32))
        self.cls = [(k, len(v[2]), *(ro(x) for x in v), ro(boys_table(sum(k) + 5).astype(np.float32))) for k, v in shell_pairs(mol, self.sh, self.f).items()]
        self.grids, self.bufs, self.last, self.ref, self.events, self.carry = {}, {}, None, None, None, None

    def _kernels(self, ns):
        return _program(self.ctx, tuple(c[0] for c in self.cls), self.nop, ns)

    def _buf(self, name, nbytes):
        if name not in self.bufs or self.bufs[name].size < nbytes:
            self.bufs.pop(name, None)
            self.bufs[name] = cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, int(nbytes))
        return self.bufs[name]

    def _run(self, name, k, gsize, lsize, *args):
        e = k(self.queue, gsize, lsize, *args)
        if self.events is not None:
            self.events.append((name, e))

    def timing(self):
        '''GPU seconds per stage since ``self.events = []``.'''
        self.queue.finish()
        t = {}
        for n, e in self.events:
            t[n] = t.get(n, 0.) + 1e-9 * (e.profile.end - e.profile.start)
        return t

    def grid(self, level):
        if level not in self.grids:
            g = self.grids[level] = _Grid(self, level)
            Sn = self._products(g, 'dense')
            g.Sn = (Sn + Sn.T) / 2
            err = abs(g.Sn - self.S).max()
            if not err < .5:  # also nan
                raise RuntimeError(f'COSX: overlap on grid level {level} ({g.size} points) differs from the analytic one by {err:.1e}, {(abs(g.Sn).max(axis=1) == 0).sum()} empty rows: GPU result is wrong')
            g.P = (np.eye(len(Sn)) + np.linalg.solve(g.Sn, self.S)) / 2
        return self.grids[level]

    def _phi(self, g, chunk):
        def fill(buf):
            self._run('phi', self._kernels(1)['cosx_phi'], (chunk.ng,), None, g.gr, *self.bao, g.off, g.list, buf, np.int32(chunk.s0))
            return buf
        if not g.keep_phi:
            return fill(self._buf('phi', 4 * SB * max(c.nact for c in g.chunks)))
        if g.phi is None:
            g.phi = {}
        if chunk.s0 not in g.phi:
            g.phi[chunk.s0] = fill(cl.Buffer(self.ctx, cl.mem_flags.READ_WRITE, 4 * SB * chunk.nact))
        return g.phi[chunk.s0]

    def _products(self, g, W, force=False, cut=1):
        '''sum_g phi_m(g) G_n(g) in spherical AOs. W (nset,nao,nao) = P D: G = integrals times F = w phi W, result (nset,nao,nao);
        W = 'dense': G = w phi, result (nao,nao).   force: also f[m] = sum_s,n W_mn sum_g grad phi_m(g) G_n(g), (3,nao).'''
        q, i32, nc, dense = self.queue, np.int32, self.nc, isinstance(W, str)
        ns = 1 if dense else len(W)
        k, N, T = self._kernels(ns), ns * nc, self.T
        TX, TY, RTX, RTY, TK = TILE_K
        WT, L, cut = TX * RTX, TX * TY, np.float32(self.cut * (CUT_FORCE / CUT if force else cut))
        loc = cl.LocalMemory(4 * WT * TK), cl.LocalMemory(4 * WT * TK)
        nt, ngmax = -(-N // WT), max(c.ng for c in g.chunks)
        bG, bKp, bK = self._buf('G', 4 * N * ngmax), self._buf('Kpart', 4 * N * max(c.nact for c in g.chunks)), self._buf('K', 8 * N * nc)
        cl.enqueue_fill_buffer(q, bK, np.float64(0), 0, 8 * N * nc)
        if not dense:
            bW, bF, bFm = self._buf('W', 4 * N * nc), self._buf('F', 4 * N * ngmax), self._buf('Fm', 4 * len(self.sh) * ngmax // 64)
            Wc = [(T @ (T @ w).T).astype(np.float32) for w in W]  # [n][m]
            cl.enqueue_copy(q, bW, np.ascontiguousarray(np.vstack(Wc)))
        if force:
            bD, fc = self.ro(np.hstack([w.T for w in Wc])), np.zeros((nc, 3))
        for c in g.chunks:
            s0, ng, phi = i32(c.s0), i32(c.ng), self._phi(g, c)
            cl.enqueue_fill_buffer(q, bG, np.float32(0), 0, 4 * N * c.ng)
            if dense:
                self._run('dense', k['cosx_dense'], (c.ng,), None, g.w, g.off, g.list, phi, bG, s0, ng)
            else:
                self._run('F', k['cosx_f'], (c.ng // WT * nt * L,), (L,), bW, phi, g.w, g.off, g.list, bF, s0, ng, i32(nc), i32(N), *loc)
                self._run('Fmax', k['cosx_fmax'], (len(self.sh), c.ng // 64), None, bF, self.bshell, bFm, ng, i32(nc))
                for (la, lb), n, pr, AB, idx, qb, boys in self.cls:
                    self._run('integrals', k[f'cosx_{la}{lb}'], (c.ng,), (64,), g.gr, pr, AB, idx, qb, bFm, bF, bG, boys, ng, i32(c.ng // 64), i32(nc), i32(c.s0 * SB), i32(n), cut)
            self._run('K', k['cosx_k'], (c.ntask * nt * L,), (L,), phi, bG, g.off, c.task, bKp, s0, ng, i32(N), *loc)
            self._run('Kadd', k['cosx_add'], (N, nc), None, bKp, c.row_off, c.rows, bK, i32(N))
            if force:
                self._run('Y', k['cosx_y'], (c.ntask * (SB // WT) * L,), (L,), bD, bG, g.off, g.list, c.task, bF, s0, ng, i32(N), *loc)
                self._add_grad(g, c, bF, fc)
            q.flush()
        K = np.empty((nc, ns, nc))
        cl.enqueue_copy(q, K, bK)
        K = T.T @ K[:, 0] @ T if dense else np.array([T.T @ K[:, s] @ T for s in range(ns)])
        return (K, fc) if force else K

    def _add_grad(self, g, c, bY, fc):
        '''fc[m] += sum_g grad phi_m(g) Y[m][g] over the points of chunk c, Cartesian AOs m.'''
        bf, f = self._buf('f', 32 * c.nact), np.empty((c.nact, 4))
        self._run('grad', self._kernels(1)['cosx_grad'], (c.nact,), None, g.gr, *self.bao, g.list, c.sb, bY, bf, np.int32(c.s0), np.int32(c.o0), np.int32(c.ng))
        cl.enqueue_copy(self.queue, f, bf)
        np.add.at(fc, g.lst[c.o0:c.o0 + c.nact], f[:, 1:])

    def _fit_grad(self, g, B):
        '''f[m] = sum_n B_mn sum_g w grad phi_m(g) phi_n(g) for symmetric B (nao,nao).'''
        i32, nc, k = np.int32, self.nc, self._kernels(1)
        TX, TY, RTX, RTY, TK = TILE_K
        WT, L, fc = TX * RTX, TX * TY, np.zeros((nc, 3))
        loc, bF = (cl.LocalMemory(4 * WT * TK), cl.LocalMemory(4 * WT * TK)), self._buf('F', 4 * nc * max(c.ng for c in g.chunks))
        bB = self.ro((self.T @ B @ self.T.T).astype(np.float32))
        for c in g.chunks:
            self._run('F', k['cosx_f'], (c.ng // WT * -(-nc // WT) * L,), (L,), bB, self._phi(g, c), g.w, g.off, g.list, bF, i32(c.s0), i32(c.ng), i32(nc), i32(nc), *loc)
            self._add_grad(g, c, bF, fc)
        return fc

    def _build(self, dms, g, cut=1):
        K = np.array([g.P.T @ k for k in self._products(g, g.P @ dms, cut=cut)])
        return (K + K.transpose(0, 2, 1)) / 2

    def get_k(self, dm):
        '''K of one or two symmetric density matrices, prefactors of the operators included.'''
        log = lib.logger.new_logger(self.mol)
        t0 = log.init_timer()
        dms = np.asarray(dm)
        if np.iscomplexobj(dms):
            raise NotImplementedError('COSX: complex density matrices')
        nao = dms.shape[-1]
        dms = dms.reshape(-1, nao, nao).copy()
        if abs(dms - dms.transpose(0, 2, 1)).max() > 1e-8 * max(1., abs(dms).max()):
            raise NotImplementedError('COSX: density matrix is not symmetric')
        if len(dms) > 2:
            return np.concatenate([self._build(dms[i:i+2], self.grid(self.levels[-1])) for i in range(0, len(dms), 2)]).reshape(np.shape(dm))
        # K(D) = K_final(D0) + K_coarse(D - D0): K is linear; saves the coarse K of the first density and has less noise than K_coarse(D). Few integrals can be skipped (PTCDA: 150 -> 120 ms)
        if self.last is not None and self.last.shape == dms.shape:
            good = abs(dms - self.last).max() < SWITCH
        else:  # first density: an idempotent one comes from a previous geometry (MD, optimization) and is good, the atomic guess is not idempotent
            self.ref, D = None, dms * (.5 if len(dms) == 1 else 1.)
            good = abs(D @ self.S @ D - D).max() < IDEM
        if good and (self.ref is None or not self.ref[2] or abs(dms - self.ref[0]).max() > 5 * SWITCH):
            self.ref = dms, self._final_k(dms), True
            log.timer('GPU COSX K, final grid', *t0)
        elif self.ref is None:
            self.ref = dms, self._build(dms, self.grid(self.levels[0])), self.levels[0] == self.levels[-1]
            log.timer(f'GPU COSX K, level {self.levels[0]}, {self.grid(self.levels[0]).size} points', *t0)
        K = self.ref[1]
        if self.ref[0] is not dms:
            K = K + self._build(dms - self.ref[0], self.grid(self.levels[0]), CUT_CHANGE)
            log.timer(f'GPU COSX K, change of the density, level {self.levels[0]}', *t0)
        self.last = dms
        return K.copy().reshape(np.shape(dm))

    def _carried(self, what, shape):
        '''Correction coarse -> final grid of a geometry less than carry_max Bohr away, or None.'''
        key, R, x = self.carry.get(what, (None, None, None))
        if key == (self.key, shape) and np.linalg.norm(self.mol.atom_coords() - R, axis=1).max() < self.carry_max:
            return x

    def _final(self, what, shape, f):
        '''f(level) on the final grid, or on the coarse one + correction carried from a previous geometry.'''
        coarse, fine = self.levels[0], self.levels[-1]
        if self.carry is None or fine <= coarse:
            return f(fine)
        x, m = self._carried(what, shape), f(coarse)
        if x is None:
            y = f(fine)
            self.carry[what] = (self.key, shape), self.mol.atom_coords(), y - m
            return y
        return m + x

    def _final_k(self, dms):
        return self._final('K', dms.shape, lambda l: self._build(dms, self.grid(l)))

    def force(self, dm):
        '''Force of E = -c sum_s Tr(D_s K_s), c = 1/4 for one closed-shell density matrix, 1/2 for two spins, on the final grid, (natm,3).'''
        dms = np.asarray(dm)
        c, dms = (.25 if dms.ndim == 2 else .5), dms.reshape(-1, *dms.shape[-2:])
        return self._final('F', dms.shape, lambda l: self._force(dms, c, self.grid(l)))

    def _force(self, dms, c, g):
        K0, fc = self._products(g, g.P @ dms, force=True)
        fc *= 4 * c
        # overlap fit: dP = Sn^-1 (dS - dSn Sn^-1 S)/2
        A = 2 * c * sum(d @ k.T for d, k in zip(dms, K0)) @ np.linalg.inv(g.Sn)
        B = np.linalg.solve(g.Sn, self.S) @ A
        fc -= self._fit_grad(g, B + B.T)
        fao = np.einsum('xmn,nm->mx', self.mol.intor('int1e_ipovlp'), A + A.T)
        atom = np.repeat([s[0] for s in self.sh], [(s[1]+1)*(s[1]+2)//2 for s in self.sh])
        f = np.array([fao[a:b].sum(axis=0) for a, b in self.mol.aoslice_by_atom()[:, 2:]])
        np.add.at(f, atom, fc)
        return f


def cosx_plan(mf):
    '''CosxPlan of mf, kept on mf.with_df until reset() or another functional. with_df.cosx_carry (Bohr, 0 = off): corrections of the coarse grid are kept while no atom moves further, or further than allowed by the size of the forces, with_df.cosx_force.'''
    from .df_k import k_operators
    d, ops = mf.with_df, k_operators(mf)
    if not isinstance(d._k_plan, CosxPlan) or d._k_plan.ops != ops or d._k_plan.mol is not mf.mol or d._k_plan.ctx is not get_ctx() or d._k_plan.levels != tuple(d.cosx_levels or LEVELS):
        d._k_plan = p = CosxPlan(mf.mol, ops, d.cosx_levels)
        if d.cosx_carry:
            m = mf.mol
            p.carry, p.carry_max, p.key = d._cosx_corr, max(d.cosx_carry, CARRY_FORCE * d.cosx_force), (ops, p.levels, m.nelec, m.cart, m._bas.tobytes(), m._env[m.nbas and m._bas[:, 5].min():].tobytes())
    return d._k_plan
