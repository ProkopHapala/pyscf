"""Three-center part of the density-fitted exchange force on the GPU (McMurchie-Davidson, as j_engine.py).

    F = sum_Pmn G_Pmn d(mn|v|P),   G_P = sum_s C_s D_P^s C_s^T,   v = f0/r + f1 erf(w r)/r
Unlike J, G does not factorize into bra and ket, so every (AO primitive pair p, auxiliary function P) has its own Hermite coefficients:
  1. df_x (df_k.cl)  G_P in contracted Cartesian AOs from D_P between occupied orbitals, FP32
  2. hmap            H[P][row][p] = sum_ab S[row,ab][p] G_P[ab]; the sparsity of S is the same for all pairs of one (la, lb).
                     rows: 4 fields (h, dh/dR_x, dh/dR_y, dh/dR_z; R = A-B) times Hermite index t+u+v <= L = la+lb
  3. kforce          one generated kernel per (L, lc):  F_P = sum h V_(tuv+1),  F_R = sum dh/dR V_tuv
     dE/dA = a/p F_P + F_R,   dE/dB = b/p F_P - F_R,   dE/dC = -F_P
Precision: FP32 with FP64 sums; forces agree with FP64 int3c2e_ip1 to 1e-7 Ha/bohr (tests/test_k_force_gpu.py). Unlike J there are no large cancelling terms.
"""
from math import pi

import numpy as np
import pyopencl as cl

from pyscf.gto.mole import cart2sph
from . import get_ctx, get_queue
from .box_gemm import SP_CART_FACTOR, split_coords4
from .df_k import TILE_K, build_df_k_program
from .j_engine import MAX_L, T_MAX, T_STEP, boys_table, cart_list, hermite_E, hermite_index, nherm, schwarz, shift

CUTOFF = 1e-10    # skip primitive triples with a smaller bound of their force contribution
BLOCK = 128       # auxiliary functions per block
MIN_SIZE = 3e6    # nao^2 naux from which use_gpu() says yes (benzene/def2-SVP: 7e6, 0.08 s against 0.18 s)
MAX_UNROLL = 400  # terms of the auxiliary contraction written out in a kernel
G_BYTES = 2**27   # largest G buffer; the exchange tensor and the XC plan stay on the card
H_BYTES = 2**27   # Hermite coefficient buffer
_cache = {}

HELPERS = '''
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
// H[m][row][p] = sum_e S[e][p] G[m][i0[p]+ka][j0[p]+kb] over e = row_ptr[row] .. row_ptr[row+1], (ka,kb) = ab[e]; kab: the nab offsets in G
__kernel void hmap(__global const float *G, __global const float *S, __global const int *ij0, __global const int *row_ptr, __global const int *ab, __global const int *kab,
                   __global float *H, int nrow, int nab, int np, int nao, int p0, int npair) {
    const int p = get_global_id(0), m = get_global_id(1);
    if (p >= np) return;
    __global const float *g = G + (size_t)m * nao * nao + ij0[p0 + p];
    float gp[MAX_AB];  // read the scattered elements of G once
    for (int k = 0; k < nab; k++) gp[k] = g[kab[k]];
    for (int r = 0; r < nrow; r++) {
        float s = 0.0f;
        for (int e = row_ptr[r]; e < row_ptr[r + 1]; e++) s = fma(S[(size_t)e * npair + p0 + p], gp[ab[e]], s);
        H[((size_t)m * nrow + r) * np + p] = s;
    }
}
'''


def hermite_dE(la, lb, a, b, AB):
    '''hermite_E and its derivative with respect to AB = A - B, dict[i,j] -> (E_t, dE_t/dAB).'''
    p = a + b
    PA, PB, o2p, mu = -b / p, a / p, 0.5 / p, a * b / p
    e0 = np.exp(-mu * AB * AB)
    out = {(0, 0): ([e0], [-2 * mu * AB * e0])}

    def up(ed, c):
        e, d = ed
        n, z = len(e), np.zeros_like(p)
        at = lambda v, t: v[t] if 0 <= t < n else z
        return ([o2p * at(e, t-1) + c * AB * at(e, t) + (t+1) * at(e, t+1) for t in range(n + 1)],
                [o2p * at(d, t-1) + c * AB * at(d, t) + c * at(e, t) + (t+1) * at(d, t+1) for t in range(n + 1)])
    for i in range(la + 1):
        if i: out[i, 0] = up(out[i-1, 0], PA)
        for j in range(1, lb + 1):
            out[i, j] = up(out[i, j-1], PB)
    return out


def _c2s(mol, l):
    return np.eye((l + 1) * (l + 2) // 2) if mol.cart else cart2sph(l, normalized='sp')


def contracted_shells(mol):
    '''Single contracted functions: atom, l, first Cartesian index, exponents, coefficients; and T (ncart, nao) with C_cart = T C.'''
    sh, blocks, loc = [], [], 0
    for ib in range(mol.nbas):
        l = int(mol.bas_angular(ib))
        cc = np.asarray(mol._libcint_ctr_coeff(ib)) * SP_CART_FACTOR.get(l, 1.0)
        for c in cc.T:
            k = c != 0
            sh.append((mol.bas_atom(ib), l, loc, mol.bas_exp(ib)[k], c[k]))
            blocks.append(_c2s(mol, l))
            loc += blocks[-1].shape[0]
    T, i, j = np.zeros((loc, mol.nao)), 0, 0
    for b in blocks:
        T[i:i+b.shape[0], j:j+b.shape[1]] = b
        i, j = i + b.shape[0], j + b.shape[1]
    return sh, T


def pair_classes(mol, sh, norm, cutoff):
    '''AO primitive pairs by (la, lb): geometry, S of hmap and bounds. norm: |C_i| per Cartesian AO; bound = |force| for |D_P| = 1, |P| = 1.'''
    ns = [s[3].size for s in sh]
    ish = np.repeat(np.arange(len(sh)), ns)
    atom, ls, loc = (np.array([s[k] for s in sh])[ish] for k in range(3))
    exps, cc = np.concatenate([s[3] for s in sh]), np.concatenate([s[4] for s in sh])
    nmax = np.array([norm[s[2]:s[2] + (s[1]+1)*(s[1]+2)//2].max() for s in sh])[ish]
    R, ncart = mol.atom_coords(), norm.size
    i, j = np.tril_indices(exps.size)
    swap = ls[i] < ls[j]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    mu = exps[i] * exps[j] / (exps[i] + exps[j])
    keep = abs(cc[i] * cc[j]) * nmax[i] * nmax[j] * np.exp(-mu * ((R[atom[i]] - R[atom[j]])**2).sum(1)) > 1e-3 * cutoff
    i, j = i[keep], j[keep]
    out = []
    for la in range(ls.max() + 1):
        for lb in range(la + 1):
            k = (ls[i] == la) & (ls[j] == lb)
            ii, jj = i[k], j[k]
            if not ii.size:
                continue
            a, b, A, B = exps[ii], exps[jj], R[atom[ii]], R[atom[jj]]
            p, L = a + b, la + lb
            idx, inv = hermite_index(L)
            nh, scale = len(idx), cc[ii] * cc[jj] * np.where(ii == jj, 1., 2.)
            E = [hermite_dE(la, lb, a, b, A[:, x] - B[:, x]) for x in range(3)]
            nb = (lb + 1) * (lb + 2) // 2
            ent = []  # row, ka*nb+kb, values
            for ka, ca in enumerate(cart_list(la)):
                for kb, cb in enumerate(cart_list(lb)):
                    ed = [E[x][ca[x], cb[x]] for x in range(3)]
                    for f in range(4):
                        ex, ey, ez = (ed[x][f == x + 1] for x in range(3))
                        for t in range(len(ex)):
                            for u in range(len(ey)):
                                for v in range(len(ez)):
                                    val = scale * ex[t] * ey[u] * ez[v]
                                    if val.any():
                                        ent.append((f * nh + inv[t, u, v], ka * nb + kb, val))
            ent.sort(key=lambda e: e[0])
            S = np.array([e[2] for e in ent])
            rows = np.array([e[0] for e in ent])
            hsum = np.zeros((4 * nh, ii.size))
            np.add.at(hsum, rows, abs(S))
            hsum = hsum.reshape(4, nh, -1).transpose(0, 2, 1)
            q = np.max([schwarz(L + 1, p, g, upper=True) for g in shift(L, hsum[0])] + [schwarz(L, p, g, upper=True) for g in hsum[1:]], axis=0) * nmax[ii] * nmax[jj]
            o = np.argsort(-q, kind='stable')
            o = o[q[o] > 0]
            out.append(dict(L=L, q=q[o], P=((a[:, None] * A + b[:, None] * B) / p[:, None])[o], p=p[o], ap=(a / p)[o], ia=atom[ii][o], ib=atom[jj][o],
                            ij0=(loc[ii] * ncart + loc[jj])[o].astype(np.int32), S=S[:, o].astype(np.float32),
                            row_ptr=np.searchsorted(rows, np.arange(4 * nh + 1)).astype(np.int32), ab=np.array([e[1] for e in ent], dtype=np.int32),
                            kab=np.array([ka * ncart + kb for ka in range((la + 1) * (la + 2) // 2) for kb in range(nb)], dtype=np.int32)))
    return out


def aux_hermite(auxmol, l):
    '''M[tuv, m]: chi_m = sum_tuv M o2q^((l+t+u+v)/2) Lambda_tuv, o2q = 1/(2q), without the contraction coefficient.'''
    E = hermite_E(l, 0, np.array([.5]), np.zeros(1), np.zeros(1))  # o2q = 1
    _, inv = hermite_index(l)
    M = np.zeros((nherm(l), (l + 1) * (l + 2) // 2))
    for k, c in enumerate(cart_list(l)):
        for t, ex in enumerate(E[c[0], 0]):
            for u, ey in enumerate(E[c[1], 0]):
                for v, ez in enumerate(E[c[2], 0]):
                    M[inv[t, u, v], k] += (ex * ey * ez)[0]
    return M @ _c2s(auxmol, l)


def gen_kforce(L, lc, M, nop):
    '''OpenCL source of the (L, lc) kernel; nop: number of operator terms.'''
    Lt = L + 1 + lc
    tl, inv = hermite_index(L + 1)
    sl, _ = hermite_index(lc)
    nh, nk, nm = nherm(L), 6, M.shape[1]
    c = ['#pragma OPENCL EXTENSION cl_khr_fp64 : enable',
         '__kernel void kforce(__global const float4 *pos, __global const float *pexp, __global const float *pq, __global const float *H, int np, int p0,',
         '    __global const float4 *cpos, __global const float *cexp, __global const float *ccoef, __global const float *cq, __global const int *cfun, __global const int *crange,',
         '    __global const float *boys, float f0, float f1, float w2, float cut, __global double *outp, __global double *outc, int npair, __local double4 *red)', '{',
         '  const int p = get_global_id(0), slot = get_global_id(1), lid = get_local_id(0);',
         '  double FP0 = 0, FP1 = 0, FP2 = 0, FR0 = 0, FR1 = 0, FR2 = 0;',
         '  if (p < np) {',
         '  const float4 phi = pos[2*(p0+p)], plo = pos[2*(p0+p)+1]; const float ep = pexp[p0+p]; const float qp = pq[p0+p];',
         '  for (int k = crange[slot]; k < crange[slot+1]; k++) {',
         '    const float bound = qp * cq[k];',
         '    if (bound <= cut) continue;',
         '    const float4 shi = cpos[2*k], slo = cpos[2*k+1];',
         '    const float ' + ', '.join(f'{x.upper()} = ((float)phi.{x} - (float)shi.{x}) + ((float)plo.{x} - (float)slo.{x})' for x in 'xyz') + ', r2 = X*X + Y*Y + Z*Z;',
         f'    const float q = cexp[k], pq_ = ep + q, al = ep * q / pq_, w = (float){2 * pi ** 2.5!r} / (ep * q * sqrt(pq_)) * ccoef[k];',
         f'    float {", ".join(f"r{n}_0_0_0 = 0" for n in range(Lt + 1))};',
         f'    for (int op = 0; op < {nop}; op++) {{',
         '      const float s2 = op ? w2 / (w2 + al) : 1, ao = al * s2, T = ao * r2;  // erf(w r)/r: al -> al w^2/(al + w^2)',
         f'      float {", ".join(f"F{m}" for m in range(Lt + 1))};',
         f'      if (T < (float){T_MAX!r}f) {{',
         f'        const int i = convert_int(T * {int(1 / T_STEP)} + (float)0.5f); const float d = i * (float){T_STEP!r}f - T, e = exp(-T), T2 = 2 * T; __global const float *f = boys + i * {Lt + nk};',
         f'        F{Lt} = f[{Lt}] + d*(f[{Lt+1}] + d*(float)(1.0/2)*(f[{Lt+2}] + d*(float)(1.0/3)*(f[{Lt+3}] + d*(float)(1.0/4)*(f[{Lt+4}] + d*(float)(1.0/5)*f[{Lt+5}]))));']
    c += [f'        F{m-1} = (T2 * F{m} + e) * (float)(1.0/{2*m-1});' for m in range(Lt, 0, -1)]
    c.append(f'      }} else {{ const float ti = 1 / T; F0 = (float){0.5 * pi ** 0.5!r} * sqrt(ti);')
    c += [f'        F{m+1} = (float)({2*m+1}*0.5) * ti * F{m};' for m in range(Lt)]
    c.append('      }')
    c.append('      float u = w * (op ? f1 : f0) * sqrt(s2); const float m2a = -2 * ao;')
    c += [f'      r{n}_0_0_0 += u * F{n};' + (' u *= m2a;' if n < Lt else '') for n in range(Lt + 1)]
    c.append('    }')
    for deg in range(1, Lt + 1):
        for tuv in cart_list(deg):
            ax = min((i for i in range(3) if tuv[i]), key=lambda i: tuv[i])
            a = list(tuv); a[ax] -= 1
            for n in range(Lt - deg + 1):
                e = f'{"XYZ"[ax]} * r{n+1}_{a[0]}_{a[1]}_{a[2]}'
                if a[ax]:
                    b = list(a); b[ax] -= 1
                    e += f' + {a[ax]} * r{n+1}_{b[0]}_{b[1]}_{b[2]}'
                c.append(f'    const float r{n}_{tuv[0]}_{tuv[1]}_{tuv[2]} = {e};')
    c.append('    const float o0 = 1, o1 = (float)0.5f / q' + ''.join(f', o{n} = o{n-1} * o1' for n in range(2, lc + 1)) + ';')
    c.append('    __global const float *h; float fp0 = 0, fp1 = 0, fp2 = 0, fr0 = 0, fr1 = 0, fr2 = 0;')
    if L <= 2 and len(tl) * np.count_nonzero(abs(M) > 1e-14) <= MAX_UNROLL:
        for m in range(nm):
            c.append(f'    h = H + (size_t)(cfun[k] + {m}) * {4 * nh} * np + p; {{')
            for i, t in enumerate(tl):  # V_tuv of auxiliary component m
                terms = [f'(float){float((-1)**sum(s) * M[j, m])!r} * o{(lc + sum(s)) // 2} * r0_{t[0]+s[0]}_{t[1]+s[1]}_{t[2]+s[2]}' for j, s in enumerate(sl) if abs(M[j, m]) > 1e-14]
                c.append(f'      const float v{i} = {" + ".join(terms)};')
            for i, t in enumerate(tl[:nh]):
                up = [inv[tuple(t[y] + (x == y) for y in range(3))] for x in range(3)]
                c.append(f'      {{ const float a = h[{i}*np]; ' + ' '.join(f'fp{x} += a * v{up[x]}; fr{x} += (float)h[{(x+1)*nh+i}*np] * v{i};' for x in range(3)) + ' }')
            c.append('    }')
    else:  # loops over tables: straight-line code of high L takes many seconds to compile
        nz = [np.flatnonzero(abs(M[:, m]) > 1e-14) for m in range(nm)]
        full, finv = hermite_index(Lt)
        tab = lambda t, name, x: f'__constant {t} {name}[] = {{{", ".join(str(v) for v in x)}}};'
        c[1:1] = [tab('int', 'MP', np.cumsum([0] + [len(z) for z in nz])), tab('int', 'MS', np.concatenate(nz)), tab('int', 'MO', [(lc + sum(sl[k])) // 2 for z in nz for k in z]),
                  tab('float', 'MV', [float((-1)**sum(sl[k]) * M[k, m]) for m, z in enumerate(nz) for k in z]),
                  tab('short', 'IR', [finv[tuple(x + y for x, y in zip(t, s))] for t in tl for s in sl]), tab('short', 'UP', [inv[tuple(t[y] + (x == y) for y in range(3))] for t in tl[:nh] for x in range(3)])]
        c.append(f'    const float oo[] = {{{", ".join(f"o{n}" for n in range(lc + 1))}}}, R[] = {{{", ".join(f"r0_{t}_{u}_{v}" for t, u, v in full)}}};')
        c.append(f'''    for (int m = 0; m < {nm}; m++) {{
      float v[{len(tl)}], aa[{len(sl)}];
      for (int e = MP[m]; e < MP[m+1]; e++) aa[e - MP[m]] = MV[e] * oo[MO[e]];
      for (int i = 0; i < {len(tl)}; i++) {{ float s = 0; for (int e = MP[m]; e < MP[m+1]; e++) s += aa[e - MP[m]] * R[IR[i * {len(sl)} + MS[e]]]; v[i] = s; }}
      h = H + (size_t)(cfun[k] + m) * {4 * nh} * np + p;
      for (int i = 0; i < {nh}; i++) {{
        const float a = h[i*np];
        fp0 += a * v[UP[3*i]]; fp1 += a * v[UP[3*i+1]]; fp2 += a * v[UP[3*i+2]];
        fr0 += (float)h[({nh}+i)*np] * v[i]; fr1 += (float)h[({2*nh}+i)*np] * v[i]; fr2 += (float)h[({3*nh}+i)*np] * v[i];
      }}
    }}''')
    c.append('    ' + ' '.join(f'FP{x} += fp{x}; FR{x} += fr{x};' for x in range(3)))
    c.append('  }')
    c.append('  __global double *o = outp + ((size_t)slot * npair + p0 + p) * 6;')
    c.append('  ' + ' '.join(f'o[{x}] += FP{x}; o[{x+3}] += FR{x};' for x in range(3)))
    c += ['  }', '  red[lid] = (double4)(FP0, FP1, FP2, 0);', '  barrier(CLK_LOCAL_MEM_FENCE);',
          '  if (lid == 0) {', '    double4 s = 0;', '    for (int i = 0; i < (int)get_local_size(0); i++) s += red[i];',
          '    __global double *oc = outc + ((size_t)slot * get_num_groups(0) + get_group_id(0)) * 3;', '    oc[0] = s.x; oc[1] = s.y; oc[2] = s.z;', '  }', '}']
    return '\n'.join(c)


def _kernel(ctx, L, lc, M, nop, cart):
    key = ctx, L, lc, nop, cart
    if key not in _cache:
        _cache[key] = cl.Kernel(cl.Program(ctx, gen_kforce(L, lc, M, nop)).build(), 'kforce')
    kb = ctx, 'boys', L + lc
    if kb not in _cache:
        _cache[kb] = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(boys_table(L + 1 + lc + 5), dtype=np.float32))
    return _cache[key], _cache[kb]


def use_gpu(mol, auxmol):
    '''Is the GPU faster than the screened CPU code, and the angular momentum supported?'''
    return mol.nao**2 * auxmol.nao > MIN_SIZE and 2 * mol._bas[:, 1].max() + 1 + auxmol._bas[:, 1].max() <= MAX_L


def force_3c(mol, auxmol, orb, ops, cutoff=CUTOFF):
    '''sum_Pmn G_Pmn d(mn|v|P)/dR at fixed G, split into the AO centers and the auxiliary centers, (2,natm,3).

    orb: list of (C (nao,no), D (naux,no,no) symmetric), G_P = sum C D_P C^T; ops: ((f, w), ..), at most one w = 0 and one w > 0.'''
    ops = sorted(ops, key=lambda x: x[1])
    if len(ops) > 2 or (len(ops) == 2 and ops[0][1] != 0) or ops[-1][1] < 0:
        raise NotImplementedError(f'K force on the GPU: operators {ops}')
    if ops[0][1] != 0:  # erf term only: kernel terms are 1/r first
        ops = [(0., 0.)] + ops
    f0, f1, w2, nop = ops[0][0], ops[-1][0], ops[-1][1]**2, len(ops)
    ctx, q = get_ctx(), get_queue()
    if (ctx, 'helpers') not in _cache:
        prg = cl.Program(ctx, HELPERS).build(options=f'-DMAX_AB={((MAX_L // 2 + 1) * (MAX_L // 2 + 2) // 2)**2}')
        _cache[ctx, 'helpers'] = [cl.Kernel(prg, 'hmap')] + [cl.Kernel(build_df_k_program(), n) for n in ('swap12', 'df_x')]
    hmap, swap12, df_x = _cache[ctx, 'helpers']
    mf = cl.mem_flags
    ro = lambda x: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x))
    rw = lambda n: cl.Buffer(ctx, mf.READ_WRITE, max(int(n), 8))
    TX, TY, RTX, RTY, TK = TILE_K
    W, LSZ = TX * RTX, TX * TY
    loc = cl.LocalMemory(4 * W * TK), cl.LocalMemory(4 * W * TK)
    gemm = lambda A, B, X, M, K, N: df_x(q, (-(-M // W) * -(-N // W) * LSZ,), (LSZ,), A, B, X, np.int32(M), np.int32(K), np.int32(N), *loc)
    i32, f32 = np.int32, np.float32

    sh, T = contracted_shells(mol)
    orb = [(T @ C, D) for C, D in orb]
    nao, nos = T.shape[0], [C.shape[1] for C, _ in orb]
    nk = sum(nos)
    pairs = pair_classes(mol, sh, np.sqrt(sum((C**2).sum(1) for C, _ in orb)), cutoff)
    dnorm = np.sqrt(sum((D**2).sum((1, 2)) for _, D in orb))
    CT = [ro(C.T.astype(f32)) for C, _ in orb]
    CTall = ro(np.hstack([C for C, _ in orb]).T.astype(f32))
    aux_atom, aux_l, aux_loc = auxmol._bas[:, 0], auxmol._bas[:, 1], auxmol.ao_loc
    maxl = np.unique(aux_l).tolist()

    # auxiliary blocks of one l: functions, primitives ordered by atom
    blocks, maxf = [], int(G_BYTES // (4 * nao * max(nao, nk)))
    for l in maxl:
        nf = 2 * l + 1 if not auxmol.cart else (l + 1) * (l + 2) // 2
        fn = [(aux_atom[b], b, ic) for b in np.flatnonzero(aux_l == l) for ic in range(auxmol.bas_nctr(b))]
        n = max(1, min(BLOCK, maxf) // nf)
        M = aux_hermite(auxmol, l)
        blocks += [(l, nf, M, fn[k:k+n]) for k in range(0, len(fn), n)]
    natslot = max(len({f[0] for f in b[3]}) for b in blocks)
    maxP = max(len(b[3]) * b[1] for b in blocks)
    bG, bT = rw(4 * maxP * nao**2), rw(4 * maxP * nao * nk)
    bTs = rw(4 * maxP * nao * max(nos))
    qcmax = {}
    aux_data = []
    for l, nf, M, fn in blocks:
        funs = np.concatenate([aux_loc[b] + ic * nf + np.arange(nf) for _, b, ic in fn])
        at, slots, ex, cc, cf, bd = [], [0], [], [], [], []
        for k, (ia, b, ic) in enumerate(fn):
            e, c = auxmol.bas_exp(b), auxmol._libcint_ctr_coeff(b)[:, ic] * SP_CART_FACTOR.get(l, 1.0)
            deg = np.array([(l + sum(s)) / 2 for s in hermite_index(l)[0]])
            hm = abs(M).sum(1)[None] * (.5 / e[:, None])**deg * abs(c)[:, None]
            bd.append(schwarz(l, e, hm, upper=True) * dnorm[funs[k*nf:(k+1)*nf]].max())
            if at and at[-1] == ia: slots[-1] += e.size
            else: at.append(ia); slots.append(slots[-1] + e.size)
            ex.append(e); cc.append(c); cf.append(np.full(e.size, k * nf))
        ex, cc, cf, bd = (np.concatenate(x) for x in (ex, cc, cf, bd))
        pos = np.stack(split_coords4(np.repeat(auxmol.atom_coords()[at], np.diff(slots), axis=0)), axis=1)
        aux_data.append((funs, np.array(at), slots, ex, cc, cf, bd, pos))
        qcmax[l] = max(qcmax.get(l, 0.), bd.max())

    fmax = sum(abs(f) for f, _ in ops)
    for c in pairs:
        n = int((c['q'] * max(qcmax.values()) * fmax > cutoff).sum())  # sorted by bound
        c['n'], c['nrow'] = n, 4 * nherm(c['L'])
        if n == 0:
            continue
        n64 = -(-n // 64) * 64
        c['buf'] = dict(pos=ro(np.stack(split_coords4(c['P'][:n]), axis=1)), q=ro((c['q'][:n] * fmax).astype(f32)), S=ro(c['S'][:, :n]), ij0=ro(c['ij0'][:n]), row_ptr=ro(c['row_ptr']), kab=ro(c['kab']), ab=ro(c['ab']), p=ro(c['p'][:n].astype(f32)),
                        out=rw(natslot * n * 48), outc=rw(natslot * n64 // 64 * 24))
        cl.enqueue_fill_buffer(q, c['buf']['out'], np.float64(0), 0, natslot * n * 48)
    pairs = [c for c in pairs if c['n']]
    bH = rw(max(H_BYTES, 4 * 64 * maxP * max(c['nrow'] for c in pairs)))
    dC, pending = np.zeros((auxmol.natm, 3)), []
    for (l, nf, M, fn), (funs, at, slots, ex, cc, cf, bd, pos) in zip(blocks, aux_data):
        nP, k0 = funs.size, 0
        for bCT, (C, D), no in zip(CT, orb, nos):
            bD = ro(D[funs].astype(f32))
            gemm(bD, bCT, bTs, nP * no, no, nao)
            swap12(q, (nao, no, nP), None, bTs, bT, i32(no), i32(nk), i32(k0))
            k0 += no
        gemm(bT, CTall, bG, nP * nao, nk, nao)
        bpos, bq, bcf, bsl = ro(pos), ro(bd.astype(f32)), ro(cf.astype(i32)), ro(np.array(slots, dtype=i32))
        bex, bcc = ro(ex.astype(f32)), ro(cc.astype(f32))
        for c in pairs:
            b, n, nrow = c['buf'], int((c['q'][:c['n']] * bd.max() * fmax > cutoff).sum()), c['nrow']
            step = bH.size // (4 * nP * nrow) // 64 * 64
            for p0 in range(0, n, step):
                m = min(step, n - p0)
                m64 = -(-m // 64) * 64
                hmap(q, (m64, nP), (64, 1), bG, b['S'], b['ij0'], b['row_ptr'], b['ab'], b['kab'], bH, i32(nrow), i32(c['kab'].size), i32(m), i32(nao), i32(p0), i32(c['n']))
                knl, boys = _kernel(ctx, c['L'], l, M, nop, bool(auxmol.cart))
                knl(q, (m64, len(at)), (64, 1), b['pos'], b['p'], b['q'], bH, i32(m), i32(p0), bpos, bex, bcc, bq, bcf, bsl,
                    boys, f32(f0), f32(f1), f32(w2), f32(cutoff), b['out'], b['outc'], i32(c['n']), cl.LocalMemory(64 * 32))
                host = np.empty((len(at), m64 // 64, 3))
                cl.enqueue_copy(q, host, b['outc'], is_blocking=False)
                pending.append((at, host))
        q.flush()
    q.finish()
    for at, host in pending:
        dC[at] -= host.sum(1)
    dA = np.zeros((mol.natm, 3))
    for c in pairs:
        n = c['n']
        o = np.empty((natslot, n, 6))
        cl.enqueue_copy(q, o, c['buf']['out'])
        o = o.sum(0)
        fa = c['ap'][:n, None] * o[:, :3] + o[:, 3:]
        for x in range(3):
            dA[:, x] += np.bincount(c['ia'][:n], weights=fa[:, x], minlength=mol.natm) + np.bincount(c['ib'][:n], weights=o[:, x] - fa[:, x], minlength=mol.natm)
    return np.array([dA, dC])
