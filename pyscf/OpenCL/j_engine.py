"""Coulomb engine (McMurchie-Davidson, density contracted) for density-fitting forces on the GPU.

Every charge distribution, an AO primitive pair contracted with the density matrix or an auxiliary primitive, is a sum of
Hermite Gaussians  h_tuv d^t/dPx d^u/dPy d^v/dPz exp(-p |r-P|^2).  One generated kernel per (Lt, Ls) computes at each target
    V_tuv(P) = sum_src 2 pi^(5/2) / (p q sqrt(p+q)) sum_abc (-1)^(a+b+c) h_abc R_(t+a,u+b,v+c)(alpha, P-Q),   t+u+v <= Lt
so no integrals are stored and the cost depends on total L only.  E = c.rho - c.(P|Q).c/2 at fixed D and c gives
    dE/dA from V of the auxiliary density at the AO pairs, dE/dC from V of (AO pairs - auxiliary) at the auxiliary centers.
Precision: contributions with Schwarz bound > FP64_CUT are done in FP64, the rest in FP32; sums are always FP64.
"""
import threading
from functools import lru_cache
from math import pi

import numpy as np
from scipy.sparse import csr_matrix

from pyscf.df.df_jk import solve_metric
from pyscf.gto.mole import cart2sph
from .box_gemm import SP_CART_FACTOR, split_coords4

CUTOFF = 1e-10     # skip target/source primitives if sqrt((t|t)) sqrt((s|s)) is below
FP64_CUT = 1e-4    # and use FP64 above this
DIRECT_J_MIN = 5e7  # nao^2 naux from which use_direct_j() says yes
MAX_L = 14         # Lt + Ls; the generated code grows as ~L^4
T_MAX, T_STEP = 46.0, 1.0 / 16
_prg_cache = {}
_boys_cache = {}
_kernel_cache = {}


@lru_cache(None)
def hermite_index(L):
    '''(t,u,v) with t+u+v <= L ordered by degree, so lower L is a prefix; and the inverse map.'''
    lst = [(t, u, n - t - u) for n in range(L + 1) for t in range(n, -1, -1) for u in range(n - t, -1, -1)]
    return lst, {k: i for i, k in enumerate(lst)}


def nherm(L):
    return (L + 1) * (L + 2) * (L + 3) // 6


def cart_list(l):
    return [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]


@lru_cache(None)
def boys_table(mmax):
    '''F_m(T) at T = 0, T_STEP, .. T_MAX for m <= mmax, by downward recursion from the ascending series.'''
    T = np.arange(int(T_MAX / T_STEP) + 2) * T_STEP
    term = np.full_like(T, 1.0 / (2 * mmax + 1))
    s = term.copy()
    for k in range(1, 400):
        term = term * 2 * T / (2 * mmax + 2 * k + 1)
        s += term
    F = np.empty((T.size, mmax + 1))
    eT = np.exp(-T)
    F[:, mmax] = s * eT
    for m in range(mmax, 0, -1):
        F[:, m - 1] = (2 * T * F[:, m] + eT) / (2 * m - 1)
    F.flags.writeable = False  # shared by all callers
    return F


def gen_kernel(Lt, Ls):
    '''Straight-line OpenCL source of the (Lt, Ls) kernel; REAL is float or double.'''
    L = Lt + Ls
    tl, _ = hermite_index(Lt)
    sl, _ = hermite_index(Ls)
    nk = 6
    c = ['#pragma OPENCL EXTENSION cl_khr_fp64 : enable',
         '__kernel void jpot(__global const float4 *t_pos, __global const REAL *t_exp, __global const float *t_q, int nt,',
         '    __global const float4 *s_pos, __global const REAL *s_exp, __global const float *s_q, __global const REAL *s_h, int ns,',
         '    __global const REAL *boys, float cut_hi, float cut_lo, double sign, __global double *out)', '{',
         '  const int it = get_global_id(0), ic = get_global_id(1), nc = get_global_size(1);',
         '  if (it >= nt) return;',
         f'  double {", ".join(f"V{i}=0" for i in range(len(tl)))};',
         '  const float4 phi = t_pos[2*it], plo = t_pos[2*it+1]; const REAL p = t_exp[it]; const float tq = t_q[it];',
         '  // sources are sorted by descending bound: this pass covers cut_lo < tq*s_q <= cut_hi, chunk ic takes every nc-th one',
         '  int a = 0, b = ns;',
         '  while (a < b) { int m = (a + b) / 2; if (tq * s_q[m] > cut_hi) a = m + 1; else b = m; }',
         '  for (int k = a + ((ic - a) % nc + nc) % nc; k < ns; k += nc) {',
         '    if (tq * s_q[k] <= cut_lo) break;',
         '    const float4 shi = s_pos[2*k], slo = s_pos[2*k+1];  // convert before subtracting: hi - hi is not exact in FP32',
         '    const REAL ' + ', '.join(f'{c.upper()} = ((REAL)phi.{c} - (REAL)shi.{c}) + ((REAL)plo.{c} - (REAL)slo.{c})' for c in 'xyz') + ';',
         '    const REAL q = s_exp[k], pq = p + q, al = p * q / pq, T = al * (X*X + Y*Y + Z*Z);',
         f'    REAL {", ".join(f"F{m}" for m in range(L + 1))};',
         f'    if (T < (REAL){T_MAX!r}f) {{',
         f'      const int i = convert_int(T * {int(1 / T_STEP)} + (REAL)0.5f); const REAL d = i * (REAL){T_STEP!r}f - T; __global const REAL *f = boys + i * {L + nk};',
         f'      F{L} = f[{L}] + d*(f[{L+1}] + d*(REAL)(1.0/2)*(f[{L+2}] + d*(REAL)(1.0/3)*(f[{L+3}] + d*(REAL)(1.0/4)*(f[{L+4}] + d*(REAL)(1.0/5)*f[{L+5}]))));']
    if L:
        c.append('      const REAL e = exp(-T), T2 = 2 * T;')
    for m in range(L, 0, -1):
        c.append(f'      F{m-1} = (T2 * F{m} + e) * (REAL)(1.0/{2*m-1});')
    c.append(f'    }} else {{ const REAL ti = 1 / T; F0 = (REAL){0.5 * pi ** 0.5!r} * sqrt(ti);')
    for m in range(L):
        c.append(f'      F{m+1} = (REAL)({2*m+1}*0.5) * ti * F{m};')
    c.append('    }')
    c.append(f'    REAL w = (REAL){2 * pi ** 2.5!r} / (p * q * sqrt(pq)); const REAL m2a = -2 * al;')
    for n in range(L + 1):
        c.append(f'    const REAL r{n}_0_0_0 = w * F{n};' + (' w *= m2a;' if n < L else ''))
    for deg in range(1, L + 1):  # R^n_(t+1) = X R^(n+1)_t + t R^(n+1)_(t-1)
        for tuv in cart_list(deg):
            ax = min((i for i in range(3) if tuv[i]), key=lambda i: tuv[i])
            lo = list(tuv); lo[ax] -= 1
            for n in range(L - deg + 1):
                e = f'{"XYZ"[ax]} * r{n+1}_{lo[0]}_{lo[1]}_{lo[2]}'
                if lo[ax]:
                    l2 = list(lo); l2[ax] -= 1
                    e += f' + {lo[ax]} * r{n+1}_{l2[0]}_{l2[1]}_{l2[2]}'
                c.append(f'    const REAL r{n}_{tuv[0]}_{tuv[1]}_{tuv[2]} = {e};')
    c.append(f'    __global const REAL *hs = s_h + k * {len(sl)};')
    for j, s in enumerate(sl):
        c.append(f'    const REAL h{j} = {"-" if sum(s) % 2 else ""}hs[{j}];')
    for i, t in enumerate(tl):
        c.append(f'    V{i} += ' + ' + '.join(f'h{j}*r0_{t[0]+s[0]}_{t[1]+s[1]}_{t[2]+s[2]}' for j, s in enumerate(sl)) + ';')
    c.append('  }')
    c.append(f'  __global double *o = out + ((size_t)ic * nt + it) * {len(tl)};')
    c += [f'  o[{i}] += sign * V{i};' for i in range(len(tl))]
    c.append('}')
    return '\n'.join(c)


class _Dist:
    '''Charge distributions of one Hermite order L, sorted by descending Schwarz bound.

    P (n,3), p (n,), h (n, nherm(L)); at: atoms the caller needs; qs / qt: bounds as source / as derivative target.'''
    def __init__(self, L, P, p, h, qt, **extra):
        self.L, self.P, self.p, self.h, self.extra = L, P, p, h, extra
        self.qs, self.qt = schwarz(L, p, h), qt
        self.pos = None  # split coordinates, made on first use

    def with_h(self, h):
        '''Source at the same centers with other coefficients.'''
        if self.pos is None:
            self.pos = np.stack(split_coords4(self.P), axis=1)
        x = _Dist(self.L, self.P, self.p, h, None)
        x.pos = self.pos
        return x


@lru_cache(None)
def _schwarz_matrix(L):
    idx, _ = hermite_index(L)
    df = lambda n: float(np.prod(np.arange(n - 1, 0, -2))) if n > 1 else 1.0
    m = np.zeros((len(idx), len(idx)))
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            s = [x + y for x, y in zip(a, b)]
            if all(x % 2 == 0 for x in s):
                n = sum(s) // 2
                m[i, j] = (-1.0) ** (n + sum(b)) * df(s[0]) * df(s[1]) * df(s[2]) / (2 * n + 1)
    return m


def schwarz(L, p, h, upper=False):
    '''sqrt((rho|rho)) of rho = sum h_tuv Lambda_tuv(p); upper: bound for any signs of h.'''
    idx, _ = hermite_index(L)
    m = _schwarz_matrix(L)
    if upper:
        m, h = abs(m), abs(h)
    hp = h * p[:, None] ** (0.5 * np.array([sum(a) for a in idx]))
    q2 = 2 * pi ** 2.5 / (p * p * np.sqrt(2 * p)) * np.einsum('ni,ni->n', hp.dot(m), hp)
    return np.sqrt(np.maximum(q2, 0.0))


def shift(L, h):
    '''Hermite coefficients of d/dP_x of the distribution: (3, n, nherm(L+1)).'''
    idx, _ = hermite_index(L)
    _, inv = hermite_index(L + 1)
    out = np.zeros((3, h.shape[0], nherm(L + 1)))
    for i, a in enumerate(idx):
        for x in range(3):
            b = list(a); b[x] += 1
            out[x, :, inv[tuple(b)]] = h[:, i]
    return out


def _sparse(rows, cols, vals, shape):
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape)


def prim_shells(mol):
    '''Primitive shells and sparse X (nprim_cart, nao): AO = X^T primitive Cartesians.'''
    atom, ls, exps, loc, rows, cols, vals = [], [], [], [0], [], [], []
    c2s = {l: np.eye((l + 1) * (l + 2) // 2) if mol.cart else cart2sph(l, normalized='sp') for l in np.unique(mol._bas[:, 1]).tolist()}
    ao = 0
    for ib in range(mol.nbas):
        l, T = mol.bas_angular(ib), c2s[mol.bas_angular(ib)]
        nc, nf = T.shape
        cc = np.asarray(mol._libcint_ctr_coeff(ib)) * SP_CART_FACTOR.get(l, 1.0)
        npr, nctr = cc.shape
        atom += [mol.bas_atom(ib)] * npr; ls += [l] * npr; exps.append(mol.bas_exp(ib))
        i, k = np.indices((npr * nc, nctr * nf))
        rows.append((loc[-1] + i).ravel()); cols.append((ao + k).ravel()); vals.append((cc[:, None, :, None] * T[None, :, None, :]).ravel())  # kron(cc, T)
        loc += [loc[-1] + nc * (n + 1) for n in range(npr)]
        ao += nctr * nf
    X = _sparse(rows, cols, vals, (loc[-1], ao))
    X.eliminate_zeros()
    return np.array(atom), np.array(ls), np.concatenate(exps), np.array(loc), X


def hermite_E(la, lb, a, b, AB):
    '''E_t^{ij} for i <= la, j <= lb, one axis; includes exp(-mu AB^2). dict[i,j] -> list over t.'''
    p = a + b
    PA, PB, o2p = -b / p * AB, a / p * AB, 0.5 / p
    E = {(0, 0): [np.exp(-a * b / p * AB * AB)]}

    def up(e, PX):
        n = len(e)
        out = []
        for t in range(n + 1):
            v = 0.0
            if t > 0: v = v + o2p * e[t - 1]
            if t < n: v = v + PX * e[t]
            if t + 1 < n: v = v + (t + 1) * e[t + 1]
            out.append(v)
        return out
    for i in range(la + 1):
        if i: E[i, 0] = up(E[i - 1, 0], PA)
        for j in range(1, lb + 1):
            E[i, j] = up(E[i, j - 1], PB)
    return E


def ao_pair_dists(mol, dm, cutoff=1e-13):
    '''AO primitive pairs contracted with dm, one _Dist per L = la+lb; extra: atoms ia, ib and ga (3,n,nherm(L+1)) = d/dA.'''
    atom, ls, exps, loc, X = prim_shells(mol)
    D = (X @ (X @ dm).T).T
    R = mol.atom_coords()
    absD = np.maximum.reduceat(np.maximum.reduceat(abs(D), loc[:-1], axis=0), loc[:-1], axis=1)
    i, j = np.tril_indices(ls.size)
    swap = ls[i] < ls[j]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    mu = exps[i] * exps[j] / (exps[i] + exps[j])
    keep = absD[i, j] * np.exp(-mu * ((R[atom[i]] - R[atom[j]]) ** 2).sum(1)) > cutoff
    i, j = i[keep], j[keep]
    parts = {}
    for la in range(ls.max() + 1):
        for lb in range(la + 1):
            m = (ls[i] == la) & (ls[j] == lb)
            if not m.any():
                continue
            ii, jj = i[m], j[m]
            a, b = exps[ii], exps[jj]
            A, B = R[atom[ii]], R[atom[jj]]
            fac = np.where(ii == jj, 1.0, 2.0)
            E = [hermite_E(la + 1, lb, a, b, A[:, x] - B[:, x]) for x in range(3)]
            dE = [{(k, n): [2 * a * e for e in E[x][k + 1, n]] for k in range(la + 1) for n in range(lb + 1)} for x in range(3)]
            for x in range(3):
                for (k, n), e in dE[x].items():
                    for t, v in enumerate(E[x][k - 1, n] if k else ()):
                        e[t] = e[t] - k * v
            _, inv = hermite_index(la + lb + 1)
            h = np.zeros((nherm(la + lb), ii.size))
            g = np.zeros((3, nherm(la + lb + 1), ii.size))
            for ka, ca in enumerate(cart_list(la)):
                for kb, cb in enumerate(cart_list(lb)):
                    d = D[loc[ii] + ka, loc[jj] + kb] * fac
                    e = [E[x][ca[x], cb[x]] for x in range(3)]
                    de = [dE[x][ca[x], cb[x]] for x in range(3)]
                    for out, f in ((h, e), (g[0], (de[0], e[1], e[2])), (g[1], (e[0], de[1], e[2])), (g[2], (e[0], e[1], de[2]))):
                        for t, ex in enumerate(f[0]):
                            dx = d * ex
                            for u, ey in enumerate(f[1]):
                                dxy = dx * ey
                                for v, ez in enumerate(f[2]):
                                    out[inv[t, u, v]] += dxy * ez
            P = (a[:, None] * A + b[:, None] * B) / (a + b)[:, None]
            parts.setdefault(la + lb, []).append((P, a + b, h.T, g.transpose(0, 2, 1), atom[ii], atom[jj]))
    out = []
    for L, ps in sorted(parts.items()):
        P, p, h = (np.concatenate([q[k] for q in ps]) for k in range(3))
        g = np.concatenate([q[3] for q in ps], axis=1)
        gp = shift(L, h)
        qt = np.max([schwarz(L + 1, p, y) for y in (*g, *gp)], axis=0)
        out.append(_Dist(L, P, p, h, qt, ga=g, gp=gp, ia=np.concatenate([q[4] for q in ps]), ib=np.concatenate([q[5] for q in ps])))
    return out


def aux_dists(auxmol, coef):
    '''Auxiliary density sum_P coef_P chi_P, one _Dist per l.'''
    atom, ls, exps, loc, X = prim_shells(auxmol)
    d = X.dot(coef)
    R = auxmol.atom_coords()
    out = []
    for l in range(ls.max() + 1):
        s = np.flatnonzero(ls == l)
        if not s.size:
            continue
        p = exps[s]
        E = hermite_E(l, 0, p, np.zeros_like(p), np.zeros_like(p))
        _, inv = hermite_index(l)
        h = np.zeros((s.size, nherm(l)))
        for k, c in enumerate(cart_list(l)):
            for t, ex in enumerate(E[c[0], 0]):
                for u, ey in enumerate(E[c[1], 0]):
                    for v, ez in enumerate(E[c[2], 0]):
                        h[:, inv[t, u, v]] += d[loc[s] + k] * ex * ey * ez
        gp = shift(l, h)
        out.append(_Dist(l, R[atom[s]], p, h, np.max([schwarz(l + 1, p, y) for y in gp], axis=0), gp=gp, ia=atom[s]))
    return out


def nuc_dist(mol, q=1e13, q_eff=1e2):
    '''Nuclei as point charges: s Gaussians of exponent q; bounds use q_eff (the self-repulsion of a point diverges).'''
    Z, n = mol.atom_charges().astype(float), mol.natm
    h = (Z * (q / pi)**1.5)[:, None]
    gp = shift(0, h)
    x = _Dist(0, mol.atom_coords(), np.full(n, q), h, None, gp=gp, ia=np.arange(n))
    pe, f = np.full(n, q_eff), (q_eff / q)**1.5
    x.qs, x.qt = schwarz(0, pe, h * f), schwarz(1, pe, gp[0] * f)
    return x


def _buffers(ctx, x, role, real):
    '''Device copies sorted by bound. role 's': source of order L; 't': target.'''
    import pyopencl as cl
    mk = lambda y: cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(y))
    if role not in x.extra:
        q = x.qs if role == 's' else x.qt
        o = np.argsort(-q, kind='stable')
        if x.pos is None:
            x.pos = np.stack(split_coords4(x.P), axis=1)
        x.extra[role] = o, mk(x.pos[o]), mk(q[o].astype(np.float32))
    o, pos, q = x.extra[role]
    key = role, real
    if key not in x.extra:
        x.extra[key] = [pos, mk(x.p[o].astype(real)), q] + ([mk(x.h[o].astype(real))] if role == 's' else [])
    return x.extra[key], o


def _program(ctx, Lt, Ls, real):
    import pyopencl as cl
    key = (id(ctx), Lt, Ls, real)
    if key not in _prg_cache:
        _prg_cache[key] = cl.Program(ctx, gen_kernel(Lt, Ls)).build(options=f'-DREAL={"float" if real == np.float32 else "double"}')
    kb = (id(ctx), Lt + Ls, real)
    if kb not in _boys_cache:
        _boys_cache[kb] = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(boys_table(Lt + Ls + 5), dtype=real))
    kk = key + (threading.get_ident(),)  # kernel objects hold their arguments: one per thread (SCF runs J beside XC)
    if kk not in _kernel_cache:
        _kernel_cache[kk] = cl.Kernel(_prg_cache[key], 'jpot')
    return _kernel_cache[kk], _boys_cache[kb]


def launch_potential(target, sources, cutoff=CUTOFF, fp64_cut=FP64_CUT, min_items=16384, deriv=1):
    '''Start the kernels of potential() and return a function that waits for the result. All sources add up in one device buffer.'''
    import pyopencl as cl
    from . import init_device
    ctx, queue = init_device(quiet=True)
    n, Lt = target.p.size, target.L + deriv
    nchunk = max(1, min(64, min_items // n))  # few targets: split the source loop to fill the GPU
    out, order = None, None
    for sign, src in sources:
        if Lt + src.L > MAX_L:
            raise NotImplementedError(f'J engine: Hermite order {Lt + src.L} > {MAX_L}')
        for real, hi, lo in ((np.float64, np.inf, fp64_cut), (np.float32, fp64_cut, cutoff)):
            if target.qt.max() * src.qs.max() <= lo:
                continue
            knl, boys = _program(ctx, Lt, src.L, real)
            (tb, order), (sb, _) = _buffers(ctx, target, 't', real), _buffers(ctx, src, 's', real)
            if out is None:
                out = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, nchunk * n * nherm(Lt) * 8)
                cl.enqueue_fill_buffer(queue, out, np.float64(0), 0, out.size)
            knl(queue, (-(-n // 64) * 64, nchunk), (64, 1), *tb, np.int32(n), *sb, np.int32(src.p.size), boys, np.float32(hi), np.float32(lo), np.float64(sign), out)
    queue.flush()

    def result():
        V = np.zeros((n, nherm(Lt)))
        if out is not None:
            host = np.empty((nchunk,) + V.shape)
            cl.enqueue_copy(queue, host, out)
            V[order] = host.sum(axis=0) if nchunk > 1 else host[0]
        return V
    return result


def potential(*args, **kwargs):
    '''V (n, nherm(target.L+deriv)) of the listed (sign, _Dist) sources at the target centers.'''
    return launch_potential(*args, **kwargs)()


def max_order(mol, auxmol):
    '''Largest Lt + Ls needed by df_j_force.'''
    l, k = mol._bas[:, 1].max(), auxmol._bas[:, 1].max()
    return 1 + k + max(2 * l, k)


def use_gpu(mol, auxmol):
    '''Is the GPU faster than the screened CPU code, and the angular momentum supported?'''
    return mol.nao**2 * auxmol.nao > 2e6 and max_order(mol, auxmol) <= MAX_L


def use_direct_j(mol, auxmol):
    '''Is DirectJ faster than stored int3c2e (DF.build_j_only) for a whole SCF? See doc/reports/2026-12-23-box-gemm-review.md, section 12.'''
    return mol.nao**2 * auxmol.nao > DIRECT_J_MIN and max_order(mol, auxmol) <= MAX_L


def df_j_force(mol, auxmol, dm, coef, aux_response=True, cutoff=CUTOFF, fp64_cut=FP64_CUT, nuc=False):
    '''dE_J/dR (natm,3) at fixed dm and fitted coefficients coef = (P|Q)^-1 (Q|ij) D_ij; nuc: plus d Tr(D V_nuc)/dR.'''
    pairs, aux = ao_pair_dists(mol, np.asarray(dm)), aux_dists(auxmol, coef)
    nuclei = [nuc_dist(mol)] if nuc else []
    de = np.zeros((mol.natm, 3))

    def add(ia, f):
        for x in range(3):
            de[:, x] += np.bincount(ia, weights=f[x], minlength=mol.natm)
    # launch everything first, so the GPU works while the host contracts
    on_pairs = [launch_potential(t, [(1, s) for s in aux] + [(-1, s) for s in nuclei], cutoff, fp64_cut) for t in pairs]
    on_aux = [launch_potential(t, [(1, s) for s in pairs] + [(-1, s) for s in aux], cutoff, fp64_cut) for t in aux] if aux_response else []
    on_nuc = [launch_potential(t, [(-1, s) for s in pairs], cutoff, fp64_cut) for t in nuclei]
    for t, res in zip(pairs, on_pairs):
        V = res()
        fa, fp = (np.einsum('xni,ni->xn', t.extra[k], V) for k in ('ga', 'gp'))
        add(t.extra['ia'], fa)
        add(t.extra['ib'], fp - fa)
    for t, res in zip((aux if aux_response else []) + nuclei, on_aux + on_nuc):
        add(t.extra['ia'], np.einsum('xni,ni->xn', t.extra['gp'], res()))
    return de


class DirectJ:
    '''Density-fitted Coulomb matrix without stored three-center integrals, one object per geometry.

    X: AO = X^T primitive Cartesians. Per Hermite order, a sparse S maps primitive density elements to Hermite coefficients:
        h = S vec(X D X^T),   rho_P = (P|h),   c = (P|Q)^-1 rho,   J = X^T unvec(S^T V[c]) X (symmetrized)
    J is linear in D, so only the change of D since the last call is computed; it is small and mostly FP32.
    '''
    CUTOFF, FP64_CUT = 1e-10, 1e-4  # bounds include max|D| resp. max|c|, see potential()
    MAX_INCREMENTS = 20

    def __init__(self, mol, auxmol, metric, kind):
        self.mol, self.auxmol = mol, auxmol
        self.pairs, self.X = self._pair_maps()  # X sparse
        self.aux, self.Xaux = self._aux_maps()
        self.metric, self.kind = metric, kind  # DF._factor_metric()
        self.dm = None

    def _pair_maps(self, cutoff=1e-13):
        mol = self.mol
        atom, ls, exps, loc, X = prim_shells(mol)
        R, N = mol.atom_coords(), X.shape[0]
        w = np.maximum.reduceat(abs(X).max(axis=1).toarray().ravel(), loc[:-1])
        i, j = np.tril_indices(ls.size)
        swap = ls[i] < ls[j]
        i, j = np.where(swap, j, i), np.where(swap, i, j)
        mu = exps[i] * exps[j] / (exps[i] + exps[j])
        keep = w[i] * w[j] * np.exp(-mu * ((R[atom[i]] - R[atom[j]]) ** 2).sum(1)) > cutoff
        i, j = i[keep], j[keep]
        order = np.argsort(ls[i] + ls[j], kind='stable')
        i, j = i[order], j[order]
        out = []
        for L in np.unique(ls[i] + ls[j]):
            mL = ls[i] + ls[j] == L
            iL, jL = i[mL], j[mL]
            nh, rows, cols, vals = nherm(L), [], [], []
            _, inv = hermite_index(L)
            for la in range((L + 1) // 2, min(L, ls.max()) + 1):
                lb, k = L - la, np.flatnonzero(ls[iL] == la)
                if not k.size:
                    continue
                ii, jj = iL[k], jL[k]
                A, B = R[atom[ii]], R[atom[jj]]
                E = [hermite_E(la, lb, exps[ii], exps[jj], A[:, x] - B[:, x]) for x in range(3)]
                fac = np.where(ii == jj, 1.0, 2.0)
                for ka, ca in enumerate(cart_list(la)):
                    for kb, cb in enumerate(cart_list(lb)):
                        col = (loc[ii] + ka) * N + loc[jj] + kb
                        for t, ex in enumerate(E[0][ca[0], cb[0]]):
                            for u, ey in enumerate(E[1][ca[1], cb[1]]):
                                for v, ez in enumerate(E[2][ca[2], cb[2]]):
                                    rows.append(k * nh + inv[t, u, v]); cols.append(col); vals.append(fac * ex * ey * ez)
            S = _sparse(rows, cols, vals, (iL.size * nh, N * N))
            a, b = exps[iL], exps[jL]
            P = (a[:, None] * R[atom[iL]] + b[:, None] * R[atom[jL]]) / (a + b)[:, None]
            ww = np.repeat(w, np.diff(loc))
            bound = schwarz(L, a + b, (abs(S) @ np.outer(ww, ww).ravel()).reshape(-1, nh), upper=True)
            out.append((_Dist(L, P, a + b, np.zeros((iL.size, nh)), bound), S))
        return out, X

    def _aux_maps(self):
        atom, ls, exps, loc, X = prim_shells(self.auxmol)
        R, out = self.auxmol.atom_coords(), []
        ax = abs(X).max(axis=1).toarray().ravel()
        for l in np.unique(ls):
            s = np.flatnonzero(ls == l)
            p, nh, k = exps[s], nherm(l), np.arange(s.size)
            E = hermite_E(l, 0, p, np.zeros_like(p), np.zeros_like(p))
            _, inv = hermite_index(l)
            rows, cols, vals = [], [], []
            for m, c in enumerate(cart_list(l)):
                for t, ex in enumerate(E[c[0], 0]):
                    for u, ey in enumerate(E[c[1], 0]):
                        for v, ez in enumerate(E[c[2], 0]):
                            rows.append(k * nh + inv[t, u, v]); cols.append(loc[s] + m); vals.append(ex * ey * ez)
            S = _sparse(rows, cols, vals, (s.size * nh, X.shape[0]))
            out.append((_Dist(l, R[atom[s]], p, np.zeros((s.size, nh)), schwarz(l, p, (abs(S) @ ax).reshape(-1, nh), upper=True)), S))
        return out, X

    def _apply(self, targets, sources, x):
        '''sum over orders of S_target^T V[S_source x].'''
        src = []
        for d, S in sources:
            h = (S @ x).reshape(-1, nherm(d.L))
            if h.any():
                src.append((1, d.with_h(h)))
        jobs = [(S, launch_potential(d, src, self.CUTOFF, self.FP64_CUT, deriv=0)) for d, S in targets] if src else []
        return sum(S.T @ res().ravel() for S, res in jobs)

    def _fit(self, dm):
        rho = self.Xaux.T @ (self._apply(self.aux, self.pairs, (self.X @ (self.X @ dm).T).ravel()) + np.zeros(self.Xaux.shape[0]))
        return solve_metric(self.metric, self.kind, rho)

    def _j(self, c):
        N = self.X.shape[0]
        M = (self._apply(self.pairs, self.aux, self.Xaux @ c) + np.zeros(N * N)).reshape(N, N)
        J = self.X.T @ (self.X.T @ M).T
        return (J + J.T) * .5

    def _update(self, dm):
        dm = (dm + dm.T) * .5
        if self.dm is None or self.n >= self.MAX_INCREMENTS:
            self.dm, self.c, self.J, self.n = np.zeros_like(dm), 0., 0., 0
            self._jc = 0.
        if np.array_equal(dm, self.dm):
            return
        self.c = self.c + self._fit(dm - self.dm)
        self.dm = dm
        self.n += 1

    def fit(self, dm):
        '''Fitting coefficients (P|Q)^-1 (Q|ij) D_ij.'''
        self._update(np.asarray(dm))
        return self.c

    def get_j(self, dm):
        dm = np.asarray(dm)
        if np.iscomplexobj(dm):
            raise NotImplementedError('DirectJ: complex density matrices')
        if dm.ndim == 3:
            return np.array([self.get_j(d) for d in dm])
        self._update(dm)
        dc = self.c - self._jc
        if np.any(dc):
            self.J, self._jc = self.J + self._j(dc), self.c
        return self.J.copy()
