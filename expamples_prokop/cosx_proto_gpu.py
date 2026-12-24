"""Prototype: G_m(g) = sum_n A_mn(g) F_n(g), A_mn(g) = int m n v(|r-r_g|), v = f0/r + f1 erf(w r)/r. One work item per grid point, no races, no reduction.
Obara-Saika in the primitive loop -> contracted (e|0) -> horizontal recursion once per contracted shell pair."""
from math import pi
import numpy as np, pyopencl as cl
from pyscf.OpenCL.j_engine import boys_table, cart_list, T_MAX, T_STEP
from pyscf.OpenCL.box_gemm import split_coords4

FMAX = '''
__kernel void fmax_tile(__global const float *F, __global const int *loc, __global const int *nc, __global float *Fm, int ng, int nt) {
    const int s = get_global_id(0), t = get_global_id(1); float m = 0; const int nset = NSET, ncart = NCART;
    for (int n = 0; n < nset; n++) for (int c = 0; c < nc[s]; c++) { __global const float *f = F + (size_t)(loc[s] + c + n * ncart) * ng + t * 64; for (int i = 0; i < 64; i++) m = fmax(m, fabs(f[i])); }
    Fm[s * nt + t] = m;
}
'''

def name(a): return 'e_%d%d%d' % tuple(a)

def gen(la, lb, nop, ns=1):
    L = la + lb; na, nb = len(cart_list(la)), len(cart_list(lb)); c = []; w = c.append
    w(f'''__kernel __attribute__((reqd_work_group_size(64,1,1))) void cosx_{la}{lb}(__global const float4 *gr, __global const float4 *pr, __global const float4 *ab, __global const int *pq, __global const float *qb, __global const float *Fm,
    __global const float *F, __global float *G, __global const float *boys, int ng, int nt, int nc, int k0, int k1, float cut, float f0, float f1, float w2) {{
  const int g = get_global_id(0), t = get_group_id(0);
  const float4 chi = gr[2*g], clo = gr[2*g+1]; int acur = -1;
  float {", ".join(f"ga{i}_{n}=0, fa{i}_{n}=0" for i in range(na) for n in range(ns))};
  for (int k = k0; k < k1; k++) {{
    __global const int *s = pq + 6*k;  // prim0, prim1, ao a, ao b, shell a, shell b
    if (qb[k] * fmax(Fm[s[4]*nt+t], Fm[s[5]*nt+t]) < cut) continue;
    if (s[2] != acur) {{
      if (acur >= 0) {{ {" ".join(f"G[(size_t)(acur+{i}+{n}*nc)*ng+g] += ga{i}_{n};" for i in range(na) for n in range(ns))} }}
      acur = s[2]; {" ".join(f"ga{i}_{n} = 0; fa{i}_{n} = F[(size_t)(acur+{i}+{n}*nc)*ng+g];" for i in range(na) for n in range(ns))}
    }}''')
    es = [a for l in range(la, L + 1) for a in cart_list(l)]
    w('    float ' + ', '.join(name(a) + '=0' for a in es) + ';')
    w(f'''    for (int ip = s[0]; ip < s[1]; ip++) {{
      const float4 P = pr[3*ip], Pl = pr[3*ip+1], A = pr[3*ip+2];  // P,p | P lo,coef | P-A, 1/2p
      const float x = (P.x-chi.x)+(Pl.x-clo.x), y = (P.y-chi.y)+(Pl.y-clo.y), z = (P.z-chi.z)+(Pl.z-clo.z), T0 = P.w*(x*x+y*y+z*z), h = A.w;
      float {", ".join(f"r000_{m}=0" for m in range(L+1))};
      for (int op = 0; op < {nop}; op++) {{
        const float s2 = op ? w2/(w2+P.w) : 1, T = T0*s2; float u = Pl.w*(op ? f1 : f0)*(op ? sqrt(s2) : 1.0f);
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
    w('      ' + ' '.join(f'{name(a)} += {v(a,0)};' for a in es) + '\n    }')
    if lb: w('    const float4 R = ab[k];')
    h = {(tuple(a), (0, 0, 0)): name(a) for a in es}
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
    w('  }')
    w(f'  if (acur >= 0) {{ {" ".join(f"G[(size_t)(acur+{i}+{n}*nc)*ng+g] += ga{i}_{n};" for i in range(na) for n in range(ns))} }}\n}}')
    return '\n'.join(c)


def pairs(mol, sh, cutoff=1e-9):
    R = mol.atom_coords(); out = {}
    for i, (ia, la, l0, ea, ca) in enumerate(sh):
        for j, (ib, lb, m0, eb, cb) in enumerate(sh[:i+1]):
            if la < lb: a, b = (ib, lb, m0, eb, cb, j), (ia, la, l0, ea, ca, i)
            else: a, b = (ia, la, l0, ea, ca, i), (ib, lb, m0, eb, cb, j)
            x, y = (v.ravel() for v in np.meshgrid(a[3], b[3], indexing='ij')); c = np.outer(a[4], b[4]).ravel()
            p = x + y; A, B = R[a[0]], R[b[0]]; q = c*np.exp(-x*y/p*((A-B)**2).sum())*2*pi/p*(.5 if i == j else 1)
            k = abs(q) > cutoff
            if not k.any(): continue
            P = ((x[:, None]*A+y[:, None]*B)/p[:, None])[k]
            out.setdefault((a[1], b[1]), []).append((a[2], b[2], a[5], b[5], A-B, P, p[k], q[k], P-A, abs(q[k]).sum()))
    return out


class Cosx:
    def __init__(s, mol, coords, sh, ops, cut=1e-7, queue=None, ns=1):
        ctx = queue.context; s.q, s.ctx = queue, ctx; mf = cl.mem_flags; ro = lambda x: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x))
        ops = sorted(ops, key=lambda x: x[1]); ops = [(0., 0.)] + ops if ops[0][1] else ops
        s.f = np.float32(ops[0][0]), np.float32(ops[-1][0]), np.float32(ops[-1][1]**2); nop = len(ops); s.cut = np.float32(cut)
        s.ng = len(coords); assert s.ng % 64 == 0; s.nt = s.ng // 64; s.gr = ro(np.stack(split_coords4(coords), 1)); s.ncart = sh[-1][2] + (sh[-1][1]+1)*(sh[-1][1]+2)//2
        s.loc, s.nc, s.nsh = ro(np.array([x[2] for x in sh], np.int32)), ro(np.array([(x[1]+1)*(x[1]+2)//2 for x in sh], np.int32)), len(sh)
        pr = pairs(mol, sh); s.cls = []
        src = FMAX + '\n'.join(gen(*k, nop, ns) for k in pr); prg = cl.Program(ctx, src).build(options=f'-cl-mad-enable -DNSET={ns} -DNCART={s.ncart}'); s.kf = cl.Kernel(prg, 'fmax_tile'); s.npair = 0
        for (la, lb), v in pr.items():
            v.sort(key=lambda x: (x[0], x[1])); n = np.cumsum([0]+[len(x[6]) for x in v]); L = la+lb; s.npair += n[-1]
            hi, lo = split_coords4(np.concatenate([x[5] for x in v])); hi[:, 3] = np.concatenate([x[6] for x in v]); lo[:, 3] = np.concatenate([x[7] for x in v])
            pa = np.zeros_like(hi); pa[:, :3] = np.concatenate([x[8] for x in v]); pa[:, 3] = .5/np.concatenate([x[6] for x in v])
            R = np.zeros((len(v), 4), np.float32); R[:, :3] = [x[4] for x in v]
            pq = np.array([(n[i], n[i+1], x[0], x[1], x[2], x[3]) for i, x in enumerate(v)], np.int32)
            s.cls.append((la, lb, cl.Kernel(prg, f'cosx_{la}{lb}'), len(v), n, ro(np.stack([hi, lo, pa], 1)), ro(R), ro(pq), ro(np.array([x[9] for x in v], np.float32)), ro(boys_table(L+5).astype(np.float32))))
        s.bF, s.bG, s.bm = (cl.Buffer(ctx, mf.READ_WRITE, 4*n) for n in (ns*s.ncart*s.ng, ns*s.ncart*s.ng, s.nsh*s.nt)); s.ns = ns; s.ev = {}
    def run(s, F):
        '''F (ncart, ng) FP32 -> G (ncart, ng)'''
        cl.enqueue_copy(s.q, s.bF, np.ascontiguousarray(F, np.float32)); s.launch()
        G = np.empty((s.ns*s.ncart, s.ng), np.float32); cl.enqueue_copy(s.q, G, s.bG); return G
    def launch(s):
        '''bF -> bG on the device'''
        i32 = np.int32; cl.enqueue_fill_buffer(s.q, s.bG, np.float32(0), 0, s.bG.size); s.ev = {}
        s.kf(s.q, (s.nsh, s.nt), None, s.bF, s.loc, s.nc, s.bm, i32(s.ng), i32(s.nt))
        for la, lb, k, n, off, pr, R, pq, qb, by in s.cls:
            s.ev[la, lb] = k(s.q, (s.ng,), (64,), s.gr, pr, R, pq, qb, s.bm, s.bF, s.bG, by, i32(s.ng), i32(s.nt), i32(s.ncart), i32(0), i32(n), s.cut, *s.f)
