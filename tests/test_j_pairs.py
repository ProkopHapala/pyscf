'''Hermite pairs and Schwarz bounds of the GPU Coulomb engine in C (lib/smalldft/j_pairs.c) against the numpy reference.'''
import os
from math import pi
import numpy as np
import pytest
from pyscf import gto
from pyscf.OpenCL import j_engine as J
from pyscf.OpenCL.j_engine import _Dist, _schwarz_matrix, cart_list, hermite_E, hermite_index, nherm, prim_shells, shift

BENZENE = os.path.join(os.path.dirname(__file__), '..', 'data', 'xyz', 'benzene.xyz')
H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'


def ref_schwarz(L, p, h, upper=False):
    '''sqrt((rho|rho)) of rho = sum h_tuv Lambda_tuv(p); upper: bound for any signs of h.'''
    idx, _ = hermite_index(L)
    m = _schwarz_matrix(L)
    if upper:
        m, h = abs(m), abs(h)
    hp = h * p[:, None] ** (0.5 * np.array([sum(a) for a in idx]))
    q2 = 2 * pi ** 2.5 / (p * p * np.sqrt(2 * p)) * np.einsum('ni,ni->n', hp.dot(m), hp)
    return np.sqrt(np.maximum(q2, 0.0))


def ref_pairs(mol, dm, cutoff=1e-13):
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
        qt = np.max([ref_schwarz(L + 1, p, y) for y in (*g, *gp)], axis=0)
        out.append(_Dist(L, P, p, h, qt, ga=g, gp=gp, ia=np.concatenate([q[4] for q in ps]), ib=np.concatenate([q[5] for q in ps])))
    return out


@pytest.mark.parametrize('atom,basis,cart', ((BENZENE, 'def2-svp', False), (H2O, 'def2-tzvpd', False), (H2O, 'cc-pvqz', True), ('H 0 0 0; Cl 0 0 25', 'def2-svp', False), ('Ne 0 0 0', 'sto-3g', False)))
def test_pairs(atom, basis, cart):
    mol = gto.M(atom=atom, basis=basis, cart=cart, spin=None, verbose=0)
    c = np.random.default_rng(0).normal(size=(mol.nao, 5))
    dm = c @ c.T
    new, ref = J.ao_pair_dists(mol, dm), ref_pairs(mol, dm)
    assert [d.L for d in new] == [d.L for d in ref]
    for a, b in zip(new, ref):
        for x, y in ((a.P, b.P), (a.p, b.p), (a.h, b.h), (a.qt, b.qt), (a.extra['ga'], b.extra['ga']), (a.extra['gp'], b.extra['gp']), (a.extra['ia'], b.extra['ia']), (a.extra['ib'], b.extra['ib'])):
            assert x.shape == y.shape and abs(x - y).max() <= 1e-12 * max(1, abs(y).max())


@pytest.mark.parametrize('L', range(9))
@pytest.mark.parametrize('n', (0, 1, 700))
def test_schwarz(L, n):
    rng = np.random.default_rng(L)
    p, h = 10**rng.uniform(-1.5, 4, n), rng.normal(size=(n, nherm(L)))
    for upper in (False, True):
        a, b = J.schwarz(L, p, h, upper), ref_schwarz(L, p, h, upper)
        assert a.shape == b.shape and (abs(a**2 - b**2) <= 1e-12 * ref_schwarz(L, p, h, True)**2).all()  # q^2 is a sum with cancellation
