'''Orbitals of the next Fock matrix from the last ones without diagonalization, for scanners (mf.orbital_update).

With C the last orthonormal orbitals and A = C^T F C, the occupied space of F is C_o + C_v X with
    A_vo + A_vv X - X A_oo - X A_ov X = 0,
solved by iteration with the orbital energies as preconditioner. The result is the space of a full diagonalization to TOL, not an approximation.
Occupied orbitals are canonical. The empty ones span the right space but are not eigenvectors, and their energies are the diagonal of the first Fock
matrix of the geometry, unless canonicalize() is called (mf.orbital_update = 1; not with 2, for MD and relaxation). A full diagonalization is done if the iteration does not converge or the gap closes.
'''
import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger

TOL = 1e-9       # largest change of X in the last iteration
MAX_ITER = 30
MAX_X = .4       # larger rotations: diagonalization
MIN_GAP = 1e-2


def rotate(F, C, e, no, first):
    '''(energies, orbitals) of F from orthonormal orbitals C with energies e, or the reason (str) why not. first: C is not from the last Fock matrix, compute the diagonal of A.'''
    Co, Cv, dot = np.asarray(C[:, :no], order='C'), np.asarray(C[:, no:], order='C'), lib.dot
    FCo = dot(F, Co)
    ev = np.einsum('pi,pi->i', Cv, dot(F, Cv)) if first else e[no:]
    oo, vo = dot(Co.T, FCo), dot(Cv.T, FCo)
    eo = oo.diagonal().copy()
    if ev.min() - eo.max() < MIN_GAP:
        return 'gap'
    D = 1 / (ev[:, None] - eo)
    oo[np.diag_indices(no)] = 0
    X, err = -vo * D, np.inf
    for _ in range(MAX_ITER):
        R = vo + dot(Cv.T, dot(F, dot(Cv, X))) - ev[:, None] * X - dot(X, oo + dot(vo.T, X))
        Y = -R * D
        last, err, X = err, abs(Y - X).max(), Y
        if not (err < last and abs(X).max() < MAX_X):  # also nan
            return 'rotation %.2g' % abs(X).max()
        if err < TOL:
            break
    else:
        return 'no convergence, error %.1g' % err
    w, u = np.linalg.eigh(dot(X.T, X))  # orthonormalization: (1 + X^T X)^-1/2 of the occupied, 1 + X f(X^T X) X^T of the empty ones
    f = -1 / (np.sqrt(1 + w) * (1 + np.sqrt(1 + w)))  # ((1 + w)^-1/2 - 1) / w
    Lo = dot(Co + dot(Cv, X), (u * (1 + w)**-.5) @ u.T)
    V = Cv - dot(Co, X.T)
    V += dot(dot(dot(V, X), (u * f) @ u.T), X.T)
    eo, u = np.linalg.eigh(dot(Lo.T, dot(F, Lo)))
    if ev.min() - eo[-1] < MIN_GAP:
        return 'gap'
    if first:
        k = np.argsort(ev, kind='stable')
        ev, V = ev[k], V[:, k]
    return np.append(eo, ev), np.hstack([dot(Lo, u), V])


class OrbitalUpdate:
    def __init__(self):
        self.orb = None    # per spin: energies, orbitals, number of occupied ones
        self.counts = [0, 0]  # updates, diagonalizations

    def start(self, mf, sh_old, sih_new):
        '''Orbitals of the last geometry, orthonormal for the new overlap: S_new^-1/2 S_old^1/2 C.
        Nothing to start from if occupations are not those of the lowest orbitals or not integer.'''
        self.orb, self.first, self.rotated = None, True, False
        if mf.mo_coeff is None or sh_old is None or np.iscomplexobj(mf.mo_coeff):
            return
        c, e, f = (np.asarray(x) for x in (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
        uhf = c.ndim == 3
        full = 1 if uhf else 2
        orb = []
        for c, e, f in zip(c, e, f) if uhf else ((c, e, f),):
            no = np.count_nonzero(f)
            if c.shape != sih_new.shape or not 0 < no < f.size or not (f[:no] == full).all():
                return
            orb.append((e, lib.dot(sih_new, lib.dot(sh_old, np.asarray(c, order='C'))), no))
        self.orb = orb

    def eig(self, mf, diagonalize, h, s, x):
        '''Replaces mf.eig; diagonalize: the original one.'''
        h = np.asarray(h)
        self.F = h
        if self.orb is None or (x is not None and x.shape != s.shape) or h.dtype != float:
            self.orb = None
            self.counts[1] += 1
            return diagonalize(h, s, x=x)
        r = [rotate(F, c, e, no, self.first) for F, (e, c, no) in zip(h if h.ndim == 3 else h[None], self.orb)]
        bad = [y for y in r if isinstance(y, str)]
        if bad:
            logger.info(mf, 'Orbital update: diagonalization, %s', bad[0])
            self.counts[1] += 1
            e, c = diagonalize(h, s, x=x)
            r = list(zip(e, c)) if h.ndim == 3 else [(e, c)]
        else:
            self.counts[0] += 1
        self.orb, self.first, self.rotated = [(*y, o[2]) for y, o in zip(r, self.orb)], False, not bad
        return (np.array([y[0] for y in r]), np.array([y[1] for y in r])) if h.ndim == 3 else r[0]

    def canonicalize(self, mf):
        '''Empty orbitals and energies of mf become eigenvectors of the last Fock matrix.'''
        if self.orb is None or not self.rotated:
            return
        out = []
        for F, (e, c, no) in zip(self.F if self.F.ndim == 3 else self.F[None], self.orb):
            V = np.asarray(c[:, no:], order='C')
            ev, u = scipy.linalg.eigh(lib.dot(V.T, lib.dot(F, V)), overwrite_a=True, check_finite=False)
            out.append((np.append(e[:no], ev), np.hstack([c[:, :no], lib.dot(V, np.asarray(u, order='C'))])))
        mf.mo_energy, mf.mo_coeff = out[0] if self.F.ndim == 2 else (np.array([y[0] for y in out]), np.array([y[1] for y in out]))
