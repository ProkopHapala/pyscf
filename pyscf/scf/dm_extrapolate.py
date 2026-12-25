'''Initial density for the next geometry (MD, optimization) from the converged densities of previous ones.

The new overlap matrix is fitted as a combination of previous ones, S ~ sum_k c_k S_k with sum_k c_k = 1, and the same weights are
applied to the Loewdin-orthogonalized densities S_k^1/2 D_k S_k^1/2, followed by McWeeny purification. No constant time step is needed.
'''
import numpy as np
from pyscf import lib
from pyscf.lib import logger


def dot(a, b, *more):
    '''Threaded matrix product; a or b may be a stack of matrices (spins).'''
    if a.ndim == 3 or b.ndim == 3:
        c = np.array([lib.dot(x, y) for x, y in zip(np.broadcast_to(a, b.shape), b)] if b.ndim == 3 else [lib.dot(x, b) for x in a])
    else:
        c = lib.dot(a, b)
    return dot(c, *more) if more else c


class DMExtrapolator:
    def __init__(self, nmax=6, reg=1e-4, max_idem_err=0.05):
        self.nmax, self.reg, self.max_idem_err = nmax, reg, max_idem_err
        self.hist = []  # (S, S^1/2 D S^1/2 / occupation)
        self.weights = None

    def guess(self, s, log=None):
        '''Density for overlap s, None without history. Call before every SCF; push() refers to this s.'''
        w, u = np.linalg.eigh(s)
        self._s, self._sh, self._sih, self._wu = s, dot(u * w**.5, u.T), dot(u * w**-.5, u.T), (w, u)
        if self.hist and self.hist[-1][0].shape != s.shape:
            self.hist = []
        if not self.hist:
            return None
        s1, p1 = self.hist[-1]
        c, p, err = np.ones(1), p1, 0.
        if len(self.hist) > 1:
            A = np.array([(h[0] - s1).ravel() for h in self.hist[:-1]])
            G = A.dot(A.T)
            c = np.linalg.solve(G + (self.reg**2 * np.trace(G) or 1.) * np.eye(len(A)), A.dot((s - s1).ravel()))  # G = 0: all geometries equal, c = 0
            c = np.append(c, 1 - c.sum())
            p = sum(ck * h[1] for ck, h in zip(c, self.hist))
            err = np.linalg.norm(dot(p, p) - p)
            if err > self.max_idem_err:  # geometry jump or fractional occupations: extrapolation is meaningless
                c, p = np.ones(1), p1
            else:
                for _ in range(2):
                    p2 = dot(p, p)
                    p = 3 * p2 - 2 * dot(p2, p)
        self.weights = c
        if log is not None:
            logger.info(log, 'initial density from %d previous geometries, idempotency error %.1e%s', len(c), err, '' if err <= self.max_idem_err else ' too large, using only the last one')
        return dot(self._sih, p, self._sih) * (2 if p.ndim == 2 else 1)

    def push(self, dm):
        '''Store the converged density of the geometry last given to guess().'''
        self.push_lowdin(dot(self._sh, np.asarray(dm), self._sh))

    def push_lowdin(self, p):
        '''The same for S^1/2 D S^1/2.'''
        self.hist.append((self._s, p / (2 if p.ndim == 2 else 1)))
        self.hist = self.hist[-self.nmax:]
