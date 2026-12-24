'''XC (and VV10) on two grids: every SCF cycle uses a coarse grid, the fine grid enters as a correction that is expanded around one density D*,

  E(D) = E_c(D) + (E_f - E_c)(D*) + tr (V_f - V_c)(D*) (D - D*),   V(D) = V_c(D) + (V_f - V_c)(D*)

V is the derivative of E, so the SCF stays variational; the error is second order in D - D*. D* is the first density close to convergence.
Until then energies are those of the coarse grid: a single get_veff() of an arbitrary density is not corrected. Forces use the fine grid.
Set up with apply_gpu_profile(mf, ..., xc_coarse_level=0). Notes: doc/reports/2026-12-24-two-grid-XC.md
'''
import numpy as np

SWITCH = 1e-2  # max |dD| between cycles below which the correction is computed
MOVE = 1e-2    # computed again if D moves by this much from D*
IDEM = 1e-3    # max |DSD - D| of a first density that is good enough (previous geometry in MD, not the atomic guess)


class TwoGridXC:
    '''Stands for the XCGridPlan ``fine``; everything but the SCF potential goes to it.'''
    def __init__(self, fine, coarse, S):
        self.fine, self.coarse, self.S = fine, coarse, S
        self.last = self.corr = None
        self.n_fine = 0

    def __getattr__(self, k):
        if k == 'fine':
            raise AttributeError(k)
        return getattr(self.fine, k)

    def _get(self, method, dm, profile):
        if profile:  # stage timing of the fine grid
            return getattr(self.fine, method)(dm, profile=True)
        dm = np.array(dm)
        n, e, v = getattr(self.coarse, method)(dm)
        step = abs(dm - self.last).max() if self.last is not None and self.last.shape == dm.shape else np.inf
        good = step < SWITCH
        if step > .1 * abs(dm).max():  # another SCF
            self.corr = None
            D = dm if dm.ndim == 3 else dm * .5
            good = abs(D @ self.S @ D - D).max() < IDEM if self.last is None else False
        if good and (self.corr is None or abs(dm - self.corr[0]).max() > MOVE):
            n1, e1, v1 = getattr(self.fine, method)(dm)
            self.corr = dm, n1 - n, e1 - e, v1 - v
            self.n_fine += 1
        self.last = dm
        if self.corr is not None:
            D, dn, de, dv = self.corr
            n, e, v = n + dn, e + de + np.vdot(dv, dm - D), v + dv
        return n, e, v

    def nr_rks_hermite_onthefly(self, dm, profile=False):
        return self._get('nr_rks_hermite_onthefly', dm, profile)

    def nr_uks_hermite_onthefly(self, dm, profile=False):
        return self._get('nr_uks_hermite_onthefly', dm, profile)


def coarse_grids(grids, level):
    '''Grid of the same kind at another level.'''
    from .box_gemm import build_grids_gpu, can_build_grids_gpu
    g = grids.copy().reset()
    g.level, g.atom_grid = level, {}
    return build_grids_gpu(g) or g if can_build_grids_gpu(g) else g.build()
