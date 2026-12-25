/* Hermite expansion of AO primitive pairs for the GPU Coulomb engine (pyscf/OpenCL/j_engine.py). Checked against the numpy reference in tests/test_j_pairs.py. */
#include <math.h>
#define LM 8          /* angular momenta below LM */
#define HM (2*LM + 1)

/* index of (t,u,v) in j_engine.hermite_index */
static inline int hidx(int t, int u, int v) { const int n = t + u + v, k = n - t; return n*(n+1)*(n+2)/6 + k*(k+1)/2 + v; }

/* out[i] = sqrt((rho|rho)) of rho = sum_k h[i,k] Lambda_k(p[i]); m = j_engine._schwarz_matrix, deg[k] = t+u+v; upper: h >= 0 is taken as |h| */
void J_schwarz(long n, int nh, const double *m, const int *deg, const double *p, const double *h, int upper, double *out)
{
#pragma omp parallel for schedule(static) if (n > 500)
    for (long i = 0; i < n; i++) {
        double pw[2*HM], x[nh], q = 0;
        const double sp = sqrt(p[i]); pw[0] = 1; for (int d = 1; d <= deg[nh-1]; d++) pw[d] = pw[d-1] * sp;
        for (int k = 0; k < nh; k++) { const double v = h[i*nh+k]; x[k] = (upper ? fabs(v) : v) * pw[deg[k]]; }
        for (int k = 0; k < nh; k++) { double s = 0; for (int l = 0; l < nh; l++) s += m[k*nh+l] * x[l]; q += s * x[k]; }
        q *= 2 * pow(M_PI, 2.5) / (p[i] * p[i] * sqrt(2 * p[i]));
        out[i] = q > 0 ? sqrt(q) : 0;
    }
}

/* Pairs (ii[k], jj[k]) of primitive shells la, lb contracted with D (N,N): h (n, nherm(la+lb)), g (3, n, nherm(la+lb+1)) = derivative with respect to the center of ii. Returns 1 if l is too large. */
int J_ao_pairs(int la, int lb, long n, const long *ii, const long *jj, const double *exps, const long *atom, const double *R, const long *loc, const double *D, long N, double *h, double *g)
{
    if (la >= LM || lb >= LM) return 1;
    const int L = la + lb, nh = (L+1)*(L+2)*(L+3)/6, ng = (L+2)*(L+3)*(L+4)/6;
#pragma omp parallel for schedule(static) if (n > 200)
    for (long k = 0; k < n; k++) {
        const double a = exps[ii[k]], b = exps[jj[k]], p = a + b, o2p = .5 / p, fac = ii[k] == jj[k] ? 1. : 2.;
        const double *A = R + 3*atom[ii[k]], *B = R + 3*atom[jj[k]];
        double E[3][LM+1][LM][HM+1], dE[3][LM][LM][HM+1];  /* E_t^ij of one axis, t <= i+j */
        for (int x = 0; x < 3; x++) {
            const double AB = A[x] - B[x], PA = -b / p * AB, PB = a / p * AB;
            E[x][0][0][0] = exp(-a * b / p * AB * AB);
            for (int i = 0; i <= la + 1; i++) for (int j = 0; j <= lb; j++) {
                if (i + j == 0) continue;
                const double *e = j ? E[x][i][j-1] : E[x][i-1][0], PX = j ? PB : PA; const int m = i + j;  /* e has m terms */
                for (int t = 0; t <= m; t++) E[x][i][j][t] = (t ? o2p * e[t-1] : 0) + (t < m ? PX * e[t] : 0) + (t + 1 < m ? (t + 1) * e[t+1] : 0);
            }
            for (int i = 0; i <= la; i++) for (int j = 0; j <= lb; j++) for (int t = 0; t <= i + j + 1; t++)
                dE[x][i][j][t] = 2 * a * E[x][i+1][j][t] - (i && t < i + j ? i * E[x][i-1][j][t] : 0);
        }
        double hk[nh], gk[3][ng];
        for (int q = 0; q < nh; q++) hk[q] = 0;
        for (int q = 0; q < ng; q++) gk[0][q] = gk[1][q] = gk[2][q] = 0;
        int ka = 0;
        for (int ax = la; ax >= 0; ax--) for (int ay = la - ax; ay >= 0; ay--, ka++) {
            const int az = la - ax - ay; int kb = 0;
            for (int bx = lb; bx >= 0; bx--) for (int by = lb - bx; by >= 0; by--, kb++) {
                const int bz = lb - bx - by, nx = ax + bx, ny = ay + by, nz = az + bz;
                const double d = D[(loc[ii[k]] + ka) * N + loc[jj[k]] + kb] * fac;
                const double *ex = E[0][ax][bx], *ey = E[1][ay][by], *ez = E[2][az][bz], *dx = dE[0][ax][bx], *dy = dE[1][ay][by], *dz = dE[2][az][bz];
                for (int t = 0; t <= nx + 1; t++) for (int u = 0; u <= ny + 1; u++) {
                    const double fxy = t <= nx && u <= ny ? d * ex[t] * ey[u] : 0, gx = u <= ny ? d * dx[t] * ey[u] : 0, gy = t <= nx ? d * ex[t] * dy[u] : 0;
                    if (t > nx && u > ny) continue;
                    for (int v = 0; v <= nz; v++) {
                        const int q = hidx(t, u, v);
                        if (t <= nx && u <= ny) hk[q] += fxy * ez[v];
                        if (u <= ny) gk[0][q] += gx * ez[v];
                        if (t <= nx) gk[1][q] += gy * ez[v];
                    }
                    if (t <= nx && u <= ny) for (int v = 0; v <= nz + 1; v++) gk[2][hidx(t, u, v)] += fxy * dz[v];
                }
            }
        }
        for (int q = 0; q < nh; q++) h[k*nh+q] = hk[q];
        for (int x = 0; x < 3; x++) for (int q = 0; q < ng; q++) g[(x*n + k)*ng + q] = gk[x][q];
    }
    return 0;
}
