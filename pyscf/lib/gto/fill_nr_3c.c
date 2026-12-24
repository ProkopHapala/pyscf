/* Copyright 2014-2018 The PySCF Developers. All Rights Reserved.
  
   Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at
 
        http://www.apache.org/licenses/LICENSE-2.0
 
    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

 *
 * Author: Qiming Sun <osirpt.sun@gmail.com>
 */

#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include "config.h"
#include "cint.h"
#include "np_helper/np_helper.h"
#include "gto/gto.h"

#define BLKSIZE 8
#define PAIR_BLKSIZE 256

/*
 * out[naoi,naoj,naok,comp] in F-order
 */
void GTOnr3c_fill_s1(int (*intor)(), double *out, double *buf,
                     int comp, int jobid,
                     int *shls_slice, int *ao_loc, CINTOpt *cintopt,
                     int *atm, int natm, int *bas, int nbas, double *env)
{
        const int ish0 = shls_slice[0];
        const int ish1 = shls_slice[1];
        const int jsh0 = shls_slice[2];
        const int jsh1 = shls_slice[3];
        const int ksh0 = shls_slice[4];
        const int ksh1 = shls_slice[5];
        const int nksh = ksh1 - ksh0;

        const int ksh = jobid % nksh + ksh0;
        const int jstart = jobid / nksh * BLKSIZE + jsh0;
        const int jend = MIN(jstart + BLKSIZE, jsh1);
        if (jstart >= jend) {
                return;
        }

        const size_t naoi = ao_loc[ish1] - ao_loc[ish0];
        const size_t naoj = ao_loc[jsh1] - ao_loc[jsh0];
        const size_t naok = ao_loc[ksh1] - ao_loc[ksh0];
        const int dims[] = {naoi, naoj, naok};

        const int k0 = ao_loc[ksh] - ao_loc[ksh0];
        out += naoi * naoj * k0;

        int ish, jsh, i0, j0;
        int shls[3] = {0, 0, ksh};

        for (jsh = jstart; jsh < jend; jsh++) {
        for (ish = ish0; ish < ish1; ish++) {
                shls[0] = ish;
                shls[1] = jsh;
                i0 = ao_loc[ish] - ao_loc[ish0];
                j0 = ao_loc[jsh] - ao_loc[jsh0];
                (*intor)(out+j0*naoi+i0, dims, shls, atm, natm, bas, nbas, env,
                         cintopt, buf);
        } }
}


static void dcopy_s2_igtj(double *out, double *in, int comp,
                          int ip, int nij, int nijk, int di, int dj, int dk)
{
        const size_t dij = di * dj;
        const size_t ip1 = ip + 1;
        int i, j, k, ic;
        double *pout, *pin;
        for (ic = 0; ic < comp; ic++) {
                for (k = 0; k < dk; k++) {
                        pout = out + k * nij;
                        pin  = in  + k * dij;
                        for (i = 0; i < di; i++) {
                                for (j = 0; j < dj; j++) {
                                        pout[j] = pin[j*di+i];
                                }
                                pout += ip1 + i;
                        }
                }
                out += nijk;
                in  += dij * dk;
        }
}
static void dcopy_s2_ieqj(double *out, double *in, int comp,
                          int ip, int nij, int nijk, int di, int dj, int dk)
{
        const size_t dij = di * dj;
        const size_t ip1 = ip + 1;
        int i, j, k, ic;
        double *pout, *pin;
        for (ic = 0; ic < comp; ic++) {
                for (k = 0; k < dk; k++) {
                        pout = out + k * nij;
                        pin  = in  + k * dij;
                        for (i = 0; i < di; i++) {
                                for (j = 0; j <= i; j++) {
                                        pout[j] = pin[j*di+i];
                                }
                                pout += ip1 + i;
                        }
                }
                out += nijk;
                in  += dij * dk;
        }
}
/*
 * out[comp,naok,nij] in C-order
 * nij = i1*(i1+1)/2 - i0*(i0+1)/2
 *     [  \    ]
 *     [****   ]
 *     [*****  ]
 *     [*****. ]  <= . may not be filled, if jsh-upper-bound < ish-upper-bound
 *     [      \]
 */
void GTOnr3c_fill_s2ij(int (*intor)(), double *out, double *buf,
                       int comp, int jobid,
                       int *shls_slice, int *ao_loc, CINTOpt *cintopt,
                       int *atm, int natm, int *bas, int nbas, double *env)
{
        const int ish0 = shls_slice[0];
        const int ish1 = shls_slice[1];
        const int jsh0 = shls_slice[2];
        const int jsh1 = shls_slice[3];
        const int ksh0 = shls_slice[4];
        const int ksh1 = shls_slice[5];
        const int nksh = ksh1 - ksh0;

        const int ksh = jobid % nksh + ksh0;
        const int istart = jobid / nksh * BLKSIZE + ish0;
        const int iend = MIN(istart + BLKSIZE, ish1);
        if (istart >= iend) {
                return;
        }

        const int i0 = ao_loc[ish0];
        const int i1 = ao_loc[ish1];
        const size_t naok = ao_loc[ksh1] - ao_loc[ksh0];
        const size_t off = i0 * (i0 + 1) / 2;
        const size_t nij = i1 * (i1 + 1) / 2 - off;
        const size_t nijk = nij * naok;

        const int dk = ao_loc[ksh+1] - ao_loc[ksh];
        const int k0 = ao_loc[ksh] - ao_loc[ksh0];
        out += nij * k0;

        int ish, jsh, ip, jp, di, dj;
        int shls[3] = {0, 0, ksh};
        di = GTOmax_shell_dim(ao_loc, shls_slice, 2);
        double *cache = buf + di * di * dk * comp;
        double *pout;

        for (ish = istart; ish < iend; ish++) {
        for (jsh = jsh0; jsh < jsh1; jsh++) {
                ip = ao_loc[ish];
                jp = ao_loc[jsh] - ao_loc[jsh0];
                if (ip < jp) {
                        continue;
                }
                shls[0] = ish;
                shls[1] = jsh;
                di = ao_loc[ish+1] - ao_loc[ish];
                dj = ao_loc[jsh+1] - ao_loc[jsh];

                (*intor)(buf, NULL, shls, atm, natm, bas, nbas, env, cintopt, cache);

                pout = out + ip * (ip + 1) / 2 - off + jp;
                if (ip != jp) {
                        dcopy_s2_igtj(pout, buf, comp, ip, nij, nijk, di, dj, dk);
                } else {
                        dcopy_s2_ieqj(pout, buf, comp, ip, nij, nijk, di, dj, dk);
                }
        } }
}

void GTOnr3c_fill_s2jk(int (*intor)(), double *out, double *buf,
                       int comp, int jobid,
                       int *shls_slice, int *ao_loc, CINTOpt *cintopt,
                       int *atm, int natm, int *bas, int nbas, double *env)
{
        fprintf(stderr, "GTOnr3c_fill_s2jk not implemented\n");
        exit(1);
}

/*
 * Compact s2ij output for an explicit list of lower-triangular shell pairs.
 * out[comp,naok,npair_ao] is C-order.  pair_loc maps each shell pair to its
 * contiguous AO-pair block.  Every (ksh,pair-block) job owns disjoint output.
 */
static void dcopy_s2ij_compact(double *out, double *in, int comp,
                               size_t pair0, size_t nij, int di, int dj, int dk,
                               int k0, int naok, int diagonal)
{
        const size_t dij = (size_t)di * dj;
        int ic, i, j, k;
        double *pout, *pin;
        for (ic = 0; ic < comp; ic++) {
                for (k = 0; k < dk; k++) {
                        pout = out + ((size_t)ic * naok + k0 + k) * nij + pair0;
                        pin = in + ((size_t)ic * dk + k) * dij;
                        for (i = 0; i < di; i++) {
                                const int jend = diagonal ? i + 1 : dj;
                                for (j = 0; j < jend; j++) {
                                        *pout++ = pin[j*di+i];
                                }
                        }
                }
        }
}

static void dzero_s2ij_compact(double *out, int comp, size_t pair0,
                               size_t pair_count, size_t nij, int dk,
                               int k0, int naok)
{
        int ic, k;
        for (ic = 0; ic < comp; ic++) {
                for (k = 0; k < dk; k++) {
                        double *pout = out + ((size_t)ic * naok + k0 + k) * nij + pair0;
                        NPdset0(pout, pair_count);
                }
        }
}

void GTOnr3c_compact_drv(int (*intor)(), double *eri, int comp,
                         int *shl_pairs, int64_t *pair_loc, int npairs,
                         double *pair_q_cond, double *aux_q_cond, double cutoff,
                         int *shls_slice, int *ao_loc, CINTOpt *cintopt,
                         int *atm, int natm, int *bas, int nbas, double *env)
{
        const int ksh0 = shls_slice[4];
        const int ksh1 = shls_slice[5];
        const int nksh = ksh1 - ksh0;
        if (npairs == 0 || nksh == 0) {
                return;
        }
        const int di_max = GTOmax_shell_dim(ao_loc, shls_slice, 3);
        const int cache_size = GTOmax_cache_size(intor, shls_slice, 3,
                                                 atm, natm, bas, nbas, env);
        const int n_pair_blocks = (npairs + PAIR_BLKSIZE - 1) / PAIR_BLKSIZE;
        const int njobs = n_pair_blocks * nksh;
        const int naok = ao_loc[ksh1] - ao_loc[ksh0];
        const size_t nij = pair_loc[npairs];

#pragma omp parallel
{
        int jobid;
        double *buf = malloc(sizeof(double) *
                             ((size_t)di_max*di_max*di_max*comp + cache_size));
#pragma omp for nowait schedule(dynamic)
        for (jobid = 0; jobid < njobs; jobid++) {
                const int ksh = jobid % nksh + ksh0;
                const int pair0 = jobid / nksh * PAIR_BLKSIZE;
                const int pair1 = MIN(pair0 + PAIR_BLKSIZE, npairs);
                const int dk = ao_loc[ksh+1] - ao_loc[ksh];
                const int k0 = ao_loc[ksh] - ao_loc[ksh0];
                double *cache = buf + (size_t)di_max*di_max*dk*comp;
                int ipair;
                for (ipair = pair0; ipair < pair1; ipair++) {
                        const int ish = shl_pairs[2*ipair  ];
                        const int jsh = shl_pairs[2*ipair+1];
                        const int di = ao_loc[ish+1] - ao_loc[ish];
                        const int dj = ao_loc[jsh+1] - ao_loc[jsh];
                        int shls[3] = {ish, jsh, ksh};
                        const int screened = pair_q_cond != NULL && aux_q_cond != NULL
                                && pair_q_cond[ipair] * aux_q_cond[ksh-ksh0] <= cutoff;
                        const int has_value = !screened &&
                                (*intor)(buf, NULL, shls, atm, natm, bas, nbas,
                                         env, cintopt, cache);
                        if (has_value) {
                                dcopy_s2ij_compact(eri, buf, comp, pair_loc[ipair],
                                                   nij, di, dj, dk, k0, naok,
                                                   ish == jsh);
                        } else {
                                dzero_s2ij_compact(eri, comp, pair_loc[ipair],
                                                   pair_loc[ipair+1]-pair_loc[ipair],
                                                   nij, dk, k0, naok);
                        }
                }
        }
        free(buf);
}
}

/*
 * Coulomb forces from int3c2e_ip1 contracted on the fly, no integral storage:
 *   g(i,P) = sum_j D_ij (nabla_i j|P) c_P,   de[atom(i)] -= 2 g,   de[atom(P)] += 2 g  (translational invariance, no ip2)
 * dm must be symmetric.  Shells 0..nbas_ao-1 are AOs, the rest auxiliary.  The triple is skipped if
 * sqrt((nabla_i j|nabla_i j)) sqrt((P|P)) max|D_ij| max|c_P| <= cutoff.
 */
void GTOdf_j_ip1_force(int (*ip1)(), int (*ip1ip2)(), double *de, double *dm, double *coef,
                       double *aux_q, double cutoff, int aux_response,
                       int nbas_ao, int *ao_loc, CINTOpt *cintopt,
                       int *atm, int natm, int *bas, int nbas, double *env)
{
        const int nao = ao_loc[nbas_ao];
        const int naux_sh = nbas - nbas_ao;
        const int ij_slice[8] = {0, nbas_ao, 0, nbas_ao, 0, nbas_ao, 0, nbas_ao};
        const int k_slice[6] = {0, nbas_ao, 0, nbas_ao, nbas_ao, nbas};
        const size_t di = GTOmax_shell_dim(ao_loc, k_slice, 1);
        const size_t dk = GTOmax_shell_dim(ao_loc, k_slice+4, 1);
        const size_t nc4 = GTOmax_cache_size(ip1ip2, (int *)ij_slice, 4, atm, natm, bas, nbas, env);
        const size_t nc3 = GTOmax_cache_size(ip1, (int *)k_slice, 3, atm, natm, bas, nbas, env);
        double *cq = malloc(sizeof(double) * naux_sh);
        double cqmax = 0;
        int k, p;
        for (k = 0; k < naux_sh; k++) {
                double cmax = 0;
                for (p = ao_loc[nbas_ao+k]; p < ao_loc[nbas_ao+k+1]; p++) {
                        cmax = MAX(cmax, fabs(coef[p-nao]));
                }
                cq[k] = cmax * aux_q[k];
                cqmax = MAX(cqmax, cq[k]);
        }
#pragma omp parallel
{
        double *buf = malloc(sizeof(double) * (MAX(di*di*di*di*9, di*di*dk*3) + MAX(nc3, nc4)));
        double *cache = buf + MAX(di*di*di*di*9, di*di*dk*3);
        double *f = calloc(natm*3, sizeof(double));
        int ij, n;
#pragma omp for schedule(dynamic, 4)
        for (ij = 0; ij < nbas_ao*nbas_ao; ij++) {
                const int ish = ij / nbas_ao, jsh = ij % nbas_ao;
                const int i0 = ao_loc[ish], j0 = ao_loc[jsh];
                const int ni = ao_loc[ish+1] - i0, nj = ao_loc[jsh+1] - j0;
                const size_t nij = (size_t)ni * nj;
                double dmax = 0, q2 = 0;
                int i, j, x, ksh;
                for (i = 0; i < ni; i++) { for (j = 0; j < nj; j++) {
                        dmax = MAX(dmax, fabs(dm[(size_t)(i0+i)*nao+j0+j]));
                } }
                int shls4[4] = {ish, jsh, ish, jsh};
                if (dmax == 0 || !(*ip1ip2)(buf, NULL, shls4, atm, natm, bas, nbas, env, NULL, cache)) {
                        continue;
                }
                for (x = 0; x < 9; x += 4) { for (size_t m = 0; m < nij; m++) {
                        q2 = MAX(q2, fabs(buf[(x*nij+m)*nij+m]));
                } }
                const double qd = sqrt(q2) * dmax;
                if (qd * cqmax <= cutoff) {
                        continue;
                }
                double *fi = f + 3 * bas[ATOM_OF+ish*BAS_SLOTS];
                for (ksh = nbas_ao; ksh < nbas; ksh++) {
                        if (qd * cq[ksh-nbas_ao] <= cutoff) {
                                continue;
                        }
                        int shls[3] = {ish, jsh, ksh};
                        if (!(*ip1)(buf, NULL, shls, atm, natm, bas, nbas, env, cintopt, cache)) {
                                continue;
                        }
                        const int nk = ao_loc[ksh+1] - ao_loc[ksh];
                        const double *ck = coef + ao_loc[ksh] - nao;
                        double *fk = f + 3 * bas[ATOM_OF+ksh*BAS_SLOTS];
                        const double *pb = buf;
                        int kk;
                        for (x = 0; x < 3; x++) {
                                double g = 0;
                                for (kk = 0; kk < nk; kk++) {
                                        double t = 0;
                                        for (j = 0; j < nj; j++) { for (i = 0; i < ni; i++, pb++) {
                                                t += *pb * dm[(size_t)(i0+i)*nao+j0+j];
                                        } }
                                        g += t * ck[kk];
                                }
                                fi[x] -= 2 * g;
                                if (aux_response) {
                                        fk[x] += 2 * g;
                                }
                        }
                }
        }
#pragma omp critical
        for (n = 0; n < natm*3; n++) {
                de[n] += f[n];
        }
        free(f);
        free(buf);
}
        free(cq);
}

/*
 * q(ish,jsh) = max sqrt((nabla_i j|nabla_i j)), the bra factor of the screening in GTOdf_k_ip1_force.
 */
void GTOdf_ip1_schwarz(int (*ip1ip2)(), double *q, int nbas_ao, int *ao_loc,
                       int *atm, int natm, int *bas, int nbas, double *env)
{
        const int ij_slice[8] = {0, nbas_ao, 0, nbas_ao, 0, nbas_ao, 0, nbas_ao};
        const size_t di = GTOmax_shell_dim(ao_loc, ij_slice, 1);
        const size_t nc = GTOmax_cache_size(ip1ip2, (int *)ij_slice, 4, atm, natm, bas, nbas, env);
#pragma omp parallel
{
        double *buf = malloc(sizeof(double) * (di*di*di*di*9 + nc));
        int ij;
#pragma omp for schedule(dynamic, 4)
        for (ij = 0; ij < nbas_ao*nbas_ao; ij++) {
                int shls[4] = {ij / nbas_ao, ij % nbas_ao, ij / nbas_ao, ij % nbas_ao};
                const size_t nij = (size_t)(ao_loc[shls[0]+1] - ao_loc[shls[0]]) * (ao_loc[shls[1]+1] - ao_loc[shls[1]]);
                double q2 = 0;
                int x;
                if ((*ip1ip2)(buf, NULL, shls, atm, natm, bas, nbas, env, NULL, buf + di*di*di*di*9)) {
                        for (x = 0; x < 9; x += 4) { for (size_t m = 0; m < nij; m++) {
                                q2 = MAX(q2, fabs(buf[(x*nij+m)*nij+m]));
                        } }
                }
                q[ij] = sqrt(q2);
        }
        free(buf);
}
}

/*
 * Forces from int3c2e_ip1 contracted with a three-index density, for the auxiliary shells ksh0..ksh1-1 (numbered after the AO shells):
 *   g(i,P) = sum_j G_Pij (nabla_i j|P),   de[atom(i)] -= 2 g,   de[atom(P)] += 2 g  (as in GTOdf_j_ip1_force)
 * gamma[j][P][i], symmetric in i,j.  The triple is skipped if q(i,j) sqrt((P|P)) max|G_Pij| <= cutoff.
 */
void GTOdf_k_ip1_force(int (*ip1)(), double *de, double *gamma, double *q, double *aux_q, double cutoff, int aux_response,
                       int ksh0, int ksh1, int nbas_ao, int *ao_loc, CINTOpt *cintopt,
                       int *atm, int natm, int *bas, int nbas, double *env)
{
        const size_t nao = ao_loc[nbas_ao], np = ao_loc[ksh1] - ao_loc[ksh0];
        const int nks = ksh1 - ksh0;
        const int slice[6] = {0, nbas_ao, 0, nbas_ao, ksh0, ksh1};
        const size_t di = GTOmax_shell_dim(ao_loc, slice, 1);
        const size_t dk = GTOmax_shell_dim(ao_loc, slice+4, 1);
        const size_t nc = GTOmax_cache_size(ip1, (int *)slice, 3, atm, natm, bas, nbas, env);
#pragma omp parallel
{
        double *buf = malloc(sizeof(double) * (di*di*dk*3 + nc));
        double *f = calloc(natm*3, sizeof(double));
        int ijk, n;
#pragma omp for schedule(dynamic, 16)
        for (ijk = 0; ijk < nbas_ao*nbas_ao*nks; ijk++) {
                const int ij = ijk / nks, ish = ij / nbas_ao, jsh = ij % nbas_ao, ksh = ksh0 + ijk % nks;
                const double qq = q[ij] * aux_q[ksh-nbas_ao];
                if (qq == 0) {
                        continue;
                }
                const int ni = ao_loc[ish+1] - ao_loc[ish], nj = ao_loc[jsh+1] - ao_loc[jsh], nk = ao_loc[ksh+1] - ao_loc[ksh];
                const double *g0 = gamma + (ao_loc[jsh]*np + ao_loc[ksh]-ao_loc[ksh0])*nao + ao_loc[ish];
                double gmax = 0;
                int i, j, k, x;
                for (j = 0; j < nj; j++) { for (k = 0; k < nk; k++) { for (i = 0; i < ni; i++) {
                        gmax = MAX(gmax, fabs(g0[(j*np+k)*nao+i]));
                } } }
                int shls[3] = {ish, jsh, ksh};
                if (qq * gmax <= cutoff || !(*ip1)(buf, NULL, shls, atm, natm, bas, nbas, env, cintopt, buf + di*di*dk*3)) {
                        continue;
                }
                double *fi = f + 3 * bas[ATOM_OF+ish*BAS_SLOTS];
                double *fk = f + 3 * bas[ATOM_OF+ksh*BAS_SLOTS];
                const double *pb = buf;
                for (x = 0; x < 3; x++) {
                        double g = 0;
                        for (k = 0; k < nk; k++) { for (j = 0; j < nj; j++) { for (i = 0; i < ni; i++, pb++) {
                                g += *pb * g0[(j*np+k)*nao+i];
                        } } }
                        fi[x] -= 2 * g;
                        if (aux_response) {
                                fk[x] += 2 * g;
                        }
                }
        }
#pragma omp critical
        for (n = 0; n < natm*3; n++) {
                de[n] += f[n];
        }
        free(f);
        free(buf);
}
}

void GTOnr3c_drv(int (*intor)(), void (*fill)(), double *eri, int comp,
                 int *shls_slice, int *ao_loc, CINTOpt *cintopt,
                 int *atm, int natm, int *bas, int nbas, double *env)
{
        const int ish0 = shls_slice[0];
        const int ish1 = shls_slice[1];
        const int jsh0 = shls_slice[2];
        const int jsh1 = shls_slice[3];
        const int ksh0 = shls_slice[4];
        const int ksh1 = shls_slice[5];
        const int nish = ish1 - ish0;
        const int njsh = jsh1 - jsh0;
        const int nksh = ksh1 - ksh0;
        const int di = GTOmax_shell_dim(ao_loc, shls_slice, 3);
        const int cache_size = GTOmax_cache_size(intor, shls_slice, 3,
                                                 atm, natm, bas, nbas, env);
        const int njobs = (MAX(nish,njsh) / BLKSIZE + 1) * nksh;

#pragma omp parallel
{
        int jobid;
        double *buf = malloc(sizeof(double) * (di*di*di*comp + cache_size));
#pragma omp for nowait schedule(dynamic)
        for (jobid = 0; jobid < njobs; jobid++) {
                (*fill)(intor, eri, buf, comp, jobid, shls_slice, ao_loc,
                        cintopt, atm, natm, bas, nbas, env);
        }
        free(buf);
}
}

