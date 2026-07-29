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

