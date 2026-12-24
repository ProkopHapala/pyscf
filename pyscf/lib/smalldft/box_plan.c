/* Task lists of the GPU box kernels for a new geometry (pyscf/OpenCL/box_gemm.py). Same results as the numpy reference in tests/test_box_plan.py. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#define NPT 64
#define MAX(a,b) ((a)>(b)?(a):(b))
#define MIN(a,b) ((a)<(b)?(a):(b))

/* act[b,i] = 1 if the sphere rc of the shell owner[i] touches the bounding box of points 64b..64b+63; off = CSR offsets of the active AOs */
void BOX_ao_mask(const double *X, int npt, const double *R, const double *rc, int nsh, const int *owner, int nao, unsigned char *act, int *off)
{
    const int nbox = (npt + NPT - 1) / NPT;
#pragma omp parallel
{
    unsigned char *sh = malloc(nsh + 1);
#pragma omp for schedule(static)
    for (int b = 0; b < nbox; b++) {
        double lo[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, hi[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
        for (int g = b*NPT; g < MIN(npt, (b+1)*NPT); g++) for (int x = 0; x < 3; x++) { double v = X[3L*g+x]; lo[x] = MIN(lo[x], v); hi[x] = MAX(hi[x], v); }
        for (int s = 0; s < nsh; s++) {
            double d2 = 0;
            for (int x = 0; x < 3; x++) { double c = R[3*s+x], d = c - MIN(MAX(c, lo[x]), hi[x]); d2 += d*d; }
            sh[s] = d2 < rc[s]*rc[s];
        }
        unsigned char *a = act + (size_t)b*nao; int n = 0;
        for (int i = 0; i < nao; i++) { a[i] = sh[owner[i]]; n += a[i]; }
        off[b+1] = n;
    }
    free(sh);
}
    off[0] = 0;
    for (int b = 0; b < nbox; b++) off[b+1] += off[b];
}

void BOX_ao_list(const unsigned char *act, int nbox, int nao, const int *off, int *list)
{
#pragma omp parallel for schedule(static)
    for (int b = 0; b < nbox; b++) { const unsigned char *a = act + (size_t)b*nao; int *l = list + off[b]; for (int i = 0; i < nao; i++) if (a[i]) *l++ = i; }
}

/* stable sort of the points by the box they are in: same order as gen_grid.arg_group_grids. nb: boxes per axis */
int BOX_group_sort(const double *X, int npt, const double *org, const double *inv, const int *nb, long *idx)
{
    const long ny = nb[1] + 2, nz = nb[2] + 2, nkey = (nb[0] + 2) * ny * nz;
    int *key = malloc(sizeof(int) * npt); long *n = calloc(nkey + 1, sizeof(long));
    if (!key || !n) { free(key); free(n); return 1; }
#pragma omp parallel for schedule(static)
    for (int g = 0; g < npt; g++) {
        long k[3];
        for (int x = 0; x < 3; x++) k[x] = (long)MIN(MAX(floor((X[3L*g+x] - org[x]) * inv[x]), -1.), (double)nb[x]) + 1;
        key[g] = (k[0]*ny + k[1])*nz + k[2];
    }
    for (int g = 0; g < npt; g++) n[key[g]+1]++;
    for (long k = 0; k < nkey; k++) n[k+1] += n[k];
    for (int g = 0; g < npt; g++) idx[n[key[g]]++] = g;
    free(key); free(n);
    return 0;
}

/* Superboxes of nper boxes: active AOs sorted by the number of boxes where they are active, mask of the active blocks of tile AOs of every box, tasks (superbox, i, j, mask).
 * list, tasks: size ns*nao, ns*nblk*(nblk+1)/2 of the caller. Returns the number of tasks, -1 if there are more than 32 blocks. */
int BOX_vmat_plan(const unsigned char *act, int nbox, int nao, int nper, int ns, int tile, int *off, int *list, unsigned int *mask, int *tasks)
{
    int nt = 0, *cnt = malloc(sizeof(int) * nao), *first = malloc(sizeof(int) * (nper + 2));
    off[0] = 0;
    for (int s = 0; s < ns; s++) {
        const int b0 = s*nper, b1 = MIN(nbox, b0 + nper); int n = 0, *l = list + off[s];
        memset(cnt, 0, sizeof(int) * nao); memset(first, 0, sizeof(int) * (nper + 2));
        for (int b = b0; b < b1; b++) { const unsigned char *a = act + (size_t)b*nao; for (int i = 0; i < nao; i++) cnt[i] += a[i]; }
        for (int i = 0; i < nao; i++) if (cnt[i]) { first[nper - cnt[i] + 1]++; n++; }  /* counting sort, largest first, stable */
        for (int k = 0; k < nper; k++) first[k+1] += first[k];
        for (int i = 0; i < nao; i++) if (cnt[i]) l[first[nper - cnt[i]]++] = i;
        off[s+1] = off[s] + n;
        const int nb = (n + tile - 1) / tile;
        if (nb > 32) { nt = -1; break; }
        for (int b = b0; b < b1; b++) {
            const unsigned char *a = act + (size_t)b*nao; unsigned int m = 0;
            for (int k = 0; k < n; k++) m |= (unsigned int)a[l[k]] << (k / tile);
            mask[b] = m;
        }
        for (int i = 0; i < nb; i++) for (int j = i; j < nb; j++) {  /* upper blocks; the caller adds the transpose */
            const unsigned int r = 1u << i | 1u << j;
            for (int b = b0; b < b1; b++) if ((mask[b] & r) == r) { int *t = tasks + 4*nt++; t[0] = s; t[1] = i*tile; t[2] = j*tile; t[3] = (int)r; break; }
        }
    }
    free(cnt); free(first);
    return nt;
}
