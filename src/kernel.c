/* kernel.c -- distances of two blocks with BLAS, and the k-best lists. */
#include "knn.h"
#include <cblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

double now(void) { return MPI_Wtime(); }

void *xmalloc(size_t bytes) {
  void *q = malloc(bytes ? bytes : 1);
  if (!q) {
    fprintf(stderr, "out of memory (%zu bytes)\n", bytes);
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
  return q;
}

void knn_init(knn_t *L, int64_t m) {
  for (int64_t i = 0; i < m; i++)
    for (int t = 0; t < KNN_K; t++) { L[i].d[t] = INFINITY; L[i].j[t] = -1; }
}

void knn_merge(knn_t *a, const knn_t *b) {
  knn_t r;
  int x = 0, y = 0;
  for (int t = 0; t < KNN_K; t++) {
    if (a->d[x] <= b->d[y]) { r.d[t] = a->d[x]; r.j[t] = a->j[x]; x++; }
    else                    { r.d[t] = b->d[y]; r.j[t] = b->j[y]; y++; }
  }
  *a = r;
}

void sqnorms(const double *X, int64_t m, int64_t d, double *nrm) {
  for (int64_t i = 0; i < m; i++) {
    double s = 0;
    for (int64_t t = 0; t < d; t++) s += X[i * d + t] * X[i * d + t];
    nrm[i] = s;
  }
}

void pairs(const block_t *Q, int64_t qlo, int64_t qhi,
           const block_t *C, int64_t clo, int64_t chi, int64_t d,
           knn_t *Lq, knn_t *Lc, int diag, double *work) {
  for (int64_t i0 = qlo; i0 < qhi; i0 += TILE_Q) {
    int64_t mi = qhi - i0 < TILE_Q ? qhi - i0 : TILE_Q;
    for (int64_t j0 = clo; j0 < chi; j0 += TILE_C) {
      int64_t nj = chi - j0 < TILE_C ? chi - j0 : TILE_C;
      if (diag && j0 + nj <= i0 + 1) continue;      /* every j <= i: nothing to do */
      /* work = -2 * Q_tile * C_tile^T   (mi x nj) */
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)mi, (int)nj, (int)d,
                  -2.0, Q->X + i0 * d, (int)d, C->X + j0 * d, (int)d, 0.0, work, (int)nj);
      for (int64_t i = 0; i < mi; i++) {
        int64_t qi = i0 + i, gi = Q->first + qi;
        knn_t *li = &Lq[qi];
        double nq = Q->nrm[qi], worst = li->d[KNN_K - 1];
        const double *w = work + i * nj;
        int64_t js = diag && qi + 1 > j0 ? qi + 1 - j0 : 0;
        for (int64_t j = js; j < nj; j++) {
          int64_t cj = j0 + j;
          double dd = nq + C->nrm[cj] + w[j];
          if (dd < 0) dd = 0;                         /* rounding, nearly equal points */
          if (dd < worst && (Lc || gi != C->first + cj)) {
            knn_insert(li, dd, C->first + cj);
            worst = li->d[KNN_K - 1];
          }
          if (Lc && dd < Lc[cj].d[KNN_K - 1]) knn_insert(&Lc[cj], dd, gi);
        }
      }
    }
  }
}
