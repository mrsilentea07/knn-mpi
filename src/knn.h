/* knn.h -- all-kNN with MPI: shared pieces of the three parts.
 *
 * Points are rows: point i of a block is X[i*d .. i*d+d-1].
 * Block b of p (process b's share): first = n*b/p, m = n*(b+1)/p - first.
 */
#ifndef KNN_H
#define KNN_H
#include <mpi.h>
#include <stddef.h>
#include <stdint.h>

#define KNN_K 10                 /* neighbors per point */

/* the k best candidates of one point so far: squared distances in increasing
 * order, and global 0-based indices (-1: none yet). 160 bytes, no padding. */
typedef struct { double d[KNN_K]; int64_t j[KNN_K]; } knn_t;

void knn_init(knn_t *L, int64_t m);
void knn_merge(knn_t *a, const knn_t *b);          /* a = k best of a and b */

/* insert candidate (dd, j); requires dd < L->d[KNN_K-1] */
static inline void knn_insert(knn_t *L, double dd, int64_t j) {
  int t = KNN_K - 1;
  while (t > 0 && L->d[t - 1] > dd) { L->d[t] = L->d[t - 1]; L->j[t] = L->j[t - 1]; t--; }
  L->d[t] = dd; L->j[t] = j;
}

/* a block of points: m points starting at global index first */
typedef struct { const double *X; const double *nrm; int64_t m, first; } block_t;

void sqnorms(const double *X, int64_t m, int64_t d, double *nrm);

/* All distances between points qlo..qhi-1 of Q and clo..chi-1 of C.
 * Lq[i]: lists of Q's point i (local index); updated with C's points.
 * Lc[j]: lists of C's point j, updated with Q's points; NULL: one-sided,
 *        and a point is never its own neighbor (same global index skipped).
 * diag:  Q and C are the same block; only pairs i < j are computed.
 * work:  TILE_Q*TILE_C doubles. */
#define TILE_Q 256
#define TILE_C 1024
void pairs(const block_t *Q, int64_t qlo, int64_t qhi,
           const block_t *C, int64_t clo, int64_t chi, int64_t d,
           knn_t *Lq, knn_t *Lc, int diag, double *work);

/* what a part needs and what it reports */
typedef struct {
  int rank, p;
  int64_t n, d, first, m, maxm;
  const double *X;           /* own points, m x d */
  int mode;                  /* Part 1 only: see MODE_* */
  MPI_Datatype rec;          /* one knn_t */
  MPI_Op merge;              /* knn_merge as an MPI operation */
  /* measured */
  double t_comp, t_wait;     /* seconds computing / waiting in MPI */
  double sent;               /* bytes sent */
  double mem;                /* bytes of the large buffers this part allocated */
} ctx_t;

enum { MODE_OVERLAP, MODE_SYNC, MODE_COMPUTE, MODE_COMM };

static inline int64_t blk_first(int64_t n, int p, int b) { return n * b / p; }
static inline int64_t blk_size(int64_t n, int p, int b) { return n * (b + 1) / p - n * b / p; }

/* each returns the k best of the process's own points: m lists (caller frees) */
knn_t *part1(ctx_t *c);
knn_t *part2(ctx_t *c);
knn_t *part3(ctx_t *c);

double now(void);
void *xmalloc(size_t bytes);

#endif
