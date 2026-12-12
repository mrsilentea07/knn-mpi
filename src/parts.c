/* parts.c -- the three algorithms. All three move the points round a ring:
 * at step s, process r holds the points of block (r+s) mod p, sends them on
 * to r-1, and receives the next ones from r+1. Every send and receive of
 * step s is posted before the computation of step s and waited after it.
 */
#include "knn.h"
#include <stdlib.h>
#include <string.h>

#define TAG_POINTS 1
#define TAG_LISTS  2
#define TAG_HOME   3

static void wait_all(ctx_t *c, int nreq, MPI_Request *rq) {
  double t = now();
  MPI_Waitall(nreq, rq, MPI_STATUSES_IGNORE);
  c->t_wait += now() - t;
}

/* Part 1: each process computes the distances from its own points to all
 * n points; every distance is computed twice (once by each side). p steps. */
knn_t *part1(ctx_t *c) {
  const int r = c->rank, p = c->p, to = (r - 1 + p) % p, from = (r + 1) % p;
  const int64_t d = c->d, m = c->m, n = c->n;
  knn_t *L = xmalloc(sizeof(knn_t) * m);
  double *buf[2] = {xmalloc(sizeof(double) * c->maxm * d), xmalloc(sizeof(double) * c->maxm * d)};
  double *nq = xmalloc(sizeof(double) * m), *nc = xmalloc(sizeof(double) * c->maxm);
  double *work = xmalloc(sizeof(double) * TILE_Q * TILE_C);
  c->mem = sizeof(knn_t) * m + 2.0 * sizeof(double) * c->maxm * d;
  knn_init(L, m);
  sqnorms(c->X, m, d, nq);
  block_t Q = {c->X, nq, m, c->first};

  const double *cur = c->X;                      /* step 0: my own points */
  for (int s = 0; s < p; s++) {
    int b = (r + s) % p, bn = (b + 1) % p;
    int64_t mb = blk_size(n, p, b), fb = blk_first(n, p, b);
    double *nxt = buf[s & 1];                    /* never the buffer cur points to */
    MPI_Request rq[2];
    int nrq = 0, comm = s < p - 1 && c->mode != MODE_COMPUTE;
    if (comm) {
      MPI_Irecv(nxt, (int)(blk_size(n, p, bn) * d), MPI_DOUBLE, from, TAG_POINTS, MPI_COMM_WORLD, &rq[nrq++]);
      MPI_Isend(cur, (int)(mb * d), MPI_DOUBLE, to, TAG_POINTS, MPI_COMM_WORLD, &rq[nrq++]);
      c->sent += sizeof(double) * mb * d;
    }
    if (c->mode == MODE_SYNC) { wait_all(c, nrq, rq); nrq = 0; }   /* no overlap */
    if (c->mode != MODE_COMM) {
      double t = now();
      /* MODE_COMPUTE: no data moves; compute with my own points every step */
      block_t C = c->mode == MODE_COMPUTE ? (block_t){c->X, nc, m, fb} : (block_t){cur, nc, mb, fb};
      sqnorms(C.X, C.m, d, nc);
      pairs(&Q, 0, m, &C, 0, C.m, d, L, NULL, 0, work);
      c->t_comp += now() - t;
    }
    wait_all(c, nrq, rq);
    if (comm) cur = nxt;
  }
  free(buf[0]); free(buf[1]); free(nq); free(nc); free(work);
  return L;
}

/* the distances of step s >= 1 for Parts 2 and 3, each computed once.
 * Steps 1 .. S = floor(p/2). If p is even, blocks r and r+p/2 meet at the
 * last step in both processes: the lower one takes its points against the
 * first half of the other's, the upper one its second half against all. */
static void step_pairs(ctx_t *c, int s, const block_t *Q, const block_t *C,
                       knn_t *Lq, knn_t *Lc, double *work) {
  int p = c->p;
  if (p % 2 == 0 && s == p / 2) {
    if (c->rank < p / 2) pairs(Q, 0, Q->m, C, 0, C->m / 2, c->d, Lq, Lc, 0, work);
    else                 pairs(Q, Q->m / 2, Q->m, C, 0, C->m, c->d, Lq, Lc, 0, work);
  } else
    pairs(Q, 0, Q->m, C, 0, C->m, c->d, Lq, Lc, 0, work);
}

/* Part 2: each distance once; every process keeps lists for all n points,
 * and one reduction with knn_merge combines them at the end. */
knn_t *part2(ctx_t *c) {
  const int r = c->rank, p = c->p, to = (r - 1 + p) % p, from = (r + 1) % p, S = p / 2;
  const int64_t d = c->d, m = c->m, n = c->n;
  knn_t *Lall = xmalloc(sizeof(knn_t) * n);
  double *buf[2] = {xmalloc(sizeof(double) * c->maxm * d), xmalloc(sizeof(double) * c->maxm * d)};
  double *nq = xmalloc(sizeof(double) * m), *nc = xmalloc(sizeof(double) * c->maxm);
  double *work = xmalloc(sizeof(double) * TILE_Q * TILE_C);
  c->mem = sizeof(knn_t) * (n + m) + 2.0 * sizeof(double) * c->maxm * d;
  knn_init(Lall, n);
  sqnorms(c->X, m, d, nq);
  block_t Q = {c->X, nq, m, c->first};

  const double *cur = c->X;
  for (int s = 0; s <= S; s++) {
    int b = (r + s) % p, bn = (b + 1) % p;
    int64_t mb = blk_size(n, p, b), fb = blk_first(n, p, b);
    double *nxt = buf[s & 1];
    MPI_Request rq[2];
    int nrq = 0;
    if (s < S) {
      MPI_Irecv(nxt, (int)(blk_size(n, p, bn) * d), MPI_DOUBLE, from, TAG_POINTS, MPI_COMM_WORLD, &rq[nrq++]);
      MPI_Isend(cur, (int)(mb * d), MPI_DOUBLE, to, TAG_POINTS, MPI_COMM_WORLD, &rq[nrq++]);
      c->sent += sizeof(double) * mb * d;
    }
    double t = now();
    if (s == 0)
      pairs(&Q, 0, m, &Q, 0, m, d, Lall + c->first, Lall + c->first, 1, work);
    else {
      block_t C = {cur, nc, mb, fb};
      sqnorms(cur, mb, d, nc);
      step_pairs(c, s, &Q, &C, Lall + c->first, Lall + fb, work);
    }
    c->t_comp += now() - t;
    wait_all(c, nrq, rq);
    if (s < S) cur = nxt;
  }
  free(buf[0]); free(buf[1]); free(nc); free(work);

  /* merge everyone's lists; process r gets the final lists of its own points */
  knn_t *L = xmalloc(sizeof(knn_t) * m);
  int *counts = xmalloc(sizeof(int) * p);
  for (int b = 0; b < p; b++) counts[b] = (int)blk_size(n, p, b);
  double t = now();
  MPI_Reduce_scatter(Lall, L, counts, c->rec, c->merge, MPI_COMM_WORLD);
  c->t_wait += now() - t;
  c->sent += sizeof(knn_t) * (double)n;      /* about n records, whatever the algorithm */
  free(counts); free(Lall); free(nq);
  return L;
}

/* Part 3: each distance once; the lists of the points travel with them.
 * The points of a block are never changed, so they go ahead, as in Part 1.
 * Their lists are changed by every process they visit, so they follow one
 * step behind: at step s, process r computes what it learns about the
 * visiting points into a fresh list (delta), while their lists, updated by
 * r+1 in step s-1, are on their way. At the end of the step it merges delta
 * into them and sends them on to r-1. After the last step, the lists go
 * home to the owner of the points, which merges them with its own. */
knn_t *part3(ctx_t *c) {
  const int r = c->rank, p = c->p, to = (r - 1 + p) % p, from = (r + 1) % p, S = p / 2;
  const int64_t d = c->d, m = c->m, n = c->n, M = c->maxm;
  knn_t *L = xmalloc(sizeof(knn_t) * m);
  knn_t *delta = xmalloc(sizeof(knn_t) * M), *Lin = xmalloc(sizeof(knn_t) * M), *Lout = xmalloc(sizeof(knn_t) * M);
  double *buf[2] = {xmalloc(sizeof(double) * M * d), xmalloc(sizeof(double) * M * d)};
  double *nq = xmalloc(sizeof(double) * m), *nc = xmalloc(sizeof(double) * M);
  double *work = xmalloc(sizeof(double) * TILE_Q * TILE_C);
  c->mem = sizeof(knn_t) * (m + 3.0 * M) + 2.0 * sizeof(double) * M * d;
  knn_init(L, m);
  sqnorms(c->X, m, d, nq);
  block_t Q = {c->X, nq, m, c->first};
  MPI_Request out = MPI_REQUEST_NULL;          /* the lists I sent last */

  const double *cur = c->X;
  for (int s = 0; s <= S; s++) {
    int b = (r + s) % p, bn = (b + 1) % p;
    int64_t mb = blk_size(n, p, b), fb = blk_first(n, p, b);
    double *nxt = buf[s & 1];
    MPI_Request rq[2], in = MPI_REQUEST_NULL;
    int nrq = 0;
    if (s < S) {                               /* points: one step ahead */
      MPI_Irecv(nxt, (int)(blk_size(n, p, bn) * d), MPI_DOUBLE, from, TAG_POINTS, MPI_COMM_WORLD, &rq[nrq++]);
      MPI_Isend(cur, (int)(mb * d), MPI_DOUBLE, to, TAG_POINTS, MPI_COMM_WORLD, &rq[nrq++]);
      c->sent += sizeof(double) * mb * d;
    }
    if (s >= 2)                                /* lists of block b, from r+1's step s-1 */
      MPI_Irecv(Lin, (int)mb, c->rec, from, TAG_LISTS, MPI_COMM_WORLD, &in);

    double t = now();
    if (s == 0)
      pairs(&Q, 0, m, &Q, 0, m, d, L, L, 1, work);
    else {
      block_t C = {cur, nc, mb, fb};
      knn_init(delta, mb);
      sqnorms(cur, mb, d, nc);
      step_pairs(c, s, &Q, &C, L, delta, work);
    }
    c->t_comp += now() - t;

    if (s >= 1) {
      t = now();
      MPI_Wait(&in, MPI_STATUS_IGNORE);        /* null request if s == 1 */
      MPI_Wait(&out, MPI_STATUS_IGNORE);       /* Lout is free again */
      c->t_wait += now() - t;
      t = now();
      if (s == 1) memcpy(Lin, delta, sizeof(knn_t) * mb);   /* first visit: no lists yet */
      else for (int64_t i = 0; i < mb; i++) knn_merge(&Lin[i], &delta[i]);
      c->t_comp += now() - t;
      knn_t *tmp = Lin; Lin = Lout; Lout = tmp;
      if (s < S) MPI_Isend(Lout, (int)mb, c->rec, to, TAG_LISTS, MPI_COMM_WORLD, &out);
      else       MPI_Isend(Lout, (int)mb, c->rec, b, TAG_HOME, MPI_COMM_WORLD, &out);
      c->sent += sizeof(knn_t) * (double)mb;
    }
    wait_all(c, nrq, rq);
    if (s < S) cur = nxt;
  }
  if (S >= 1) {                                /* my points' lists come home */
    double t = now();
    MPI_Recv(delta, (int)m, c->rec, (r - S + p) % p, TAG_HOME, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Wait(&out, MPI_STATUS_IGNORE);
    c->t_wait += now() - t;
    for (int64_t i = 0; i < m; i++) knn_merge(&L[i], &delta[i]);
  }
  free(delta); free(Lin); free(Lout); free(buf[0]); free(buf[1]); free(nq); free(nc); free(work);
  return L;
}
