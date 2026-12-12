/* main.c -- all-kNN (k = 10) with MPI, Parts 1, 2 and 3.
 *
 *   srun ./knn DATA PART [options]
 *     DATA    mnist | sift1m | gist1m  (in /mnt/apps/share/pds-data/),
 *             personal (needs -a AEM), or a path to a .mat file
 *     PART    1, 2 or 3
 *   options
 *     -a AEM  seed of the personal data set
 *     -n N    personal data set with N points instead of 2^19 (for tests)
 *     -m MODE Part 1 only: overlap (default), sync (wait before computing),
 *             compute (no communication), comm (no computation)
 *     -o FILE write idx and dist to FILE (.mat)
 *     -v S    check S sample points against a direct search (small data!)
 *
 * Process 0 prints a line "CSV,job,step,data,part,p,thread,total,..." for
 * times.csv. total: from the start of the computation (data already in
 * memory) to the last process finishing, without writing the output.
 */
#include "knn.h"
#include "knnio.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

#define DATA_DIR "/mnt/apps/share/pds-data/"

static void merge_op(void *in, void *inout, int *len, MPI_Datatype *dt) {
  (void)dt;
  knn_t *a = inout;
  const knn_t *b = in;
  for (int i = 0; i < *len; i++) knn_merge(&a[i], &b[i]);
}

static const char *env(const char *name, const char *dflt) {
  const char *v = getenv(name);
  return v && *v ? v : dflt;
}

/* direct search for a few points, on process 0, with all the points */
static int verify(const double *A, int64_t n, int64_t d, const knn_t *R, int samples) {
  int bad = 0;
  for (int s = 0; s < samples; s++) {
    int64_t i = (int64_t)((double)n * s / samples);
    knn_t e;
    knn_init(&e, 1);
    double ni = 0;
    for (int64_t t = 0; t < d; t++) ni += A[i * d + t] * A[i * d + t];
    for (int64_t j = 0; j < n; j++) {
      if (j == i) continue;
      double dd = 0;
      for (int64_t t = 0; t < d; t++) { double x = A[i * d + t] - A[j * d + t]; dd += x * x; }
      if (dd < e.d[KNN_K - 1]) knn_insert(&e, dd, j);
    }
    for (int t = 0; t < KNN_K; t++)
      if (fabs(e.d[t] - R[i].d[t]) > 1e-9 * (1 + ni + e.d[t])) {
        if (bad < 5)
          fprintf(stderr, "  point %lld, neighbor %d: distance^2 %.12g, should be %.12g\n",
                  (long long)i, t, R[i].d[t], e.d[t]);
        bad++;
        break;
      }
  }
  return bad;
}

int main(int argc, char **argv) {
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  ctx_t c = {0};
  MPI_Comm_rank(MPI_COMM_WORLD, &c.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &c.p);

  uint64_t aem = 0;
  int have_aem = 0, samples = 0, opt;
  int64_t npers = 1 << 19;
  const char *out = NULL, *mode = "overlap";
  while ((opt = getopt(argc, argv, "a:n:m:o:v:")) != -1)
    switch (opt) {
      case 'a': aem = strtoull(optarg, NULL, 10); have_aem = 1; break;
      case 'n': npers = atoll(optarg); break;
      case 'm': mode = optarg; break;
      case 'o': out = optarg; break;
      case 'v': samples = atoi(optarg); break;
      default: MPI_Abort(MPI_COMM_WORLD, 1);
    }
  int part = optind + 1 < argc ? atoi(argv[optind + 1]) : 0;
  if (part < 1 || part > 3) {
    if (!c.rank) fprintf(stderr, "usage: %s DATA PART [-a AEM] [-n N] [-m MODE] [-o out.mat] [-v S]\n", argv[0]);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const char *data = argv[optind];
  c.mode = !strcmp(mode, "sync") ? MODE_SYNC : !strcmp(mode, "compute") ? MODE_COMPUTE
         : !strcmp(mode, "comm") ? MODE_COMM : MODE_OVERLAP;
  if (c.mode != MODE_OVERLAP && part != 1) {
    if (!c.rank) fprintf(stderr, "-m works with Part 1 only\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  /* the data: each process reads or generates only its own points */
  char path[4096];
  int personal = !strcmp(data, "personal");
  double *X;
  if (personal) {
    if (!have_aem) {
      if (!c.rank) fprintf(stderr, "personal needs -a AEM\n");
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    c.n = npers; c.d = 64;
    c.first = blk_first(c.n, c.p, c.rank); c.m = blk_size(c.n, c.p, c.rank);
    X = personal_share(aem, c.n, c.d, c.first, c.m);
  } else {
    if (strchr(data, '/') || strstr(data, ".mat")) snprintf(path, sizeof path, "%s", data);
    else snprintf(path, sizeof path, DATA_DIR "%s.mat", data);
    if (read_share(path, c.rank, c.p, &c.n, &c.d, &c.first, &c.m, &X)) MPI_Abort(MPI_COMM_WORLD, 2);
  }
  c.X = X;
  for (int b = 0; b < c.p; b++)
    if (blk_size(c.n, c.p, b) > c.maxm) c.maxm = blk_size(c.n, c.p, b);

  /* one knn_t as an MPI type, and knn_merge as an MPI operation */
  MPI_Type_contiguous((int)sizeof(knn_t), MPI_BYTE, &c.rec);
  MPI_Type_commit(&c.rec);
  MPI_Op_create(merge_op, 1, &c.merge);

  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = now();
  knn_t *L = part == 1 ? part1(&c) : part == 2 ? part2(&c) : part3(&c);
  double mine = now() - t0, total;
  MPI_Reduce(&mine, &total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  double v[5] = {c.t_comp, c.t_wait, c.sent / 1e6, ru.ru_maxrss / 1024.0, c.mem / 1e6}, vmax[5];
  MPI_Reduce(v, vmax, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  const char *thread = !strcmp(env("MPIR_CVAR_ASYNC_PROGRESS", "0"), "1") ? "1" : "0";
  if (c.rank == 0) {
    printf("%s, Part %d, mode %s: n = %lld, d = %lld, p = %d, progress thread %s%s\n",
           data, part, mode, (long long)c.n, (long long)c.d, c.p, thread,
           provided < MPI_THREAD_MULTIPLE ? " (MPI_THREAD_MULTIPLE NOT given)" : "");
    printf("  total %.3f s; max per process: compute %.3f s, wait %.3f s, sent %.1f MB,"
           " max RSS %.0f MB, buffers %.0f MB\n", total, vmax[0], vmax[1], vmax[2], vmax[3], vmax[4]);
    /* job,step,data,part,p,thread,total,mode,n,d,compute,wait,sent_mb,maxrss_mb,buffers_mb */
    printf("CSV,%s,%s,%s,%d,%d,%s,%.3f,%s,%lld,%lld,%.3f,%.3f,%.1f,%.0f,%.0f\n",
           env("SLURM_JOB_ID", "local"), env("SLURM_STEP_ID", "-"), data, part, c.p, thread,
           total, mode, (long long)c.n, (long long)c.d, vmax[0], vmax[1], vmax[2], vmax[3], vmax[4]);
    fflush(stdout);
  }

  /* gather the answers on process 0, to write or check them */
  int ok = 1;
  if ((out || samples) && c.mode == MODE_OVERLAP) {
    knn_t *R = NULL;
    int *counts = NULL, *displs = NULL;
    if (c.rank == 0) {
      R = xmalloc(sizeof(knn_t) * c.n);
      counts = xmalloc(sizeof(int) * c.p); displs = xmalloc(sizeof(int) * c.p);
      for (int b = 0; b < c.p; b++) { counts[b] = (int)blk_size(c.n, c.p, b); displs[b] = (int)blk_first(c.n, c.p, b); }
    }
    MPI_Gatherv(L, (int)c.m, c.rec, R, counts, displs, c.rec, 0, MPI_COMM_WORLD);
    if (c.rank == 0) {
      if (samples) {
        double *A;
        int64_t n2, d2, f2, m2;
        if (personal) A = personal_share(aem, c.n, c.d, 0, c.n);
        else if (read_share(path, 0, 1, &n2, &d2, &f2, &m2, &A)) MPI_Abort(MPI_COMM_WORLD, 2);
        int bad = verify(A, c.n, c.d, R, samples);
        printf("  check: %d of %d sample points wrong\n", bad, samples);
        ok = !bad;
        free(A);
      }
      if (out) {
        int64_t *idx = xmalloc(sizeof(int64_t) * c.n * KNN_K);
        double *dist = xmalloc(sizeof(double) * c.n * KNN_K);
        for (int64_t i = 0; i < c.n; i++)
          for (int t = 0; t < KNN_K; t++) { idx[i * KNN_K + t] = R[i].j[t]; dist[i * KNN_K + t] = sqrt(R[i].d[t]); }
        free(R); R = NULL;
        if (write_knn(out, c.n, KNN_K, idx, dist)) ok = 0;
        else printf("  wrote %s\n", out);
        free(idx); free(dist);
      }
      free(R); free(counts); free(displs);
    }
  }
  free(L); free(X);
  MPI_Op_free(&c.merge);
  MPI_Type_free(&c.rec);
  MPI_Finalize();
  return ok ? 0 : 4;
}
