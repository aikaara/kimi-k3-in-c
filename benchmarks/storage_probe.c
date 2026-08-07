/* storage_probe.c - how fast can the real checkpoint actually reach this container?
 *
 * WHAT THE FIRST VERSION GOT WRONG
 *   It read 8 GB and then re-read THE SAME 8 GB for every row of the sweep: the shard
 *   and offset came from the loop counter, which restarts identically each run. So only
 *   the first row was a cold read and the rest could be served from any cache in the
 *   volume layer. It reported 75.8 GB/s at 256 threads while the engine's genuinely
 *   cold bulk reads - 108.8 GB of trunk, 1,330 GB of experts - measured 1.4 and
 *   4.5 GB/s. A warm cache explains that gap at least as well as anything about
 *   descriptors, and the first version could not tell the two apart.
 *
 * WHAT THIS ONE DOES
 *   COLD BY CONSTRUCTION. A global cursor hands every read a byte range no earlier read
 *   in this process has touched, so each row starts where the previous one stopped and
 *   nothing is ever read twice. With the checkpoint at 1.56 TB there is far more data
 *   than cache anywhere in the path.
 *
 *   Reads are whole 17.55 MB expert-sized blocks at aligned offsets, which is the unit
 *   placement actually issues.
 *
 *   Each row reports its own byte range so the "no overlap" claim is checkable from the
 *   output rather than taken on trust.
 *
 * THE THREE VARIABLES, and why each is separated
 *   THREADS      concurrency.
 *   DESCRIPTORS  shared fd vs one open() per read. The engine shares descriptors and is
 *                slow; the old probe opened per read and was fast. That difference was
 *                never isolated from the caching artefact above.
 *   FILES        one file vs many. trunk.bin is a single 108.8 GB file and loads far
 *                slower than the 97-shard expert set, which is the other candidate
 *                explanation and equally unproven.
 *
 * usage: storage_probe <dir> [gb_per_row]
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define EXPERT_BYTES (17547264L)
#define ALIGN 4096L
#define MODEL_GB 1439.0            /* trunk + placed experts, the real boot load */

static double now_s(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct { char path[1024]; long size; } Shard;

static Shard *SH; static int NSH;
static long long TOTAL;

/* A single monotonic cursor over the whole shard set, in blocks. Handing out block N
 * exactly once is what makes every read in this process cold. */
static long long CURSOR = 0;

static int collect(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) { perror("opendir"); return 0; }
    int n = 0, cap = 256;
    Shard *s = (Shard *)malloc((size_t)cap * sizeof *s);
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char p[1024];
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        int fd = open(p, O_RDONLY);
        if (fd < 0) continue;
        long sz = lseek(fd, 0, SEEK_END);
        close(fd);
        if (sz < EXPERT_BYTES) continue;
        if (n == cap) { cap *= 2; s = (Shard *)realloc(s, (size_t)cap * sizeof *s); }
        snprintf(s[n].path, sizeof s[n].path, "%s", p);
        s[n].size = sz;
        n++;
    }
    closedir(d);
    SH = s; NSH = n;
    TOTAL = 0;
    for (int i = 0; i < n; i++) TOTAL += s[i].size / EXPERT_BYTES;
    return n;
}

/* Block b -> (shard, offset). Blocks walk shard 0 to the end, then shard 1, and so on,
 * so consecutive blocks stay in one file and the FILE count a row touches is a function
 * of how much it reads - reported below so it is visible rather than assumed. */
static int locate(long long b, int *shard, long *off)
{
    for (int i = 0; i < NSH; i++) {
        long blocks = SH[i].size / EXPERT_BYTES;
        if (b < blocks) {
            *shard = i;
            *off = (long)(b * EXPERT_BYTES) & ~(ALIGN - 1);
            return 0;
        }
        b -= blocks;
    }
    return -1;
}

/* one_fd < 0: open a fresh descriptor per read (what the old probe did)
 * one_fd >= 0: every thread shares this descriptor (what the engine did) */
static double run(int threads, int direct, int per_read_fd, double want_gb,
                  long long *first, long long *last, int *nfiles)
{
    const long long nblk = (long long)(want_gb * 1e9 / EXPERT_BYTES);
    const long long start = CURSOR;
    if (start + nblk > TOTAL) return -1.0;        /* out of unread data */
    CURSOR += nblk;
    *first = start; *last = start + nblk - 1;

    int s0 = 0, s1 = 0; long tmp;
    locate(start, &s0, &tmp); locate(start + nblk - 1, &s1, &tmp);
    *nfiles = s1 - s0 + 1;

    /* Shared-descriptor mode opens one fd per FILE up front, mirroring the engine. */
    int *shared = NULL;
    if (!per_read_fd) {
        shared = (int *)malloc((size_t)NSH * sizeof(int));
        for (int i = 0; i < NSH; i++)
            shared[i] = open(SH[i].path, O_RDONLY | (direct ? O_DIRECT : 0));
    }

    double t0 = now_s();
    long long done = 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(+ : done)
#endif
    for (long long k = 0; k < nblk; k++) {
        int sh; long off;
        if (locate(start + k, &sh, &off) != 0) continue;
        int fd = per_read_fd ? open(SH[sh].path, O_RDONLY | (direct ? O_DIRECT : 0))
                             : shared[sh];
        if (fd < 0) continue;
        void *buf = NULL;
        if (posix_memalign(&buf, ALIGN, (size_t)EXPERT_BYTES) == 0) {
            long got = pread(fd, buf, (size_t)EXPERT_BYTES, off);
            if (got > 0) done += got;
            free(buf);
        }
        if (per_read_fd) close(fd);
    }
    double dt = now_s() - t0;
    if (shared) {
        for (int i = 0; i < NSH; i++) if (shared[i] >= 0) close(shared[i]);
        free(shared);
    }
    return dt > 0 ? (double)done / dt / 1e9 : 0.0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <dir> [gb_per_row]\n", argv[0]); return 2; }
    double gb = (argc > 2) ? atof(argv[2]) : 12.0;

    if (!collect(argv[1])) { fprintf(stderr, "no shards in %s\n", argv[1]); return 1; }
    printf("%s: %d shards, %lld blocks of 17.55 MB (%.0f GB total)\n",
           argv[1], NSH, TOTAL, (double)TOTAL * EXPERT_BYTES / 1e9);
    printf("EVERY ROW READS FRESH BYTES - no block is read twice in this process.\n");
    printf("%.0f GB per row; the boot load is %.0f GB.\n\n", gb, MODEL_GB);

    printf("%-8s %-9s %-11s %8s %7s %10s %14s\n",
           "THREADS", "O_DIRECT", "FD", "GB/s", "FILES", "BLOCKS", "BOOT LOAD");
    printf("---------------------------------------------------------------------------\n");

    const int thr[] = {1, 16, 64, 128, 256};
    for (size_t i = 0; i < sizeof thr / sizeof *thr; i++) {
        for (int per_read = 1; per_read >= 0; per_read--) {
            long long f = 0, l = 0; int nf = 0;
            double bw = run(thr[i], 1, per_read, gb, &f, &l, &nf);
            if (bw < 0) { printf("  (out of unread data)\n"); goto done; }
            printf("%-8d %-9s %-11s %8.2f %7d %5lld-%-5lld %11.0f s\n",
                   thr[i], "yes", per_read ? "per read" : "shared",
                   bw, nf, f, l, bw > 0 ? MODEL_GB / bw : 0.0);
            fflush(stdout);
        }
    }

    /* ---- IS THE CEILING PER PROCESS OR PER CONTAINER? ----
     * Every cold bulk read so far - trunk 1.4 GB/s, placement 3.3-4.5 - came from ONE
     * process. If the limit is per process, sharding the boot load across several
     * processes removes it and the 45 s target is reachable; if it is per container or
     * per mount, no restructuring helps and the load must shrink instead. Nothing
     * measured so far separates those, and they imply opposite designs.
     *
     * Each child gets a DISJOINT range so the aggregate is real work, not the same
     * bytes counted N times. Threads are divided among children so total concurrency
     * stays fixed and the only variable is how many processes carry it. */
    printf("\n--- per-process or per-container? (256 threads split across N procs) ---\n");
    printf("%-8s %-9s %10s %14s\n", "PROCS", "THR/PROC", "AGG GB/s", "BOOT LOAD");
    for (int np = 1; np <= 8; np *= 2) {
        const int tpp = 256 / np;
        const long long nblk = (long long)(gb * 1e9 / EXPERT_BYTES);
        if (CURSOR + nblk * np > TOTAL) { printf("  (out of unread data)\n"); break; }
        const long long base = CURSOR;
        CURSOR += nblk * (long long)np;

        double t0 = now_s();
        for (int c = 0; c < np; c++) {
            pid_t pid = fork();
            if (pid == 0) {
                long long done = 0;
                const long long mystart = base + (long long)c * nblk;
#ifdef _OPENMP
#pragma omp parallel for num_threads(tpp) schedule(dynamic, 1) reduction(+ : done)
#endif
                for (long long k = 0; k < nblk; k++) {
                    int sh; long off;
                    if (locate(mystart + k, &sh, &off) != 0) continue;
                    int fd = open(SH[sh].path, O_RDONLY | O_DIRECT);
                    if (fd < 0) continue;
                    void *buf = NULL;
                    if (posix_memalign(&buf, ALIGN, (size_t)EXPERT_BYTES) == 0) {
                        long got = pread(fd, buf, (size_t)EXPERT_BYTES, off);
                        if (got > 0) done += got;
                        free(buf);
                    }
                    close(fd);
                }
                _exit(0);
            }
        }
        for (int c = 0; c < np; c++) { int st; wait(&st); }
        const double dt = now_s() - t0;
        const double agg = dt > 0 ? (double)nblk * np * EXPERT_BYTES / dt / 1e9 : 0.0;
        printf("%-8d %-9d %10.2f %11.0f s\n", np, tpp, agg,
               agg > 0 ? MODEL_GB / agg : 0.0);
        fflush(stdout);
    }

    /* Buffered, for contrast, on fresh bytes. */
    {
        long long f = 0, l = 0; int nf = 0;
        double bw = run(128, 0, 1, gb, &f, &l, &nf);
        if (bw >= 0)
            printf("%-8d %-9s %-11s %8.2f %7d %5lld-%-5lld %11.0f s\n",
                   128, "no", "per read", bw, nf, f, l, bw > 0 ? MODEL_GB / bw : 0.0);
    }
done:
    printf("\ncursor ended at block %lld of %lld (%.0f GB read, all distinct)\n",
           CURSOR, TOTAL, (double)CURSOR * EXPERT_BYTES / 1e9);
    free(SH);
    return 0;
}
