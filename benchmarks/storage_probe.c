/* storage_probe.c - how fast can 1.56 TB actually reach this container?
 *
 * THE TARGET
 *   A 30-second cold start for Kimi K3 means 1,560 GB of trunk plus experts in 30 s,
 *   which is 52 GB/s sustained. Expert placement on 6 x B300 currently runs at
 *   0.89 GB/s - a 58x gap - and the first question is how much of that is the storage
 *   and how much is our serial, one-expert-at-a-time read pattern.
 *
 * WHAT IT VARIES, AND WHY EACH MATTERS
 *   THREADS. The measured volume difference between one reader and many was 37 MB/s
 *   vs ~400 MB/s on this project. A network-backed filesystem serves concurrent
 *   requests from many backends; a single stream talks to one. Placement is currently
 *   a single stream, so this is the first suspect.
 *
 *   BLOCK SIZE. An expert is 17.55 MB. Reading in expert-sized units is the honest
 *   test; a 1 GB sequential read would flatter a design that will never issue one.
 *
 *   O_DIRECT. The page cache cannot help when the working set is 1.5 TB against
 *   1.58 TB of RAM, and buffered reads pay a copy plus eviction pressure. The trunk
 *   streamer already bypasses it; placement does not.
 *
 * Reports GB/s and the implied full-model load time, because GB/s alone does not say
 * whether the goal is reachable.
 *
 * usage: storage_probe <dir> [gb_to_read]
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MODEL_GB 1560.0            /* trunk + routed experts */
#define EXPERT_BYTES (17547264L)

static double now_s(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct { char path[1024]; long size; } Shard;

static int collect(const char *dir, Shard **out)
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
    *out = s;
    return n;
}

/* Reads `want` bytes in expert-sized chunks scattered across the shard set, which is
 * the pattern placement issues. Sequential whole-file reads would measure a different
 * and easier problem. */
static double run(Shard *sh, int nsh, int threads, long chunk, int direct,
                  double want_gb)
{
    const long want = (long)(want_gb * 1e9);
    const long nchunk = want / chunk;
    double t0 = now_s();
    long done = 0;

#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(+ : done)
#endif
    for (long i = 0; i < nchunk; i++) {
        const int si = (int)(((unsigned long)i * 2654435761u) % (unsigned)nsh);
        const long slots = sh[si].size / chunk;
        if (slots <= 0) continue;
        const long off = (long)(((unsigned long)i * 40503u) % (unsigned long)slots) * chunk;

        int flags = O_RDONLY;
#ifdef O_DIRECT
        if (direct) flags |= O_DIRECT;
#endif
        int fd = open(sh[si].path, flags);
        if (fd < 0) continue;
        void *buf = NULL;
        if (posix_memalign(&buf, 4096, (size_t)chunk) != 0) { close(fd); continue; }
        long got = pread(fd, buf, (size_t)chunk, off);
        if (got > 0) done += got;
        free(buf);
        close(fd);
    }
    double dt = now_s() - t0;
    return dt > 0 ? (double)done / dt / 1e9 : 0.0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <dir> [gb]\n", argv[0]); return 2; }
    const char *dir = argv[1];
    double gb = (argc > 2) ? atof(argv[2]) : 8.0;

    Shard *sh = NULL;
    int nsh = collect(dir, &sh);
    if (!nsh) { fprintf(stderr, "no readable shards in %s\n", dir); return 1; }
    printf("%s: %d shards\n", dir, nsh);
    printf("target for a 30 s cold start: %.0f GB / 30 s = %.1f GB/s\n\n",
           MODEL_GB, MODEL_GB / 30.0);

    printf("%-8s %-10s %-8s %10s %14s\n",
           "THREADS", "CHUNK", "O_DIRECT", "GB/s", "FULL LOAD");
    printf("---------------------------------------------------------\n");

    const int thr[] = {1, 8, 32, 64, 128, 256};
    for (size_t i = 0; i < sizeof thr / sizeof *thr; i++) {
        for (int direct = 0; direct <= 1; direct++) {
            double bw = run(sh, nsh, thr[i], EXPERT_BYTES, direct, gb);
            printf("%-8d %-10s %-8s %10.2f %11.0f s\n", thr[i], "17.55 MB",
                   direct ? "yes" : "no", bw, bw > 0 ? MODEL_GB / bw : 0.0);
            fflush(stdout);
        }
    }

    /* Larger blocks say whether the limit is per-request overhead or raw throughput.
     * If 64 MB is much faster than 17.55 MB, coalescing adjacent experts into one
     * read is worth doing; if not, the link itself is the wall. */
    printf("\nblock-size sweep at 128 threads, O_DIRECT:\n");
    const long blk[] = {1L << 20, 4L << 20, EXPERT_BYTES, 64L << 20, 256L << 20};
    for (size_t i = 0; i < sizeof blk / sizeof *blk; i++) {
        double bw = run(sh, nsh, 128, blk[i], 1, gb);
        printf("  %6ld MB : %8.2f GB/s  -> %5.0f s full load\n",
               blk[i] >> 20, bw, bw > 0 ? MODEL_GB / bw : 0.0);
        fflush(stdout);
    }
    free(sh);
    return 0;
}
