/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Measure the upper bound for the host-resident half of the heterogeneous B300
 * executor.  This is deliberately a large, read-only streaming reduction rather
 * than STREAM's copy/triad: a cold MXFP4 expert is read once, reduced into an
 * activation, and never written back.  The allocation must be much larger than LLC
 * or the number is irrelevant to expert execution.
 *
 * usage: bench_host_bw [GiB, default 128] [passes, default 3]
 */
#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <omp.h>

int main(int argc, char **argv)
{
    double gib = argc > 1 ? strtod(argv[1], NULL) : 128.0;
    int passes = argc > 2 ? atoi(argv[2]) : 3;
    if (!(gib > 0.0) || passes < 1) {
        fprintf(stderr, "usage: %s [GiB > 0] [passes > 0]\n", argv[0]);
        return 2;
    }

    size_t bytes = (size_t)(gib * 1024.0 * 1024.0 * 1024.0);
    bytes &= ~(size_t)63;
    uint64_t *p = (uint64_t *)mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mmap %.1f GiB failed: %s\n", gib, strerror(errno));
        return 1;
    }
    madvise(p, bytes, MADV_HUGEPAGE);

    const size_t n = bytes / sizeof(*p);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 8) {
        /* One store per cache line commits every page without spending the probe's
         * startup on writing all 128+ GiB.  The varying value prevents the read
         * reduction below from being optimized into a known zero. */
        p[i] = UINT64_C(0x9e3779b97f4a7c15) ^ (uint64_t)i;
    }

    printf("host-read probe: %.2f GiB, %d pass(es), %d OpenMP thread(s)\n",
           (double)bytes / (1024.0 * 1024.0 * 1024.0), passes,
           omp_get_max_threads());
    fflush(stdout);

    uint64_t checksum = 0;
    double best = 0.0;
    for (int pass = 0; pass < passes; pass++) {
        uint64_t sum = 0;
        const double t0 = omp_get_wtime();
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t i = 0; i < n; i++)
            sum += p[i];
        const double sec = omp_get_wtime() - t0;
        const double gbps = (double)bytes / 1e9 / sec;
        if (gbps > best) best = gbps;
        checksum ^= sum;
        printf("pass %d: %.3f s, %.1f GB/s\n", pass + 1, sec, gbps);
        fflush(stdout);
    }
    printf("best: %.1f GB/s  checksum=%" PRIu64 "\n", best, checksum);
    munmap(p, bytes);
    return 0;
}
