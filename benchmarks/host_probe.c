/* host_probe.c - can the HOST run Kimi K3's experts?
 *
 * THE QUESTION
 *   Expert-stationary decode moves 14 KB of activations to the weights instead of
 *   17.55 MB of weights to the compute. That trade only pays if the host can (a) sweep
 *   the expert working set out of DRAM fast enough and (b) do the MXFP4 math on it.
 *   Both are properties of the MACHINE, not of our code, and neither is knowable from
 *   the datasheet: Modal does not publish which CPU sits under a B300, and DDR5 channel
 *   count moves peak DRAM bandwidth by 2x across plausible hosts.
 *
 * WHAT IT MEASURES
 *   1. CPU identity and the two flags that decide the FLOP ceiling: amx_bf16 (~10x) and
 *      avx512_bf16 (~2x) over plain AVX2.
 *   2. DRAM read bandwidth, multithreaded, over a footprint far larger than L3 - the
 *      term that bounds tok/s once weights stop crossing PCIe.
 *   3. The SAME read, but strided at 17.55 MB expert granularity in shuffled order,
 *      which is the access pattern decode actually produces. Sequential bandwidth
 *      flatters a design that will never issue a sequential read.
 *   4. k3_matmul_mxfp4 at the real routed-expert shape (1536 x 7168), which converts
 *      directly into a tok/s ceiling: 16 experts x 92 layers = 1472 matvec triples per
 *      token.
 *
 * Deliberately NOT a STREAM clone: STREAM's triad writes, and expert sweep is read-only.
 * Measuring the wrong one overstates the budget by the write-allocate traffic.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

#include "k3/k3.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#define HIDDEN     7168
#define EXP_INTER  1536          /* derived: 17,547,264 B / 0.53125 B-per-elem / 3 */
#define GROUP      32
#define N_MOE      92
#define TOPK       16

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void cpu_identity(void) {
    printf("=== CPU ===\n");
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) { printf("  (no /proc/cpuinfo)\n"); return; }
    char line[8192];
    int printed_model = 0;
    char flags[8192];
    flags[0] = 0;
    while (fgets(line, sizeof line, f)) {
        if (!printed_model && strncmp(line, "model name", 10) == 0) {
            printf("  %s", strchr(line, ':') + 2);
            printed_model = 1;
        }
        if (!flags[0] && strncmp(line, "flags", 5) == 0)
            snprintf(flags, sizeof flags, "%s", line);
    }
    fclose(f);

    /* Only the flags that change the arithmetic get reported; the full list is noise. */
    static const char *want[] = {
        "amx_bf16", "amx_tile", "amx_int8",
        "avx512_bf16", "avx512f", "avx512_vnni", "avx2", "avx_vnni", NULL
    };
    printf("  flags:");
    for (int i = 0; want[i]; i++) {
        char pat[64];
        snprintf(pat, sizeof pat, " %s ", want[i]);
        printf("  %s=%s", want[i], strstr(flags, pat) ? "YES" : "no");
    }
    printf("\n");

#ifdef _OPENMP
    printf("  omp_max_threads: %d\n", omp_get_max_threads());
#else
    printf("  omp_max_threads: 1 (built WITHOUT OpenMP - result is a floor, not a ceiling)\n");
#endif
}

/* Read-only sweep. The accumulator is returned so the compiler cannot delete the loop,
 * and the buffer is touched once up front so we time reads and not first-touch faults. */
static double read_bw(char *buf, size_t bytes, int reps, uint64_t *sink) {
    double t0 = now_s();
    uint64_t acc = 0;
    for (int r = 0; r < reps; r++) {
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : acc) schedule(static)
#endif
        for (size_t i = 0; i < bytes / 8; i++)
            acc += ((uint64_t *) buf)[i];
    }
    double dt = now_s() - t0;
    *sink += acc;
    return (double) bytes * reps / dt / 1e9;
}

/* The pattern decode actually issues: whole experts, in an order the prefetcher cannot
 * predict. Each thread walks a different expert so the concurrency matches the real
 * gather, but the SEQUENCE of experts is shuffled. */
static double expert_bw(char *buf, size_t bytes, size_t esz, int reps, uint64_t *sink) {
    size_t n = bytes / esz;
    int *order = malloc(n * sizeof(int));
    for (size_t i = 0; i < n; i++) order[i] = (int) i;
    unsigned seed = 12345;
    for (size_t i = n; i > 1; i--) {           /* Fisher-Yates, fixed seed = repeatable */
        seed = seed * 1103515245u + 12345u;
        size_t j = seed % i;
        int t = order[i - 1]; order[i - 1] = order[j]; order[j] = t;
    }
    double t0 = now_s();
    uint64_t acc = 0;
    for (int r = 0; r < reps; r++) {
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : acc) schedule(dynamic, 1)
#endif
        for (size_t k = 0; k < n; k++) {
            const uint64_t *p = (const uint64_t *) (buf + (size_t) order[k] * esz);
            for (size_t i = 0; i < esz / 8; i++) acc += p[i];
        }
    }
    double dt = now_s() - t0;
    free(order);
    *sink += acc;
    return (double) n * esz * reps / dt / 1e9;
}

int main(int argc, char **argv) {
    size_t gb = (argc > 1) ? (size_t) atoi(argv[1]) : 16;
    uint64_t sink = 0;

    cpu_identity();

    /* ---- DRAM ---- */
    size_t bytes = gb << 30;
    printf("\n=== DRAM (%zu GB footprint, read-only) ===\n", gb);
    char *buf = aligned_alloc(4096, bytes);
    if (!buf) { printf("  alloc failed\n"); return 1; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < bytes; i += 4096) buf[i] = (char) i;   /* first-touch: NUMA-spread */
    memset(buf, 1, bytes < (1u << 30) ? bytes : (1u << 30));

    printf("  sequential read : %7.1f GB/s\n", read_bw(buf, bytes, 3, &sink));
    printf("  expert-strided  : %7.1f GB/s   (17.55 MB blocks, shuffled)\n",
           expert_bw(buf, bytes, 17547264, 3, &sink));

    /* ---- MXFP4 expert math ----
     * One routed expert is three matvecs against 1536x7168 and 7168x1536. We time the
     * 1536x7168 shape and scale by 3; the transposed one moves the same bytes. */
    printf("\n=== k3_matmul_mxfp4 @ routed-expert shape (%dx%d) ===\n", EXP_INTER, HIDDEN);
    size_t packed_sz = (size_t) EXP_INTER * HIDDEN / 2;
    size_t scale_sz  = (size_t) EXP_INTER * HIDDEN / GROUP;
    unsigned char *packed = aligned_alloc(64, packed_sz);
    unsigned char *scales = aligned_alloc(64, scale_sz);
    float *x = aligned_alloc(64, HIDDEN * sizeof(float));
    float *y = aligned_alloc(64, EXP_INTER * sizeof(float));
    if (!packed || !scales || !x || !y) { printf("  alloc failed\n"); return 1; }
    for (size_t i = 0; i < packed_sz; i++) packed[i] = (unsigned char) (i * 37);
    for (size_t i = 0; i < scale_sz; i++) scales[i] = 127;      /* E8M0 bias -> 1.0 */
    for (int i = 0; i < HIDDEN; i++) x[i] = (float) ((i % 17) - 8) * 0.01f;

    /* Single-threaded first: k3_matmul_mxfp4 is called from inside an already-parallel
     * region in the engine, so its PER-CORE rate is the number that composes. */
    int reps = 20;
    double t0 = now_s();
    for (int r = 0; r < reps; r++)
        k3_matmul_mxfp4(y, x, packed, scales, HIDDEN, EXP_INTER, GROUP);
    double dt = now_s() - t0;
    double per_call = dt / reps;
    printf("  1 thread : %8.3f ms/matvec  %6.1f GB/s  %6.1f GFLOP/s\n",
           per_call * 1e3, packed_sz / per_call / 1e9,
           2.0 * EXP_INTER * HIDDEN / per_call / 1e9);

    /* All cores, independent experts - the shape the host engine would run. */
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif
    int total = nthr * 8;
    t0 = now_s();
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        float *yl = malloc(EXP_INTER * sizeof(float));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int r = 0; r < total; r++)
            k3_matmul_mxfp4(yl, x, packed, scales, HIDDEN, EXP_INTER, GROUP);
        free(yl);
    }
    dt = now_s() - t0;
    double matvec_s = total / dt;
    double gflops = 2.0 * EXP_INTER * HIDDEN * total / dt / 1e9;
    printf("  %d threads: %8.0f matvec/s  %8.1f GFLOP/s\n", nthr, matvec_s, gflops);

    /* A routed expert is 3 matvecs; a token fires topk x n_moe experts. This is the
     * COMPUTE ceiling on expert-stationary decode, before any DRAM or PCIe term. */
    double experts_s = matvec_s / 3.0;
    double tok_s = experts_s / ((double) TOPK * N_MOE);
    printf("\n  => %.0f experts/s  =>  %.2f tok/s CPU-compute ceiling"
           " (%d experts x %d layers per token)\n", experts_s, tok_s, TOPK, N_MOE);

    printf("\n(sink %llu)\n", (unsigned long long) sink);
    return 0;
}
