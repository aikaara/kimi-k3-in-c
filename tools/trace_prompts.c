/* trace_prompts.c - does Kimi K3's expert working set stay small across DIFFERENT prompts?
 *
 * THE QUESTION THIS SETTLES
 *   One 68-token trace showed routing 5.8x more concentrated than uniform-random, and a
 *   150 GB pinned hot set covering 93.2% of held-out draws. If that concentration is a
 *   property of the MODEL, a hot set is a real architecture. If it is a property of that
 *   one PROMPT, the hot set dissolves the moment a second user asks about something else
 *   and the whole idea is dead. Splitting those two cases needs traces from prompts that
 *   share nothing - topic, language, register, or task.
 *
 * WHY NOT JUST RUN THE CLI N TIMES
 *   Each boot pins ~113 GB of trunk. Paying that per prompt dominates the run. One
 *   process, one boot, N prompts, with the engine reset between them: identical routing,
 *   a fraction of the wall clock. The expert cache is deliberately NOT reset - it only
 *   affects how fast a request is SERVED, never which expert is REQUESTED, and a warm
 *   cache makes later prompts cheaper.
 *
 * OUTPUT
 *   expert_trace.bin  every (layer, expert) request, in order, as int32 pairs
 *   trace_manifest.json  per-prompt [start, end) offsets into that trace, so the
 *                      analysis can slice by prompt and do ACROSS-prompt holdout rather
 *                      than the within-prompt holdout that flattered the first result.
 *
 * usage: trace_prompts <model_dir> --tok DIR --prompts FILE --out DIR [engine opts]
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "k3.h"
#include "k3_engine.h"
#include "k3_cache.h"
#include "k3_tok.h"

static double now_s(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s <model_dir> --tok DIR --prompts FILE --out DIR\n"
                "       [--trunk DIR] [--gpu N] [--vram-gb X] [--cache-gb X]\n"
                "       [--gen N] [--max-positions N]\n", argv[0]);
        return 2;
    }

    K3EngineOpts eo;
    k3_engine_opts_default(&eo);
    eo.model_dir = argv[1];
    eo.kv_mode = K3_KV_LATENT;

    const char *prompts_path = NULL, *out_dir = NULL;
    int gen = 16;

    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--tok") && i + 1 < argc) eo.tok_dir = argv[++i];
        else if (!strcmp(argv[i], "--trunk") && i + 1 < argc) eo.trunk_dir = argv[++i];
        else if (!strcmp(argv[i], "--prompts") && i + 1 < argc) prompts_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) eo.use_gpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vram-gb") && i + 1 < argc) eo.vram_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--cache-gb") && i + 1 < argc) eo.cache_gb = atof(argv[++i]);
        /* Must be >= the packed trunk (108.81 GB) or the streamer pins only a prefix and
         * the GPU reports "layer N has no locatable host region" for every unpinned
         * layer - it cannot upload weights that live in a rotating ring buffer. The
         * 16 GB default pins 11 of 93 layers, which silently costs a trunk re-stream
         * per token. */
        else if (!strcmp(argv[i], "--trunk-gb") && i + 1 < argc) eo.trunk_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-positions") && i + 1 < argc)
            eo.max_positions = atoi(argv[++i]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (!prompts_path || !out_dir || !eo.tok_dir) {
        fprintf(stderr, "--prompts, --out and --tok are all required\n");
        return 2;
    }

    /* ---- read prompts, one per line ---- */
    FILE *pf = fopen(prompts_path, "r");
    if (!pf) { fprintf(stderr, "cannot open %s\n", prompts_path); return 2; }
    char **prompts = NULL; int nprompt = 0;
    char line[8192];
    while (fgets(line, sizeof line, pf)) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        if (!n) continue;                                  /* blank lines separate, ignore */
        prompts = (char **)realloc(prompts, (size_t)(nprompt + 1) * sizeof(char *));
        prompts[nprompt++] = strdup(line);
    }
    fclose(pf);
    if (!nprompt) { fprintf(stderr, "no prompts in %s\n", prompts_path); return 2; }
    printf("%d prompts, %d generated tokens each\n\n", nprompt, gen);

    char err[512];
    double t0 = now_s();
    K3Engine *e = k3_engine_open(&eo, err, sizeof err);
    if (!e) { fprintf(stderr, "ABORTED: %s\n", err); return 1; }
    printf("engine open in %.1f s\n\n", now_s() - t0);

    const K3Cfg *cfg = k3_engine_cfg(e);
    K3Cache *cache = k3_engine_cache(e);
    Tok *tok = k3_engine_tok(e);
    if (!cache) { fprintf(stderr, "engine has no expert cache to trace\n"); return 1; }

    const int max_pos = k3_engine_max_positions(e);
    int *ids = (int *)malloc((size_t)max_pos * sizeof(int));
    float *lg = (float *)malloc((size_t)cfg->vocab * sizeof(float));
    if (!ids || !lg) { fprintf(stderr, "OOM\n"); return 1; }

    /* Manifest is written incrementally so a run killed at prompt 5 still yields 5
     * usable prompts - this run is long enough that all-or-nothing would be a bad bet. */
    char mpath[1024];
    snprintf(mpath, sizeof mpath, "%s/trace_manifest.json", out_dir);
    FILE *mf = fopen(mpath, "w");
    if (!mf) { fprintf(stderr, "cannot write %s\n", mpath); return 1; }
    fprintf(mf, "{\n  \"per_token_requests\": %d,\n  \"prompts\": [\n",
            cfg->topk * (cfg->n_layers - 1));

    printf("%-4s %-7s %-7s %-12s %-12s %s\n",
           "#", "PROMPT", "GEN", "REQUESTS", "SECONDS", "TEXT");
    printf("----------------------------------------------------------------------\n");

    for (int p = 0; p < nprompt; p++) {
        k3_engine_reset(e);
        int np = tok_encode(tok, prompts[p], (int)strlen(prompts[p]), ids, max_pos);
        if (np <= 0 || np + gen + 1 > max_pos) {
            fprintf(stderr, "prompt %d does not fit (%d ids)\n", p, np);
            continue;
        }

        int64_t start = cache->ntrace;
        double tp = now_s();
        if (k3_engine_prefill(e, ids, np) != 0) {
            fprintf(stderr, "prefill failed on prompt %d\n", p);
            continue;
        }
        int64_t after_prefill = cache->ntrace;

        /* Greedy: temp 0. Sampling would make the trace depend on the RNG, and we are
         * measuring a property of the model, not of one sampled continuation. */
        uint64_t rng = 42;
        for (int g = 0; g < gen; g++) {
            int id = k3_engine_step(e, 0.0f, 1.0f, &rng, lg);
            if (id < 0) break;
        }
        int64_t end = cache->ntrace;
        double dt = now_s() - tp;

        char snippet[41];
        snprintf(snippet, sizeof snippet, "%s", prompts[p]);

        printf("%-4d %-7d %-7d %-12lld %-12.1f %s\n", p, np, gen,
               (long long)(end - start), dt, snippet);
        fflush(stdout);

        fprintf(mf, "    %s{\"i\": %d, \"prompt_ids\": %d, \"gen\": %d, "
                    "\"start\": %lld, \"prefill_end\": %lld, \"end\": %lld, "
                    "\"seconds\": %.2f}",
                p ? ",\n" : "", p, np, gen,
                (long long)start, (long long)after_prefill, (long long)end, dt);
        fflush(mf);

        /* Dump after EVERY prompt, not once at the end: this run costs GPU-minutes and
         * a crash at prompt 7 of 8 must not throw away the first seven. */
        char tpath[1024];
        snprintf(tpath, sizeof tpath, "%s/expert_trace.bin", out_dir);
        k3_cache_dump_trace(cache, tpath);
        /* TRUE routing, not the device-miss residual. This is what makes an offline
         * batch simulation exact: with every position's top-16 recorded, the union of
         * any B positions - drawn from any mix of prompts - is a set operation rather
         * than a modelling assumption. */
        snprintf(tpath, sizeof tpath, "%s/expert_route.bin", out_dir);
        k3_cache_dump_route(cache, tpath);
    }

    fprintf(mf, "\n  ]\n}\n");
    fclose(mf);

    char tpath[1024];
    snprintf(tpath, sizeof tpath, "%s/expert_trace.bin", out_dir);
    if (k3_cache_dump_trace(cache, tpath) != 0)
        fprintf(stderr, "WARNING: final trace dump failed\n");
    snprintf(tpath, sizeof tpath, "%s/expert_route.bin", out_dir);
    if (k3_cache_dump_route(cache, tpath) != 0)
        fprintf(stderr, "WARNING: route dump failed (GPU path only)\n");
    printf("\nwrote %s (%lld requests) and %s\n",
           tpath, (long long)cache->ntrace, mpath);

    k3_engine_close(e);
    return 0;
}
