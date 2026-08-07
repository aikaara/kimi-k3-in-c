/* k3_run.c - run the REAL Kimi K3, all 93 layers, from the released checkpoint.
 *
 * WHAT THIS IS
 *   The command-line client of the engine library (src/engine/k3_engine.c). The
 *   safetensors index, weight binding, trunk streaming, expert cache, chunked prefill
 *   and the decode loop all live behind include/k3/k3_engine.h now, shared with the
 *   HTTP server; this file owns argument parsing, presets, the run report, and the
 *   JSON results file. There is exactly ONE decode loop in the project, and it is not
 *   here.
 *
 * MEMORY. The engine refuses runs that will not fit rather than letting them be
 *   OOM-killed mid-prompt, and grows the KV cache on demand within the configured
 *   ceiling. The authoritative figure remains the "PEAK RSS" line printed at the end,
 *   which comes from getrusage after the run.
 *
 * DECODE STRATEGY
 *   --incremental remains the recommended path and is now literally the engine's only
 *   path: a non-incremental run is expressed as reset+prefill per step, preserving the
 *   O(T^2) full-recompute behaviour the oracle validates (GATE 2) without a second
 *   forward implementation.
 *
 * KV LAYOUTS
 *   --kv expanded   per-head keys and values, fp32, 2.37 MB/position. The historical
 *                   layout, bit-identical to the gates. Default.
 *   --kv latent     the compressed latent + shared rope slot, ~55 KB/position, the
 *                   long-context layout (GATE 4). Same greedy tokens, logits within
 *                   tolerance; see k3_mla_latent in src/core/k3_ops.c.
 *
 * COMMAND LINE
 *   usage() below is the single source of truth for options and defaults.
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

#include "k3.h"
#include "k3_engine.h"
#include "k3_cache.h"
#include "k3_trunk.h"
#include "k3_gpu.h"
#include "k3_tok.h"

static double now_s(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void human(double b, char *o, size_t n)
{
    const char *u[] = {"B", "KB", "MB", "GB", "TB"};
    int i = 0; while (b >= 1000.0 && i < 4) { b /= 1000.0; i++; }
    snprintf(o, n, "%.2f %s", b, u[i]);
}

#ifndef K3_VERSION
#define K3_VERSION "0.2.0"
#endif

static void usage(FILE *f)
{
    fprintf(f,
"k3 " K3_VERSION ", Kimi K3 inference engine\n"
"\n"
"usage: k3 <model_dir> [options]\n"
"\n"
"prompt (exactly one):\n"
"  --prompt TEXT         tokenize TEXT and run it\n"
"  --prompt-file PATH    read the prompt from a file; use this for non-ASCII, since\n"
"                        argv is re-encoded by the shell\n"
"  --ids 1,2,3           raw token ids; the reproducible channel used by the tests\n"
"\n"
"memory:\n"
"  --preset NAME         laptop | desktop | workstation | server | max\n"
"  --list-presets        show each preset's split and expected speed\n"
"  --trunk DIR           packed trunk directory; enables streaming (see scripts/)\n"
"  --trunk-gb X          trunk ring / pinned-layer budget\n"
"  --cache-gb X          routed-expert cache budget\n"
"\n"
"generation:\n"
"  --gen N               tokens to generate (default 8)\n"
"  --incremental         carry KV cache and recurrent state between tokens\n"
"  --kv MODE             expanded (default; bit-identical to the gates) or latent\n"
"                        (~43x smaller per position; the long-context layout)\n"
"  --chunk N             prefill chunk size (default 512)\n"
"  --max-positions N     context ceiling; default: the config's\n"
"                        max_position_embeddings\n"
"  --temp X              sampling temperature; 0 = greedy (default)\n"
"  --top-p X             nucleus mass when sampling (default 1.0)\n"
"  --seed N              sampling seed (default 42); runs reproduce exactly\n"
"  --tok DIR             directory with tiktoken.model and tokenizer_config.json\n"
"\n"
"gpu (requires a CUDA build: make gpu):\n"
"  --gpu N               run the per-token arithmetic on CUDA device N\n"
"  --vram-gb X           device budget for pinned layers + expert cache + KV;\n"
"                        default: free VRAM minus headroom\n"
"  --list-gpus           enumerate visible CUDA devices and exit\n"
"\n"
"diagnostics:\n"
"  --config PATH         model config; defaults to <model_dir>/config.json\n"
"  --layers N            bind only the first N layers (partial shard sets)\n"
"  --dump-logits PATH    write float32 logits for the first step\n"
"  --dump-cache-trace D  write expert_hist.json and expert_trace.bin into D, for\n"
"                        offline analysis with tools/sim_cache.py\n"
"  --out FILE            JSON results (default k3_run.json)\n"
"  --version, --help\n"
"\n"
"Memory is a dial, not a floor: the same model runs in 8 GB and in 224 GB and produces\n"
"identical output. Give memory to the trunk before the expert cache, see\n"
"docs/TUNING.md for why, and scripts/k3-doctor.sh to size this machine.\n");
}

/* ------------------------------------------------------------------- presets ----
 * Named memory budgets; see docs/TUNING.md for the measurements behind the split.
 * Per token the engine re-reads the ENTIRE 108.81 GB trunk but only ~25.8 GB of
 * routed experts, so every preset fills the trunk before it feeds the cache. */
typedef struct { const char *name; double trunk_gb, cache_gb; const char *note; } K3Preset;

static const K3Preset K3_PRESETS[] = {
    { "laptop",      3.0,   1.0,  "8.2 GB peak RSS. The floor. Runs, slowly." },
    { "desktop",    16.0,  10.0,  "31.9 GB peak RSS." },
    { "workstation", 60.0, 30.0,  "95.5 GB peak RSS; the expert cache starts to matter here." },
    { "server",     110.0, 13.0,  "~128 GB peak RSS; 90 of 93 trunk layers pinned. Fastest." },
    { "max",        110.0,109.0,  "~224 GB peak RSS; trunk pinned and a large expert cache." },
};
enum { K3_NPRESET = (int)(sizeof K3_PRESETS / sizeof K3_PRESETS[0]) };

static const K3Preset *k3_preset_find(const char *name)
{
    for (int i = 0; i < K3_NPRESET; i++)
        if (!strcmp(name, K3_PRESETS[i].name)) return &K3_PRESETS[i];
    return NULL;
}

static void k3_preset_list(FILE *f)
{
    fprintf(f, "presets (trunk / expert-cache, in GB):\n");
    for (int i = 0; i < K3_NPRESET; i++)
        fprintf(f, "  %-12s %6.1f / %-6.1f  %s\n", K3_PRESETS[i].name,
                K3_PRESETS[i].trunk_gb, K3_PRESETS[i].cache_gb, K3_PRESETS[i].note);
    fprintf(f, "\nAll presets stream the trunk, so they need --trunk <packed_dir>.\n"
               "Run scripts/k3-doctor.sh to see which one this machine fits.\n");
}

static void k3_gpu_list(FILE *f)
{
    if (!k3_gpu_compiled()) {
        fprintf(f, "this binary was built without CUDA; rebuild with `make gpu`\n");
        return;
    }
    const int n = k3_gpu_count();
    if (!n) { fprintf(f, "no CUDA devices visible\n"); return; }
    for (int i = 0; i < n; i++) {
        char name[128]; size_t tot = 0, fre = 0;
        if (k3_gpu_info(i, name, sizeof name, &tot, &fre) == 0)
            fprintf(f, "  gpu %d: %s, %.1f GB total, %.1f GB free\n",
                    i, name, (double)tot / 1e9, (double)fre / 1e9);
    }
}

/* PEAK resident set, in bytes; the authoritative memory figure. */
static double peak_rss_bytes(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_maxrss * 1024.0;
}

int main(int argc, char **argv)
{
    /* Unbuffered stdout. A crash during boot discards a block-buffered pipe, so a
     * segfault in engine open printed NOTHING - not the banner, not the config line -
     * and the failure was unlocatable from the logs. Boot output is a handful of lines
     * and the throughput cost is nil. */
    setvbuf(stdout, NULL, _IONBF, 0);

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(stdout); return 0; }
        if (!strcmp(argv[i], "--version")) { printf("k3 %s\n", K3_VERSION); return 0; }
        if (!strcmp(argv[i], "--list-presets")) { k3_preset_list(stdout); return 0; }
        if (!strcmp(argv[i], "--list-gpus")) { k3_gpu_list(stdout); return 0; }
    }
    if (argc < 2) { usage(stderr); return 2; }

    const char *dir = argv[1];
    if (dir[0] == '-') {
        fprintf(stderr, "the first argument must be the model directory, got '%s'\n\n", dir);
        usage(stderr);
        return 2;
    }

    K3EngineOpts eo;
    k3_engine_opts_default(&eo);
    eo.model_dir = dir;
    eo.verbose = 1;

    const char *ids_s = NULL, *outp = "k3_run.json";
    const char *trace_dir = NULL, *logits_path = NULL;
    const char *prompt_text = NULL, *prompt_file = NULL;
    const char *preset_name = NULL;
    int gen = 8, incremental = 0;
    float temp = 0.0f, top_p = 1.0f;
    uint64_t seed = 42;

    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_s = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt_text = argv[++i];
        else if (!strcmp(argv[i], "--prompt-file") && i + 1 < argc) prompt_file = argv[++i];
        else if (!strcmp(argv[i], "--tok") && i + 1 < argc) eo.tok_dir = argv[++i];
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) eo.cfg_path = argv[++i];
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cache-gb") && i + 1 < argc) eo.cache_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) eo.layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) outp = argv[++i];
        else if (!strcmp(argv[i], "--trunk") && i + 1 < argc) eo.trunk_dir = argv[++i];
        else if (!strcmp(argv[i], "--trunk-gb") && i + 1 < argc) eo.trunk_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--incremental")) incremental = 1;
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) eo.chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-positions") && i + 1 < argc) eo.max_positions = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) eo.use_gpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vram-gb") && i + 1 < argc) eo.vram_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) logits_path = argv[++i];
        else if (!strcmp(argv[i], "--dump-cache-trace") && i + 1 < argc) trace_dir = argv[++i];
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) {
            const char *m = argv[++i];
            if (!strcmp(m, "expanded"))    eo.kv_mode = K3_KV_EXPANDED;
            else if (!strcmp(m, "latent")) eo.kv_mode = K3_KV_LATENT;
            else {
                fprintf(stderr, "--kv wants 'expanded' or 'latent', got '%s'\n", m);
                return 2;
            }
        }
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) {
            const K3Preset *p = k3_preset_find(argv[++i]);
            if (!p) {
                fprintf(stderr, "unknown preset '%s'\n\n", argv[i]);
                k3_preset_list(stderr);
                return 2;
            }
            eo.trunk_gb = p->trunk_gb;
            eo.cache_gb = p->cache_gb;
            preset_name = p->name;
        }
        else if (!strcmp(argv[i], "--list-presets")) { k3_preset_list(stdout); return 0; }
        else if (!strcmp(argv[i], "--list-gpus")) { k3_gpu_list(stdout); return 0; }
        else if (!strcmp(argv[i], "--version")) { printf("k3 %s\n", K3_VERSION); return 0; }
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(stdout); return 0; }
        else { fprintf(stderr, "unknown option %s\n\n", argv[i]); usage(stderr); return 2; }
    }
    {
        int nsrc = (ids_s != NULL) + (prompt_text != NULL) + (prompt_file != NULL);
        if (nsrc == 0) {
            fprintf(stderr, "one of --ids, --prompt or --prompt-file is required\n");
            return 2;
        }
        if (nsrc > 1) {
            fprintf(stderr, "--ids, --prompt and --prompt-file are mutually exclusive\n");
            return 2;
        }
    }
    if ((prompt_text || prompt_file) && !eo.tok_dir) {
        fprintf(stderr, "--prompt/--prompt-file need --tok DIR (the directory with "
                        "tiktoken.model and tokenizer_config.json)\n");
        return 2;
    }
    if (gen < 0) { fprintf(stderr, "--gen %d is negative\n", gen); return 2; }

    printf("Kimi K3, pure C, released checkpoint\n");
    printf("  shards   : %s\n", dir);
    if (preset_name)
        printf("  preset   : %s (trunk %.1f GB / expert cache %.1f GB)\n",
               preset_name, eo.trunk_gb, eo.cache_gb);
    printf("\n");

    char err[512];
    double t0 = now_s();
    K3Engine *e = k3_engine_open(&eo, err, sizeof err);
    if (!e) {
        fprintf(stderr, "ABORTED: %s\n", err);
        return (strstr(err, "config") || strstr(err, "model_dir")) ? 2 : 1;
    }
    const K3Cfg *c = k3_engine_cfg(e);
    printf("engine open in %.1f s\n\n", now_s() - t0);

    /* ---- prompt: three entry points, one representation ---- */
    const int max_pos = k3_engine_max_positions(e);
    int *prompt = (int *)malloc((size_t)max_pos * sizeof(int));
    if (!prompt) { fprintf(stderr, "OOM allocating prompt buffer\n"); return 2; }
    int np = 0;

    if (prompt_text || prompt_file) {
        Tok *tok = k3_engine_tok(e);
        char *ptext = NULL; long plen = 0;
        if (prompt_file) {
            ptext = tk_read_file(prompt_file, &plen);   /* exits if unreadable */
        } else {
            plen  = (long)strlen(prompt_text);
            ptext = (char *)malloc((size_t)plen + 1);
            if (!ptext) { fprintf(stderr, "OOM on prompt\n"); return 2; }
            memcpy(ptext, prompt_text, (size_t)plen + 1);
        }
        np = tok_encode(tok, ptext, (int)plen, prompt, max_pos);
        free(ptext);
        printf("  tokenized: %ld bytes -> %d ids\n", plen, np);
    } else {
        for (const char *p = ids_s; *p && np < max_pos; ) {
            prompt[np++] = (int)strtol(p, (char **)&p, 10);
            while (*p == ',' || *p == ' ') p++;
        }
    }
    if (np == 0) { fprintf(stderr, "no prompt ids parsed\n"); return 2; }
    for (int i = 0; i < np; i++)
        if (prompt[i] < 0 || prompt[i] >= c->vocab) {
            fprintf(stderr, "token id %d is outside the vocabulary of %d\n",
                    prompt[i], c->vocab);
            return 2;
        }
    if (np + gen + 1 > max_pos) {
        fprintf(stderr, "prompt %d + gen %d + 1 exceeds the %d-position ceiling\n",
                np, gen, max_pos);
        return 2;
    }
    printf("  prompt   : %d tokens, generating %d%s\n\n", np, gen,
           incremental ? " (incremental)" : " (full recompute per step)");

    int *seq = (int *)malloc((size_t)(np + gen + 8) * sizeof(int));
    int *outtok = (int *)malloc((size_t)(gen + 8) * sizeof(int));
    if (!seq || !outtok) { fprintf(stderr, "OOM allocating sequence buffers\n"); return 1; }
    memcpy(seq, prompt, (size_t)np * sizeof(int));
    int T = np, nout = 0;
    uint64_t rng = seed ? seed : 42;
    float *lg = (float *)malloc((size_t)c->vocab * sizeof(float));
    if (!lg) { fprintf(stderr, "OOM allocating logits\n"); return 1; }

    printf("%-6s %-10s %-12s %-10s %-10s %s\n",
           "STEP", "TOKEN", "SECONDS", "CACHE HIT", "READ GB", "TOK/S");
    printf("--------------------------------------------------------------------\n");
    double t_total = 0.0;
    double expert_s_total = 0.0, expert_gb_total = 0.0;
    uint64_t expert_reqs_total = 0, expert_evict_total = 0;
    K3Cache *cache = k3_engine_cache(e);

    int failed = 0;
    for (int g = 0; g < gen; g++) {
        k3_cache_reset_stats(cache);
        const double ts = now_s();
        int rc;
        if (incremental) {
            rc = (g == 0) ? k3_engine_prefill(e, seq, np) : 0;
        } else {
            /* Full recompute: the oracle-validated O(T^2) path, expressed through the
             * same engine loop as reset + whole-prefix prefill each step. */
            k3_engine_reset(e);
            rc = k3_engine_prefill(e, seq, T);
        }
        if (rc != 0 || k3_engine_logits(e, lg) != 0) {
            fprintf(stderr, "forward pass failed at generation step %d; aborting.\n", g);
            failed = 1;
            break;
        }
        const int nxt = (temp > 0.0f)
                      ? k3_sample_topp(lg, c->vocab, temp, top_p, &rng)
                      : k3_argmax(lg, c->vocab);
        if (logits_path && g == 0) {
            FILE *lf = fopen(logits_path, "wb");
            if (lf) {
                fwrite(lg, sizeof(float), (size_t)c->vocab, lf);
                fclose(lf);
                printf("wrote %s (%d float32 logits)\n", logits_path, c->vocab);
            } else {
                fprintf(stderr, "cannot open %s for the logits dump\n", logits_path);
            }
        }
        if (incremental && g + 1 < gen) {
            if (k3_engine_accept(e, nxt) != 0) { failed = 1; break; }
        }
        const double dt = now_s() - ts;
        t_total += dt;
        const uint64_t req = cache->hits + cache->misses;
        printf("%-6d %-10d %-12.2f %-10.1f %-10.2f %.3f\n", g, nxt, dt,
               req ? 100.0 * cache->hits / req : 0.0,
               (double)cache->bytes_read / 1e9, 1.0 / dt);
        fflush(stdout);
        expert_s_total     += cache->load_seconds;
        expert_gb_total    += (double)cache->bytes_read / 1e9;
        expert_reqs_total  += cache->hits + cache->misses;
        expert_evict_total += cache->evictions;
        seq[T++] = nxt;
        outtok[nout++] = nxt;
    }
    printf("--------------------------------------------------------------------\n");
    if (nout > 0)
        printf("%d tokens in %.1f s, %.2f s/token average\n", nout, t_total, t_total / nout);

    if (k3_engine_tok(e) && nout > 0) {
        char *txt = (char *)malloc((size_t)nout * 8 + 1);
        if (txt) {
            int m = tok_decode(k3_engine_tok(e), outtok, nout, txt, nout * 8);
            txt[m] = 0;
            printf("\n--- generated text ---\n%s\n----------------------\n\n", txt);
            free(txt);
        }
    }
    {
        char rb[32];
        human(peak_rss_bytes(), rb, sizeof rb);
        printf("PEAK RSS for the whole run: %s   <- quote this, not the plan\n\n", rb);
    }
    k3_cache_report(cache, "final step");

    FILE *f = fopen(outp, "w");
    if (f) {
        fprintf(f, "{\"prompt_ids\":[");
        for (int i = 0; i < np; i++) fprintf(f, "%s%d", i ? "," : "", prompt[i]);
        fprintf(f, "],\"generated_ids\":[");
        for (int i = 0; i < nout; i++) fprintf(f, "%s%d", i ? "," : "", outtok[i]);
        fprintf(f, "],\"full_ids\":[");
        for (int i = 0; i < T; i++) fprintf(f, "%s%d", i ? "," : "", seq[i]);
        fprintf(f, "],\"layers\":%d,\"seconds_per_token\":%.4f}\n",
                eo.layers > 0 ? eo.layers : c->n_layers,
                nout ? t_total / nout : 0.0);
        fclose(f);
        printf("\nwrote %s\n", outp);
    }
    if (trace_dir) {
        char p[4096];
        snprintf(p, sizeof p, "%s/expert_hist.json", trace_dir);
        k3_cache_dump_hist(cache, p);
        snprintf(p, sizeof p, "%s/expert_trace.bin", trace_dir);
        k3_cache_dump_trace(cache, p);
    }

    /* I/O share, both terms whole-run totals over the same window. */
    {
        K3Trunk *trunk = k3_engine_trunk(e);
        const double trunk_s = trunk ? trunk->load_seconds : 0.0;
        const double io_s = trunk_s + expert_s_total;
        printf("I/O share of wall clock: %.1f%%  (trunk %.1f s + experts %.1f s of %.1f s)\n",
               t_total > 0 ? 100.0 * io_s / t_total : 0.0, trunk_s,
               expert_s_total, t_total);
        printf("  both figures are WHOLE-RUN totals over %d steps\n", nout);
        const unsigned long long retained =
            (expert_reqs_total > expert_evict_total)
                ? (unsigned long long)(expert_reqs_total - expert_evict_total) : 0ULL;
        printf("  experts, whole run: %.2f GB read | %llu of %llu requests retained in RAM"
               " (%.2f%%) | %llu evictions\n"
               "    (retention = requests - evictions; the raw `hits` counter includes\n"
               "     experts the prefetcher had just read from disk, so it is not a\n"
               "     measure of avoided I/O)\n\n",
               expert_gb_total, retained,
               (unsigned long long)expert_reqs_total,
               expert_reqs_total ? 100.0 * (double)retained / (double)expert_reqs_total : 0.0,
               (unsigned long long)expert_evict_total);
        if (trunk) k3_trunk_report(trunk, "final");
    }

    K3EngineStats st;
    k3_engine_stats(e, &st);
    k3_engine_close(e);
    free(prompt); free(seq); free(outtok); free(lg);

    if (failed) return 1;
    if (st.expert_drops) {
        fprintf(stderr,
                "\nRUN INVALID: %ld routed expert load(s) failed and were dropped from\n"
                "the MoE sum. The token ids above are CORRUPT. Re-run; if this repeats,\n"
                "the shard set or the storage is at fault.\n", st.expert_drops);
        return 4;
    }
    return 0;
}
