/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_engine.c - the engine behind k3_engine.h: one bound model, one active sequence.
 *
 * This is src/cli/k3_run.c's setup and decode loop, moved behind a call boundary so
 * the CLI, the HTTP server and the tests share ONE implementation. The CPU forward
 * here is the same code path the oracle gates validate: k3_decoder_layer_inc_kv over
 * the bound layers, the model-level AttnRes aggregator, final norm, lm_head. Nothing
 * numeric was changed in the move; what changed is WHO owns the loop.
 *
 * THREE THINGS THIS FILE ADDS OVER THE OLD CLI LOOP
 *
 *   CHUNKED PREFILL. The old loop fed the whole prompt as one forward, so a long
 *   prompt allocated T-sized activation buffers and ran T^2 attention in one call.
 *   Prefill now walks the prompt in fixed-size chunks (opts.chunk, default 512):
 *   activations are O(chunk), attention per chunk is chunk * (cached so far), and the
 *   lm_head runs ONLY on the final chunk. The math is unchanged, the KDA state and KV
 *   cache carry across chunks exactly as they carry across decode steps, and Gate 3/4
 *   of the oracle pin chunked-vs-full equivalence (a decode step IS a 1-token chunk).
 *
 *   A GROWING KV CACHE. The old loop knew prompt+gen up front and allocated once. A
 *   server does not, so the cache grows geometrically (whole-slab copy per MLA layer)
 *   up to max_positions, and the growth path re-checks MemAvailable so a runaway
 *   request refuses with numbers instead of getting the process OOM-killed.
 *
 *   EMBEDDING INJECTION. k3_engine_prefill_embed feeds rows straight into the hidden
 *   stream, bypassing the token embedding. That is the entire vision interface: the
 *   MoonViT-V2 projector emits rows, and the decoder cannot tell them from text.
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "k3.h"
#include "k3_bind.h"
#include "k3_cache.h"
#include "k3_cfg.h"
#include "k3_engine.h"
#include "k3_tok.h"
#include "k3_trunk.h"

#ifdef K3_USE_CUDA
#include "k3_gpu_backend.h"
#endif

/* Default chunk: large enough that per-chunk overheads (trunk walk, layer dispatch)
 * amortise, small enough that the chunk's O(chunk^2) MLA attention and the [T][maxb]
 * [hidden] residual buffer stay cheap. Measured nothing yet; this is a starting point
 * and is overridable per open. */
#define K3_ENGINE_CHUNK_DEFAULT 512

/* KV capacity growth quantum. Growth copies the whole cache, so it is geometric with
 * a floor: small requests never reallocate, long ones reallocate O(log T) times. */
#define K3_KV_GROW_MIN 4096

static double now_s_(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double mem_available_bytes_(void)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0.0;
    char line[256];
    double kb = 0.0;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, "MemAvailable:", 13)) { kb = atof(line + 13); break; }
    fclose(f);
    return kb * 1024.0;
}

static void human_(double b, char *o, size_t n)
{
    const char *u[] = {"B", "KB", "MB", "GB", "TB"};
    int i = 0; while (b >= 1000.0 && i < 4) { b /= 1000.0; i++; }
    snprintf(o, n, "%.2f %s", b, u[i]);
}

static void err_(char *err, size_t errsz, const char *fmt, ...)
{
    if (!err || !errsz) return;
    va_list ap; va_start(ap, fmt);
    vsnprintf(err, errsz, fmt, ap);
    va_end(ap);
}

struct K3Engine {
    K3EngineOpts o;               /* option values; string fields point into paths[] */
    char paths[4][4096];

    K3Cfg   cfg;
    int     fa[128];
    K3St    st;
    K3Cache cache;
    K3Trunk trunk;
    int     use_trunk;
    K3LayerBind *lay;
    K3ModelBind  mb;
    int     n_bound;
    Tok     tok;
    int     have_tok;
    int     max_pos;

    /* ---- sequence state ---- */
    int     kv_latent;            /* layout chosen at open, never mid-sequence     */
    float  *kvc, *ropec;          /* [n_mla slabs]; per-slot stride depends on cap */
    int    *mla_slot, n_mla;
    int     kv_cap;               /* positions allocated                           */
    int     cached;               /* positions fed                                 */
    int     pending;              /* accepted token not yet forwarded, or -1       */
    int     have_logits;

    /* ---- buffers, sized by the chunk ---- */
    int     Tbuf;
    float  *h, *br, *ks, *sc, *lg;
    size_t  sc_cap;               /* floats in sc, grows with kv_cap               */
    size_t  kper;                 /* KDA state floats per layer                    */

    /* ---- stats ---- */
    K3EngineStats st_now;
    long    drops_base;           /* k3_expert_drops at open, so stats are ours    */

#ifdef K3_USE_CUDA
    struct K3Gpu *gpu;
#endif
    int     gpu_dev;
};

void k3_engine_opts_default(K3EngineOpts *o)
{
    memset(o, 0, sizeof *o);
    o->trunk_gb = 16.0;
    o->cache_gb = 64.0;
    o->layers   = -1;
    o->kv_mode  = K3_KV_EXPANDED;
    o->chunk    = K3_ENGINE_CHUNK_DEFAULT;
    o->use_gpu  = -1;
}

/* The released constants, ONLY for a shard directory with no config.json at all --
 * same fallback and same loud announcement as the CLI has always had. */
static void hardcoded_cfg_(K3Cfg *c, int *fa)
{
    memset(c, 0, sizeof *c);
    c->hidden = 7168;  c->n_layers = 93;   c->vocab = 163840; c->rms_eps = 1e-5f;
    c->kda_heads = 96; c->kda_head_dim = 128; c->conv_k = 4;  c->gate_lb = -5.0f;
    c->n_heads = 96;   c->q_lora = 1536;   c->kv_lora = 512;
    c->qk_nope = 128;  c->qk_rope = 64;    c->v_head = 128;   c->mla_out_gate = 1;
    c->n_experts = 896; c->topk = 16;      c->n_shared = 2;
    c->latent = 3584;  c->moe_inter = 3072; c->routed_scale = 1.0f;
    c->moe_renorm = 1; c->latent_norm = 1;
    c->first_dense = 1; c->dense_inter = 33792;
    c->attn_res_block = 12;
    c->situ_b1 = 4.0f; c->situ_b2 = 25.0f;
    c->max_pos = 1048576;          /* the released config's 1M context */
    int n = 0;
    for (int i = 4; i <= 93; i += 4) fa[n++] = i;
    fa[n++] = 93;
    c->n_full_attn = n; c->full_attn = fa;
}

static int load_cfg_(K3Engine *e, char *err, size_t errsz)
{
    const char *cfg_path = e->o.cfg_path;
    char guess[4096];
    if (!cfg_path) {
        snprintf(guess, sizeof guess, "%s/config.json", e->o.model_dir);
        FILE *probe = fopen(guess, "rb");
        if (probe) { fclose(probe); cfg_path = guess; }
    }
    if (cfg_path) {
        if (!k3_cfg_load_file(&e->cfg, e->fa, 128, cfg_path)) {
            err_(err, errsz, "the model config at %s could not be read with confidence",
                 cfg_path);
            return -1;
        }
        return 0;
    }
    hardcoded_cfg_(&e->cfg, e->fa);
    if (e->o.verbose)
        printf("config: NO config.json found under %s\n"
               "        falling back to the built-in Kimi K3 constants.\n",
               e->o.model_dir);
    return 0;
}

/* Per-slot KV strides for the CURRENT capacity. Expanded caches per-head k|v rows;
 * latent caches the compressed latent. Both keep the shared rope slot separately. */
static size_t kv_stride_(const K3Engine *e, int cap)
{
    const K3Cfg *c = &e->cfg;
    return e->kv_latent ? (size_t)cap * c->kv_lora
                        : (size_t)cap * c->n_heads * (c->qk_nope + c->v_head);
}
static size_t rope_stride_(const K3Engine *e, int cap)
{
    return (size_t)cap * e->cfg.qk_rope;
}

static size_t kv_row_floats_(const K3Engine *e)
{
    const K3Cfg *c = &e->cfg;
    return e->kv_latent ? (size_t)c->kv_lora
                        : (size_t)c->n_heads * (c->qk_nope + c->v_head);
}

/* Scratch requirement for the current chunk size AND kv capacity: the cached MLA
 * paths size their score buffer by cache capacity, not by T. */
static size_t scratch_need_(const K3Engine *e, int cap)
{
    const K3Cfg *c = &e->cfg;
    size_t n = k3_layer_scratch(c, e->Tbuf);
    size_t a = k3_mla_scratch_cached(c, e->Tbuf, cap, 1);
    size_t b = k3_mla_scratch_latent(c, e->Tbuf, cap);
    const int maxb = c->n_layers / c->attn_res_block + 2;
    size_t agg = (size_t)(maxb + 2) * c->hidden;      /* model-level aggregator */
    if (a > n) n = a;
    if (b > n) n = b;
    if (agg > n) n = agg;
    return n;
}

/* Grow the KV cache (and the cap-sized scratch) to hold at least `need` positions.
 * Growth is a whole-slab copy per MLA layer, so it re-checks MemAvailable first:
 * refusing with numbers beats an OOM kill forty minutes into a prompt. */
static int kv_grow_(K3Engine *e, int need)
{
    if (need <= e->kv_cap) return 0;
    if (need > e->max_pos) {
        fprintf(stderr, "k3_engine: %d positions exceed the %d-position ceiling "
                        "(max_position_embeddings)\n", need, e->max_pos);
        return -1;
    }
    int cap = e->kv_cap ? e->kv_cap : K3_KV_GROW_MIN;
    while (cap < need) cap += cap;                 /* geometric */
    if (cap > e->max_pos) cap = e->max_pos;

    const size_t row = kv_row_floats_(e), rr = (size_t)e->cfg.qk_rope;
    const double add_b = (double)(cap - e->kv_cap) * e->n_mla * (row + rr) * 4.0;
    const double avail = e->o.no_mem_guard ? 0.0 : mem_available_bytes_();
    if (avail > 0.0 && add_b > avail * 0.9) {
        char nb[32], ab[32];
        human_(add_b, nb, sizeof nb); human_(avail, ab, sizeof ab);
        fprintf(stderr,
            "k3_engine: REFUSING to grow the KV cache to %d positions: needs %s more, "
            "%s available.\n  The %s layout costs %.2f KB/position over %d MLA layers. "
            "Shorten the request or switch --kv mode.\n",
            cap, nb, ab, e->kv_latent ? "latent" : "expanded",
            (double)e->n_mla * (row + rr) * 4.0 / 1e3, e->n_mla);
        return -1;
    }

    float *nk = (float *)calloc(kv_stride_(e, cap) * (size_t)e->n_mla, sizeof(float));
    float *nr = (float *)calloc(rope_stride_(e, cap) * (size_t)e->n_mla, sizeof(float));
    if (!nk || !nr) { free(nk); free(nr);
        fprintf(stderr, "k3_engine: KV cache allocation failed\n"); return -1; }
    for (int m = 0; m < e->n_mla; m++) {
        if (e->kvc)
            memcpy(nk + kv_stride_(e, cap) * (size_t)m,
                   e->kvc + kv_stride_(e, e->kv_cap) * (size_t)m,
                   (size_t)e->cached * row * sizeof(float));
        if (e->ropec)
            memcpy(nr + rope_stride_(e, cap) * (size_t)m,
                   e->ropec + rope_stride_(e, e->kv_cap) * (size_t)m,
                   (size_t)e->cached * rr * sizeof(float));
    }
    free(e->kvc); free(e->ropec);
    e->kvc = nk; e->ropec = nr; e->kv_cap = cap;

    const size_t sn = scratch_need_(e, cap);
    if (sn > e->sc_cap) {
        float *ns = (float *)realloc(e->sc, sn * sizeof(float));
        if (!ns) { fprintf(stderr, "k3_engine: scratch growth failed\n"); return -1; }
        e->sc = ns; e->sc_cap = sn;
    }
    return 0;
}

/* ---- the forward: ONE implementation for prefill chunks and decode steps ----------
 * ids XOR rows supplies T new positions; logits (for the LAST position) are computed
 * only when want_logits, which is what makes non-final prefill chunks skip the
 * 163840-row lm_head entirely. Returns 0; on failure the sequence must be reset. */
static int fwd_(K3Engine *e, const int *ids, const float *rows, int T, int want_logits)
{
    const K3Cfg *c = &e->cfg;
    const int E = c->hidden;
    const int maxb = c->n_layers / c->attn_res_block + 2;

    if (kv_grow_(e, e->cached + T) != 0) return -1;

    /* SPLIT-BRAIN: with a GPU, layers [0..L0) run on the device out of HBM and the
     * CPU finishes [L0..n) here with the oracle-gated kernels, from host-RAM trunk
     * weights and the host expert cache. Only the ACTIVATION state crosses: h, the
     * attn-res snapshot stack, and its count (~290 KB per decode step). The host has
     * ~an-order-of-magnitude more memory bandwidth than the PCIe link the old design
     * streamed 64 GB of weights across per token; moving the 28 KB activation to the
     * weights is the whole optimisation. The host trunk pins layers lazily on first
     * bind, so layers below L0 never occupy host RAM either. */
    int nb = 0;
    int L0 = 0;
#ifdef K3_USE_CUDA
    if (e->gpu) {
        if (k3_gpu_forward(e->gpu, ids, rows, T, e->h, e->br, &nb, NULL) != 0)
            return -1;
        L0 = k3_gpu_layers(e->gpu);
    }
#endif
    if (L0 == 0) {
        for (int t = 0; t < T; t++) {
            if (ids) k3_embed_row(e->h + (size_t)t * E, e->mb.embed, e->mb.wdt,
                                  ids[t], E);
            else     memcpy(e->h + (size_t)t * E, rows + (size_t)t * E,
                            (size_t)E * sizeof(float));
        }
        memset(e->br, 0, (size_t)T * maxb * E * sizeof(float));
    }
    /* K3_DEBUG_LAYERS: per-layer digest of the LAST position's hidden state, to
     * stderr, for CPU-vs-GPU bisection (tools/gpu_conform.sh). Same format as the
     * CUDA backend prints, so the first divergent layer is a diff away. */
    const int dbg = getenv("K3_DEBUG_LAYERS") != NULL;
    if (dbg && L0 == 0) {
        const float *ht = e->h + (size_t)(T - 1) * E;
        fprintf(stderr, "[dbg] embed  h[-1] = %+.6e %+.6e %+.6e %+.6e\n",
                ht[0], ht[1], ht[2], ht[3]);
    }
    for (int L = L0; L < e->n_bound; L++) {
        if (e->use_trunk) {
            if (k3_trunk_bind(&e->trunk, c, L, &e->lay[L]) != 0) {
                fprintf(stderr, "k3_engine: trunk bind failed at layer %d\n", L);
                return -1;
            }
            k3_trunk_prefetch(&e->trunk, L + 1);
        }
        if (e->lay[L].lay.moe) {
            e->lay[L].moe.src = &e->cache.src;
            e->lay[L].moe.layer = L;
        }
        const int mi = e->mla_slot[L];
        if (mi >= 0) {
            k3_decoder_layer_inc_kv(e->h, e->br, &nb, &e->lay[L].lay, c, L, T,
                                    e->ks + e->kper * (size_t)L, e->sc,
                                    e->kvc + kv_stride_(e, e->kv_cap) * (size_t)mi,
                                    e->ropec + rope_stride_(e, e->kv_cap) * (size_t)mi,
                                    e->cached, e->kv_cap, e->kv_latent);
        } else {
            k3_decoder_layer_inc_kv(e->h, e->br, &nb, &e->lay[L].lay, c, L, T,
                                    e->ks + e->kper * (size_t)L, e->sc,
                                    NULL, NULL, 0, 0, 0);
        }
        if (dbg) {
            const float *ht = e->h + (size_t)(T - 1) * E;
            fprintf(stderr, "[dbg] L%-4d  h[-1] = %+.6e %+.6e %+.6e %+.6e\n",
                    L, ht[0], ht[1], ht[2], ht[3]);
        }
    }

    if (want_logits) {
        const int lastt = T - 1;
        if (e->mb.out_res_norm && e->mb.out_res_proj) {
            float *fold = e->sc;
            float *src  = fold + E;
            for (int i = 0; i < E; i++)
                fold[i] = e->mb.out_res_norm[i] * e->mb.out_res_proj[i];
            for (int b = 0; b < nb; b++)
                memcpy(src + (size_t)b * E,
                       e->br + ((size_t)lastt * maxb + b) * E,
                       (size_t)E * sizeof(float));
            memcpy(src + (size_t)nb * E, e->h + (size_t)lastt * E,
                   (size_t)E * sizeof(float));
            k3_attn_res(e->h + (size_t)lastt * E, src, fold, nb + 1, E, c->rms_eps);
        }
        float *nrm = e->sc;
        k3_rmsnorm(nrm, e->h + (size_t)lastt * E, e->mb.norm, E, c->rms_eps);
        k3_mmw(e->lg, nrm, e->mb.lm_head, e->mb.wdt, E, c->vocab);
    }

    e->cached += T;
    return 0;
}

/* Run the not-yet-forwarded accepted token, if any. want_logits as above. */
static int run_pending_(K3Engine *e, int want_logits)
{
    if (e->pending < 0) return 0;
    const int id = e->pending;
    e->pending = -1;
    const double t0 = now_s_();
    const int rc = fwd_(e, &id, NULL, 1, want_logits);
    e->st_now.decode_seconds += now_s_() - t0;
    e->st_now.decode_tokens  += 1;
    if (rc == 0 && want_logits) e->have_logits = 1;
    return rc;
}

K3Engine *k3_engine_open(const K3EngineOpts *opts, char *err, size_t errsz)
{
    err_(err, errsz, "unknown failure");
    if (!opts || !opts->model_dir) { err_(err, errsz, "model_dir is required"); return NULL; }

    K3Engine *e = (K3Engine *)calloc(1, sizeof *e);
    if (!e) { err_(err, errsz, "out of memory"); return NULL; }
    e->o = *opts;
    /* Own copies of the path strings: the caller's argv/JSON buffers do not have to
     * outlive the engine. */
    const char *srcs[4] = { opts->model_dir, opts->cfg_path, opts->trunk_dir, opts->tok_dir };
    const char **dsts[4] = { &e->o.model_dir, &e->o.cfg_path, &e->o.trunk_dir, &e->o.tok_dir };
    for (int i = 0; i < 4; i++) {
        if (!srcs[i]) { *dsts[i] = NULL; continue; }
        snprintf(e->paths[i], sizeof e->paths[i], "%s", srcs[i]);
        *dsts[i] = e->paths[i];
    }
    if (e->o.chunk <= 0) e->o.chunk = K3_ENGINE_CHUNK_DEFAULT;
    e->pending = -1;
    e->gpu_dev = -1;
    e->kv_latent = (e->o.kv_mode == K3_KV_LATENT);

    if (load_cfg_(e, err, errsz) != 0) { free(e); return NULL; }
    const K3Cfg *c = &e->cfg;

    e->max_pos = e->o.max_positions > 0 ? e->o.max_positions
               : (c->max_pos > 0 ? c->max_pos : K3_MAX_PROMPT + K3_MAX_GEN);

    /* BOOT TIMING. 44 s elapsed between launch and the tokenizer banner on a real
     * run and nothing in between printed, so the cost was invisible and unattributable.
     * Each phase now reports, because a 45 s cold-start budget cannot be managed
     * against a number nobody measures. */
    double t_phase = now_s_();
#define K3_PHASE(name) do { \
        const double _n = now_s_(); \
        fprintf(stderr, "boot: %-22s %6.2f s\n", (name), _n - t_phase); \
        t_phase = _n; } while (0)

    if (k3_st_open(&e->st, e->o.model_dir) != 0) {
        err_(err, errsz, "cannot index shards under %s", e->o.model_dir);
        free(e); return NULL;
    }
    K3_PHASE("shard index");

    const int NL = (e->o.layers > 0 && e->o.layers < c->n_layers) ? e->o.layers
                                                                  : c->n_layers;
    /* Layer completeness BEFORE any allocation, as the CLI has always done. */
    int64_t total = 0; int missing = 0;
    for (int L = 0; L < NL; L++) {
        const int64_t n = k3_bind_layer_bytes(&e->st, c, L);
        if (n < 0) { missing++; continue; }
        total += n;
    }
    if (missing) {
        err_(err, errsz, "%d of %d layers are missing tensors in this shard set",
             missing, NL);
        k3_st_close(&e->st); free(e); return NULL;
    }

    e->lay = (K3LayerBind *)calloc((size_t)NL, sizeof(K3LayerBind));
    if (!e->lay) { err_(err, errsz, "out of memory"); k3_st_close(&e->st); free(e); return NULL; }

    if (e->o.trunk_dir) {
        K3_PHASE("model bind");
        if (k3_trunk_open(&e->trunk, e->o.trunk_dir, c,
                          (int64_t)(e->o.trunk_gb * 1e9)) != 0) {
            err_(err, errsz, "cannot open packed trunk at %s", e->o.trunk_dir);
            goto fail_st;
        }
        if (e->trunk.n_layers < NL) {
            err_(err, errsz, "packed trunk has %d layers, need %d",
                 e->trunk.n_layers, NL);
            k3_trunk_close(&e->trunk);
            goto fail_st;
        }
        e->use_trunk = 1;
        e->n_bound = NL;
    } else {
        for (int L = 0; L < NL; L++) {
            if (k3_bind_layer(&e->st, c, L, &e->lay[L]) != 0) {
                err_(err, errsz, "bind failed at layer %d", L);
                goto fail_layers;
            }
            e->n_bound = L + 1;
            if (e->o.verbose && ((L + 1) % 10 == 0 || L + 1 == NL)) {
                printf("  bound %d/%d layers\n", L + 1, NL);
                fflush(stdout);
            }
        }
    }

    if (k3_bind_model(&e->st, c, 1, &e->mb) != 0) {
        err_(err, errsz, "cannot bind embedding/norm/lm_head");
        goto fail_layers;
    }
    if (k3_cache_init(&e->cache, &e->st, c, (int64_t)(e->o.cache_gb * 1e9)) != 0) {
        err_(err, errsz, "expert cache init failed (budget %.1f GB)", e->o.cache_gb);
        goto fail_model;
    }
    K3_PHASE("expert cache init");

    if (e->o.tok_dir) {
        k3_tok_load(&e->tok, e->o.tok_dir);   /* exits loudly on unreadable files */
        e->have_tok = 1;
        K3_PHASE("tokenizer");
    }

    /* ---- sequence buffers, sized by the chunk ---- */
    e->Tbuf = e->o.chunk;
    const int maxb = c->n_layers / c->attn_res_block + 2;
    const int P = c->kda_heads * c->kda_head_dim;
    e->kper = (size_t)P * c->kda_head_dim + (size_t)3 * P * (c->conv_k - 1);

    e->mla_slot = (int *)malloc((size_t)NL * sizeof(int));
    e->n_mla = 0;
    if (e->mla_slot)
        for (int L = 0; L < NL; L++)
            e->mla_slot[L] = k3_is_mla(c, L) ? e->n_mla++ : -1;

    e->h  = (float *)malloc((size_t)e->Tbuf * c->hidden * sizeof(float));
    e->br = (float *)malloc((size_t)e->Tbuf * maxb * c->hidden * sizeof(float));
    e->ks = (float *)calloc(e->kper * (size_t)NL, sizeof(float));
    e->lg = (float *)malloc((size_t)c->vocab * sizeof(float));
    e->sc_cap = scratch_need_(e, K3_KV_GROW_MIN);
    e->sc = (float *)malloc(e->sc_cap * sizeof(float));
    if (!e->mla_slot || !e->h || !e->br || !e->ks || !e->lg || !e->sc) {
        err_(err, errsz, "buffer allocation failed");
        goto fail_cache;
    }
    e->drops_base = k3_expert_drops;

    if (e->o.use_gpu >= 0) {
#ifdef K3_USE_CUDA
        K3_PHASE("pre-gpu");
        e->gpu = k3_gpu_open(e, &e->cfg, &e->st,
                             e->use_trunk ? &e->trunk : NULL, &e->cache,
                             &e->mb, e->lay, e->n_bound, e->mla_slot, e->n_mla,
                             e->o.use_gpu, e->o.vram_gb, err, errsz);
        K3_PHASE("gpu open + placement");
        if (!e->gpu) goto fail_cache;
        e->gpu_dev = e->o.use_gpu;
        /* Split-brain, trunkless: the device owns layers [0..span) from its own
         * uploads, so their host-resident copies are pure waste - on the real model
         * that is ~45-55 GB of RAM the host expert cache can use instead. With a
         * packed trunk the host binds lazily per layer and never loads the device's
         * prefix in the first place, so there is nothing to free there. */
        if (!e->use_trunk) {
            const int span = k3_gpu_layers(e->gpu);
            size_t freed = 0;
            for (int L = 0; L < span && L < e->n_bound; L++) {
                freed += e->lay[L].nbytes;
                k3_bind_free(&e->lay[L]);
            }
            if (e->o.verbose && freed)
                printf("split-brain: freed %.1f GB of host copies of the %d "
                       "device-owned layers\n", (double)freed / 1e9, span);
        }
#else
        err_(err, errsz, "--gpu requested but this binary was built without CUDA; "
                         "rebuild with `make gpu` or -DK3_CUDA=ON");
        goto fail_cache;
#endif
    }

    if (e->o.verbose) {
        char b1[32];
        human_((double)total, b1, sizeof b1);
        printf("engine: %d layers %s, %s of trunk, expert cache %.1f GB, "
               "kv %s (%.2f KB/pos), ceiling %d positions%s\n",
               e->n_bound, e->use_trunk ? "streamed" : "resident", b1, e->o.cache_gb,
               e->kv_latent ? "latent" : "expanded",
               (double)e->n_mla * (kv_row_floats_(e) + c->qk_rope) * 4.0 / 1e3,
               e->max_pos, e->gpu_dev >= 0 ? " [GPU]" : "");
    }

    k3_engine_reset(e);
    err_(err, errsz, "");
    return e;

fail_cache:
    k3_cache_free(&e->cache);
fail_model:
    k3_bind_model_free(&e->mb);
fail_layers:
    for (int L = 0; L < e->n_bound; L++) k3_bind_free(&e->lay[L]);
    if (e->use_trunk) k3_trunk_close(&e->trunk);
fail_st:
    free(e->lay);
    k3_st_close(&e->st);
    free(e);
    return NULL;
}

void k3_engine_close(K3Engine *e)
{
    if (!e) return;
#ifdef K3_USE_CUDA
    if (e->gpu) k3_gpu_close(e->gpu);
#endif
    free(e->kvc); free(e->ropec); free(e->mla_slot);
    free(e->h); free(e->br); free(e->ks); free(e->sc); free(e->lg);
    k3_cache_free(&e->cache);
    k3_bind_model_free(&e->mb);
    for (int L = 0; L < e->n_bound; L++) k3_bind_free(&e->lay[L]);
    if (e->use_trunk) k3_trunk_close(&e->trunk);
    free(e->lay);
    k3_st_close(&e->st);
    free(e);
}

const K3Cfg *k3_engine_cfg(const K3Engine *e)      { return &e->cfg; }
struct Tok  *k3_engine_tok(K3Engine *e)            { return e->have_tok ? &e->tok : NULL; }
int   k3_engine_max_positions(const K3Engine *e)   { return e->max_pos; }
int   k3_engine_gpu(const K3Engine *e)             { return e->gpu_dev; }
int   k3_engine_cached(const K3Engine *e)          { return e->cached; }
struct K3Cache *k3_engine_cache(K3Engine *e)       { return &e->cache; }
struct K3Trunk *k3_engine_trunk(K3Engine *e)       { return e->use_trunk ? &e->trunk : NULL; }

void k3_engine_reset(K3Engine *e)
{
    e->cached = 0;
    e->pending = -1;
    e->have_logits = 0;
    memset(e->ks, 0, e->kper * (size_t)e->n_bound * sizeof(float));
    /* The KV slabs need no clearing: positions beyond `cached` are never read, and
     * cached is now 0. Keeping the allocation is what makes reset cheap. */
    memset(&e->st_now, 0, sizeof e->st_now);
    e->drops_base = k3_expert_drops;
#ifdef K3_USE_CUDA
    if (e->gpu) k3_gpu_reset(e->gpu);
#endif
}

/* Shared by the two prefill entry points: chunked walk, logits on the last chunk. */
static int prefill_(K3Engine *e, const int *ids, const float *rows, int n)
{
    if (n <= 0) return 0;
    if (e->pending >= 0 && run_pending_(e, 0) != 0) return -1;
    const double t0 = now_s_();
    int done = 0;
    while (done < n) {
        int T = n - done;
        if (T > e->Tbuf) T = e->Tbuf;
        const int last = (done + T == n);
        if (fwd_(e, ids ? ids + done : NULL,
                 rows ? rows + (size_t)done * e->cfg.hidden : NULL, T, last) != 0)
            return -1;
        done += T;
    }
    e->st_now.prefill_seconds += now_s_() - t0;
    e->st_now.prefill_tokens  += n;
    e->have_logits = 1;
    return 0;
}

int k3_engine_prefill(K3Engine *e, const int *ids, int n)
{
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= e->cfg.vocab) {
            fprintf(stderr, "k3_engine: token id %d outside the vocabulary of %d\n",
                    ids[i], e->cfg.vocab);
            return -1;
        }
    return prefill_(e, ids, NULL, n);
}

int k3_engine_prefill_embed(K3Engine *e, const float *rows, int n)
{
    return prefill_(e, NULL, rows, n);
}

int k3_engine_logits(K3Engine *e, float *logits)
{
    if (e->pending >= 0 && run_pending_(e, 1) != 0) return -1;
    if (!e->have_logits) {
        fprintf(stderr, "k3_engine: no logits available; prefill or accept first\n");
        return -1;
    }
    if (logits) memcpy(logits, e->lg, (size_t)e->cfg.vocab * sizeof(float));
    return 0;
}

int k3_engine_accept(K3Engine *e, int id)
{
    if (id < 0 || id >= e->cfg.vocab) {
        fprintf(stderr, "k3_engine: accepted id %d outside the vocabulary\n", id);
        return -1;
    }
    /* Two accepts without an intervening logits call: the first token still has to
     * pass through the model for its KV/state side effects; its logits are unwanted. */
    if (e->pending >= 0 && run_pending_(e, 0) != 0) return -1;
    e->pending = id;
    e->have_logits = 0;
    return 0;
}

int k3_engine_step(K3Engine *e, float temp, float top_p, uint64_t *rng,
                   float *logits_opt)
{
    if (e->pending >= 0 && run_pending_(e, 1) != 0) return -1;
    if (!e->have_logits) {
        fprintf(stderr, "k3_engine: step before prefill\n");
        return -1;
    }
    if (logits_opt) memcpy(logits_opt, e->lg, (size_t)e->cfg.vocab * sizeof(float));
    const int id = (temp > 0.0f && top_p > 0.0f && rng)
                 ? k3_sample_topp(e->lg, e->cfg.vocab, temp, top_p, rng)
                 : k3_argmax(e->lg, e->cfg.vocab);
    if (id < 0) return -1;
    if (k3_engine_accept(e, id) != 0) return -1;
    return id;
}

void k3_engine_stats(const K3Engine *e, K3EngineStats *s)
{
    *s = e->st_now;
    s->expert_read_gb    = (double)e->cache.bytes_read / 1e9;
    s->expert_io_seconds = e->cache.load_seconds;
    s->expert_requests   = e->cache.hits + e->cache.misses;
    s->expert_evictions  = e->cache.evictions;
    if (e->use_trunk) {
        s->trunk_read_gb    = (double)e->trunk.bytes_read / 1e9;
        s->trunk_io_seconds = e->trunk.load_seconds;
    }
    s->expert_drops = k3_expert_drops - e->drops_base;
}

/* ------------------------------------------------------------------ sampling ---- */
int k3_argmax(const float *logits, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[b]) b = i;
    return b;
}

/* xorshift64*, the caller owns the state so a seed reproduces a run exactly. */
static inline uint64_t rng_next_(uint64_t *s)
{
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ull;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

/* Temperature then nucleus. Sampling is OPT-IN precisely because greedy decoding is
 * what makes output identical across memory budgets, a property the test-suite
 * depends on (docs/ROADMAP.md item 5); temp <= 0 or top_p <= 0 degrade to greedy.
 *
 * The implementation sorts only the candidate set it needs: logits are scanned for
 * the max, rescaled by 1/temp, softmaxed in double, then candidates are selected by
 * repeated max until the cumulative probability clears top_p. topk-by-repeated-max is
 * O(k*n) like the router's, and k stays small for any realistic top_p. */
int k3_sample_topp(const float *logits, int n, float temp, float top_p, uint64_t *rng)
{
    if (n <= 0) return -1;   /* also keeps (size_t)n below from going enormous */
    if (temp <= 0.0f || top_p <= 0.0f || !rng) return k3_argmax(logits, n);
    if (top_p > 1.0f) top_p = 1.0f;

    float m = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > m) m = logits[i];
    const double inv_t = 1.0 / (double)temp;

    double z = 0.0;
    for (int i = 0; i < n; i++) z += exp(((double)logits[i] - m) * inv_t);

    /* Select the nucleus by repeated max. 256 candidates cover top_p 0.999 for any
     * realistically peaked distribution; if the mass has not cleared by then, sample
     * the collected set anyway, which errs toward the HEAD of the distribution,
     * never the tail. */
    enum { CAND = 256 };
    int    idx[CAND];
    double pr[CAND];
    double got = 0.0;
    int    nc = 0;
    unsigned char *taken = (unsigned char *)calloc((size_t)n, 1);
    if (!taken) return k3_argmax(logits, n);
    while (nc < CAND && got < (double)top_p) {
        int best = -1; float bv = -INFINITY;
        for (int i = 0; i < n; i++)
            if (!taken[i] && logits[i] > bv) { bv = logits[i]; best = i; }
        if (best < 0) break;
        taken[best] = 1;
        idx[nc] = best;
        pr[nc]  = exp(((double)logits[best] - m) * inv_t) / z;
        got += pr[nc];
        nc++;
    }
    free(taken);
    if (nc == 0) return k3_argmax(logits, n);

    const double r = (double)(rng_next_(rng) >> 11) / 9007199254740992.0 * got;
    double acc = 0.0;
    for (int i = 0; i < nc; i++) {
        acc += pr[i];
        if (r <= acc) return idx[i];
    }
    return idx[nc - 1];
}
