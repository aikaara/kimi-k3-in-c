/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_engine.h - the Kimi K3 engine as a linkable library.
 *
 * WHY THIS EXISTS
 *   Until now the only consumer of the engine was the k3 CLI, so setup, prefill and
 *   the decode loop lived inline in src/cli/k3_run.c. Serving needs the same machinery
 *   behind a call boundary: open once, then run many sequences against the same bound
 *   weights, streaming one token at a time. This header is that boundary. The CLI is
 *   now a thin client of it, so there is exactly one decode loop to keep correct.
 *
 * WHAT IT GUARANTEES
 *   - The CPU path through this API is the SAME code the gates validate: same kernels,
 *     same forward, same greedy argmax when sampling is disabled. Gate 3 equivalence
 *     (incremental == full recompute) is unchanged.
 *   - One K3Engine holds ONE bound model and ONE active sequence. Concurrent decode of
 *     several sequences is a scheduler's job, not this struct's; the server serialises.
 *   - Every context ceiling is computed from the checkpoint's own config
 *     (max_position_embeddings), not from a compile-time constant. The old
 *     K3_MAX_PROMPT / K3_MAX_GEN macros survive only as CLI sanity defaults.
 *
 * KV MODES
 *   K3_KV_EXPANDED is the historical layout: expanded per-head keys and values, fp32,
 *   ~2.37 MB per position across the 24 MLA layers. It is bit-identical to the gated
 *   path and remains the default for the CLI.
 *
 *   K3_KV_LATENT caches the 512-float compressed latent plus the 64 shared rope values
 *   per MLA layer, ~55 KB per position over 24 layers, 43x smaller. Attention is
 *   computed in the latent space with the kv_b expansion ABSORBED into the query and
 *   output sides, which is algebraically identical but floating-point reassociated, so
 *   it is gated by tolerance and by greedy-token equality on the tiny oracle rather
 *   than bit equality. It is what makes million-token serving a memory question
 *   (~55 GB fp32 at 1M positions) instead of an impossibility (2.37 TB expanded).
 */
#ifndef K3_ENGINE_H
#define K3_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#include "k3.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct K3Engine K3Engine;
struct Tok;   /* src/tokenizer/k3_tok.h; forward-declared so id-only users need not include it */

typedef enum {
    K3_KV_EXPANDED = 0,   /* per-head k/v, fp32. Bit-identical to the gates. Default. */
    K3_KV_LATENT   = 1    /* compressed latent + shared rope. 43x smaller, tolerance-gated. */
} K3KvMode;

typedef struct {
    const char *model_dir;    /* REQUIRED: directory holding the .safetensors shards   */
    const char *cfg_path;     /* NULL -> <model_dir>/config.json                       */
    const char *trunk_dir;    /* packed trunk dir; NULL loads the trunk fully resident */
    const char *tok_dir;      /* tiktoken.model dir; NULL runs id-in/id-out only       */
    double      trunk_gb;     /* pinned-layer + ring budget (ignored without trunk_dir)*/
    double      cache_gb;     /* routed-expert LRU budget                              */
    int         layers;       /* bind only the first N layers; <= 0 means all          */
    int         max_positions;/* context ceiling; 0 -> config max_position_embeddings  */
    K3KvMode    kv_mode;
    int         chunk;        /* prefill chunk size in tokens; 0 -> 512                */
    int         use_gpu;      /* CUDA device ordinal, or -1 for CPU. Requires a build
                               * with K3_USE_CUDA; otherwise open() fails loudly.      */
    double      vram_gb;      /* GPU weight+cache budget; 0 -> free VRAM minus 2 GB    */
    int         no_mem_guard; /* skip the MemAvailable refusal (tests, cgroup runs)    */
    int         verbose;      /* print the load/plan banner the CLI has always printed */
} K3EngineOpts;

/* Fill opts with the defaults above. Always call this first; new fields default sane. */
void k3_engine_opts_default(K3EngineOpts *o);

/* Open a model: index shards, read config, bind or arm streaming, init the expert
 * cache, optionally load the tokenizer and the GPU backend. Returns NULL on failure
 * with a human-readable reason in err (always NUL-terminated). */
K3Engine *k3_engine_open(const K3EngineOpts *opts, char *err, size_t errsz);
void      k3_engine_close(K3Engine *e);

/* ---- introspection ---- */
const K3Cfg *k3_engine_cfg(const K3Engine *e);
struct Tok  *k3_engine_tok(K3Engine *e);          /* NULL when no tok_dir was given   */
int          k3_engine_max_positions(const K3Engine *e);
int          k3_engine_gpu(const K3Engine *e);    /* device ordinal or -1             */

/* The underlying expert cache and streamed trunk, for the CLI's detailed reporting
 * (k3_cache_report, trace dumps). trunk is NULL when the trunk is resident. These are
 * windows into engine-owned state: read, never free. */
struct K3Cache;
struct K3Trunk;
struct K3Cache *k3_engine_cache(K3Engine *e);
struct K3Trunk *k3_engine_trunk(K3Engine *e);

/* ---- sequence lifecycle -----------------------------------------------------------
 * A sequence is: reset, then one or more prefill calls, then decode steps. cached()
 * reports the number of positions currently held. reset() clears the KDA state, the
 * ShortConv history, the KV cache and the position counter; it does NOT touch weights,
 * so it is cheap and is how a server begins each request. */
void k3_engine_reset(K3Engine *e);
int  k3_engine_cached(const K3Engine *e);

/* Feed prompt tokens. Internally chunked (opts.chunk) so a long prompt runs in fixed
 * memory: attention in the 24 MLA layers is quadratic per chunk but linear across
 * chunks against the KV cache, which is what makes >32k prompts complete at all.
 * Returns 0, or -1 with the engine unusable for this sequence (reset() recovers). */
int  k3_engine_prefill(K3Engine *e, const int *ids, int n);

/* Feed precomputed embedding rows instead of token ids: n rows of cfg->hidden floats.
 * This is the vision splice point: MoonViT-V2 output, after the projector, enters the
 * decoder exactly where embedded text tokens would. Interleave freely with id prefill. */
int  k3_engine_prefill_embed(K3Engine *e, const float *rows, int n);

/* One decode step: run the forward for the LAST fed token and write vocab logits.
 * The caller picks the next id (k3_argmax / k3_sample_topp) and MUST feed it back via
 * k3_engine_accept before the next step so the sequence advances. Splitting select
 * from advance keeps sampling policy out of the engine. Returns 0 on success. */
int  k3_engine_logits(K3Engine *e, float *logits);
int  k3_engine_accept(K3Engine *e, int id);

/* Convenience: logits + selection + accept in one call. Greedy when temp <= 0.
 * Returns the chosen token id, or -1 on failure. */
int  k3_engine_step(K3Engine *e, float temp, float top_p, uint64_t *rng, float *logits_opt);

/* ---- sampling (deliberately outside the engine struct) ---- */
int  k3_argmax(const float *logits, int n);
/* Temperature then nucleus (top-p). rng is an xorshift64* state, caller-owned so runs
 * are reproducible from a seed. temp <= 0 or top_p <= 0 degrade to greedy. */
int  k3_sample_topp(const float *logits, int n, float temp, float top_p, uint64_t *rng);

/* ---- run statistics, for the CLI report and the server's usage fields ---- */
typedef struct {
    double  prefill_seconds, decode_seconds;
    long    prefill_tokens, decode_tokens;
    double  expert_read_gb, trunk_read_gb;
    double  expert_io_seconds, trunk_io_seconds;
    long    expert_drops;         /* non-zero means CORRUPT output; callers must fail */
    uint64_t expert_requests, expert_evictions;
} K3EngineStats;
void k3_engine_stats(const K3Engine *e, K3EngineStats *s);

#ifdef __cplusplus
}
#endif

#endif /* K3_ENGINE_H */
