/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_backend.h - the seam between the serving layer and the engine.
 *
 * WHY A VTABLE
 *   Everything above this line (HTTP, both API dialects, streaming, the queue) is
 *   protocol code that must be testable on a laptop with no checkpoint, no 100 GB of
 *   shards, and no GPU. Everything below it is the engine. This struct is the entire
 *   boundary: k3_api.c calls ONLY these function pointers, so the unit test can drop
 *   in a scripted fake that replays canned token ids while the production binary
 *   wires in k3_backend_engine.c, which delegates 1:1 to k3_engine.h.
 *
 *   The shape deliberately mirrors k3_engine.h (reset / prefill / prefill_embed /
 *   logits / accept / step) rather than inventing a higher-level abstraction, so the
 *   default implementation is a page of one-line forwarders and the fake cannot drift
 *   from the real call sequence.
 *
 * VISION
 *   The two vit_* entries fold the optional MoonViT tower into the same seam.
 *   vit_ntokens() returning a negative value is the "no vision in this serve" signal:
 *   the API layer turns image blocks into a clear 400 instead of ever reaching the
 *   encode path. The engine backend returns real values only when it was opened with
 *   a K3Vit; the test fake always returns -1.
 */
#ifndef K3_BACKEND_H
#define K3_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#include "k3_chat.h"     /* K3ChatIds; struct Tok forward declaration */
#include "k3_engine.h"   /* K3EngineOpts for the default backend's constructor */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct K3ServeBackend K3ServeBackend;

struct K3ServeBackend {
    void *ctx;   /* implementation-owned state */

    /* ---- identity / configuration ---- */
    struct Tok *(*tok)(K3ServeBackend *b);                    /* NULL = no tokenizer */
    int  (*chat_ids)(K3ServeBackend *b, K3ChatIds *ids, char *err, size_t errsz);
    int  (*max_positions)(K3ServeBackend *b);                 /* context ceiling     */
    int  (*hidden)(K3ServeBackend *b);                        /* embed row width     */
    int  (*vocab)(K3ServeBackend *b);                         /* logits width        */

    /* ---- sequence lifecycle (k3_engine.h shapes) ---- */
    void (*reset)(K3ServeBackend *b);
    int  (*prefill)(K3ServeBackend *b, const int *ids, int n);
    int  (*prefill_embed)(K3ServeBackend *b, const float *rows, int n);
    int  (*logits)(K3ServeBackend *b, float *out);
    int  (*accept)(K3ServeBackend *b, int id);
    /* logits + selection + accept; greedy when temp <= 0. Returns the id or -1. */
    int  (*step)(K3ServeBackend *b, float temp, float top_p, uint64_t *rng);

    /* ---- vision (optional) ----
     * vit_ntokens < 0 means this serve has no vision path; the API layer must reject
     * image inputs with a message naming the limitation. */
    int  (*vit_ntokens)(K3ServeBackend *b, int w, int h);
    int  (*vit_encode)(K3ServeBackend *b, const unsigned char *rgb, int w, int h,
                       float *out, char *err, size_t errsz);
};

/* -------------------------------------------------------- default implementation --
 * k3_backend_engine.c: opens a K3Engine (and optionally a K3Vit over the same model
 * directory) and fills the vtable with forwarders. Lives in its own translation unit
 * so binaries that never touch the real engine (the unit test) do not link it and
 * therefore do not need the engine objects at link time.
 *
 * vision_model_dir: NULL disables vision; otherwise the directory holding the
 * checkpoint's config.json and the vision-tower shards (normally the model dir). */
K3ServeBackend *k3_backend_engine_open(const K3EngineOpts *eo,
                                       const char *vision_model_dir,
                                       char *err, size_t errsz);
void            k3_backend_engine_close(K3ServeBackend *b);

#ifdef __cplusplus
}
#endif

#endif /* K3_BACKEND_H */
