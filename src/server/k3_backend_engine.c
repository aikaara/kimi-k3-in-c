/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_backend_engine.c - the production K3ServeBackend: a thin vtable over the real
 * engine (k3_engine.h) plus, optionally, the MoonViT-V2 tower (k3_vit.h).
 *
 * This is the ONLY file in the serving layer that links the engine objects. The API
 * and HTTP code above it speak only to the vtable in k3_backend.h, so the unit test
 * swaps in a scripted fake and needs none of the 100 GB machinery. Every forwarder
 * here is one line by design: the seam mirrors k3_engine.h exactly, so there is no
 * behaviour to get wrong between the two, only plumbing.
 *
 * VISION WIRING
 *   When vision_model_dir is non-NULL the backend opens its OWN safetensors index
 *   over that directory and builds a K3Vit from the checkpoint's vision_config. It
 *   is a separate index from the one the engine holds internally because the engine
 *   does not expose its own, and a vision tower is ~0.9 GB - a rounding error against
 *   the model. vit_ntokens() returns -1 when no tower was opened, which is the
 *   agreed "no vision in this serve" signal the API layer turns into a clean 400.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3_backend.h"
#include "k3_chat.h"
#include "k3_engine.h"
#include "k3_st.h"
#include "k3_vit.h"

typedef struct {
    K3Engine *eng;
    K3St     *vst;        /* vision-tower index, or NULL           */
    K3Vit    *vit;        /* the tower, or NULL                    */
    K3VitCfg  vcfg;
} EngCtx;

static struct Tok *be_tok(K3ServeBackend *b)
{ return k3_engine_tok(((EngCtx *)b->ctx)->eng); }

static int be_chat_ids(K3ServeBackend *b, K3ChatIds *ids, char *err, size_t errsz)
{
    struct Tok *t = k3_engine_tok(((EngCtx *)b->ctx)->eng);
    if (!t) { snprintf(err, errsz, "no tokenizer loaded"); return -1; }
    return k3_chat_ids(t, ids, err, errsz);
}

static int be_max_positions(K3ServeBackend *b)
{ return k3_engine_max_positions(((EngCtx *)b->ctx)->eng); }

static int be_hidden(K3ServeBackend *b)
{ return k3_engine_cfg(((EngCtx *)b->ctx)->eng)->hidden; }

static int be_vocab(K3ServeBackend *b)
{ return k3_engine_cfg(((EngCtx *)b->ctx)->eng)->vocab; }

static void be_reset(K3ServeBackend *b)          { k3_engine_reset(((EngCtx *)b->ctx)->eng); }
static int  be_prefill(K3ServeBackend *b, const int *ids, int n)
{ return k3_engine_prefill(((EngCtx *)b->ctx)->eng, ids, n); }
static int  be_prefill_embed(K3ServeBackend *b, const float *rows, int n)
{ return k3_engine_prefill_embed(((EngCtx *)b->ctx)->eng, rows, n); }
static int  be_logits(K3ServeBackend *b, float *out)
{ return k3_engine_logits(((EngCtx *)b->ctx)->eng, out); }
static int  be_accept(K3ServeBackend *b, int id)
{ return k3_engine_accept(((EngCtx *)b->ctx)->eng, id); }
static int  be_step(K3ServeBackend *b, float temp, float top_p, uint64_t *rng)
{ return k3_engine_step(((EngCtx *)b->ctx)->eng, temp, top_p, rng, NULL); }

static int be_vit_ntokens(K3ServeBackend *b, int w, int h)
{
    EngCtx *c = (EngCtx *)b->ctx;
    if (!c->vit) return -1;                 /* the "no vision" signal */
    return k3_vit_ntokens(&c->vcfg, w, h);
}
static int be_vit_encode(K3ServeBackend *b, const unsigned char *rgb, int w, int h,
                         float *out, char *err, size_t errsz)
{
    EngCtx *c = (EngCtx *)b->ctx;
    if (!c->vit) { snprintf(err, errsz, "this server was started without vision"); return -1; }
    return k3_vit_encode(c->vit, rgb, w, h, out, err, errsz);
}

K3ServeBackend *k3_backend_engine_open(const K3EngineOpts *eo,
                                       const char *vision_model_dir,
                                       char *err, size_t errsz)
{
    EngCtx *c = (EngCtx *)calloc(1, sizeof *c);
    K3ServeBackend *b = (K3ServeBackend *)calloc(1, sizeof *b);
    if (!c || !b) { snprintf(err, errsz, "out of memory"); free(c); free(b); return NULL; }

    c->eng = k3_engine_open(eo, err, errsz);
    if (!c->eng) { free(c); free(b); return NULL; }

    if (vision_model_dir) {
        char cfgpath[4096];
        snprintf(cfgpath, sizeof cfgpath, "%s/config.json", vision_model_dir);
        if (k3_vit_cfg_load(&c->vcfg, cfgpath, err, errsz) != 0) {
            /* Vision is best-effort: a checkpoint without a vision_config is a
             * text-only model, not a fatal error. Log and continue text-only. */
            fprintf(stderr, "k3_backend: no usable vision_config (%s); serving "
                            "text-only\n", err);
        } else {
            c->vst = (K3St *)calloc(1, sizeof *c->vst);
            if (c->vst && k3_st_open(c->vst, vision_model_dir) == 0) {
                c->vit = k3_vit_open(c->vst, &c->vcfg, err, errsz);
                if (!c->vit)
                    fprintf(stderr, "k3_backend: vision tower failed to bind (%s); "
                                    "serving text-only\n", err);
            }
        }
    }

    b->ctx = c;
    b->tok = be_tok; b->chat_ids = be_chat_ids;
    b->max_positions = be_max_positions; b->hidden = be_hidden; b->vocab = be_vocab;
    b->reset = be_reset; b->prefill = be_prefill; b->prefill_embed = be_prefill_embed;
    b->logits = be_logits; b->accept = be_accept; b->step = be_step;
    b->vit_ntokens = be_vit_ntokens; b->vit_encode = be_vit_encode;
    return b;
}

void k3_backend_engine_close(K3ServeBackend *b)
{
    if (!b) return;
    EngCtx *c = (EngCtx *)b->ctx;
    if (c) {
        if (c->vit) k3_vit_close(c->vit);
        if (c->vst) { k3_st_close(c->vst); free(c->vst); }
        if (c->eng) k3_engine_close(c->eng);
        free(c);
    }
    free(b);
}
