/* SPDX-License-Identifier: Apache-2.0 */
/* k3_vit_bind.c - resolve and load the MoonViT-V2 tensors from a shard index.
 *
 * The vision tower sits OUTSIDE the language_model.* namespace the text path
 * binds, and the released checkpoint's exact spelling is not yet attested. So
 * every tensor is looked up through a candidate TABLE: a prefix (tried once,
 * against the patch embedding) and per-tensor suffix candidates, in a fixed
 * order. The FIRST candidate of everything is the canonical naming the synthetic
 * fixture writes, so the fixture test exercises this resolution path, not a
 * bypass of it. An unresolvable tensor is a clean error that lists every name
 * tried -- never a silent zero-filled weight (see k3_st_find's warning).
 *
 * SHAPE IS PART OF RESOLUTION. A candidate matches only when its name exists AND
 * its element count (and, for matrices, its leading dimension) agree with what
 * the engine will stride over. This is not pedantry: the two MLP layer names in
 * the wild collide ("mlp.fc1.weight" is the FIRST layer in fc1/fc2 checkpoints
 * and the SECOND in fc0/fc1 ones), and only the [inter][hidden] versus
 * [hidden][inter] shape tells them apart. A binder that matched on name alone
 * would wire the MLP backwards and produce plausible rows. (When mlp_inter ==
 * hidden the shapes tie and this defence is void; the real tower's 4to1-ish MLP
 * ratio keeps it live, and the fixture's does too.)
 *
 * Same storage discipline as k3_bind.c: large matrices keep the checkpoint's own
 * bf16 bytes and are read through k3_mmw; norm gains, the position grid and the
 * optional projector biases widen to fp32 because they are consumed elementwise.
 * The tag is ONE field on K3Vit, so if any matrix is not BF16 the whole model
 * falls back to fp32 wholesale -- a mixed model cannot be described, and the
 * fixture (all F32) takes exactly that path.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3_vit_internal.h"

#define VMAXC   4      /* candidates per tensor */
#define VNAME 224

typedef struct {
    char            name[VNAME];   /* the candidate that resolved            */
    const K3Tensor *t;
    const void    **dest;
    int             narrow;        /* 1 = matrix, keeps bf16 when possible   */
    size_t          off;
} VSlot;

typedef struct {
    const K3St *st;
    VSlot      *s;
    int         n, cap;
    char       *err;
    size_t      errsz;
    int         bad;
    int         non_bf16_matrix;   /* forces the wholesale fp32 fallback     */
} VB;

static void vb_errf(VB *B, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    if (B->err && B->errsz) {
        size_t n = strlen(B->err);
        if (n < B->errsz - 1) {
            va_start(ap, fmt);
            vsnprintf(B->err + n, B->errsz - n, fmt, ap);
            va_end(ap);
        }
    }
}

/* Does this tensor fit the slot? numel must equal want, and when rows > 0 a
 * tensor stored with explicit dimensions must lead with them (a rank-1 blob of
 * the right total is accepted: it carries no contradicting shape). Rank 4 covers
 * a conv-style patch embedding [hidden][3][p][p], whose flattening IS the
 * channel-planar layout the encoder gathers. */
static int fits(const K3Tensor *t, int64_t want, int64_t rows)
{
    if (k3_st_numel(t) != want) return 0;
    if (rows > 0 && t->ndim >= 2 && t->shape[0] != rows) return 0;
    return 1;
}

/* Try the candidates in order; push the first that fits. Absent AND present-but-
 * wrong-shape both move on to the next candidate, and if none fits the error
 * names every candidate with what was found under it. */
static void vres(VB *B, const void **dest, int narrow, int64_t want, int64_t rows,
                 const char *what, int nc, const char *cand[])
{
    if (B->n >= B->cap) { vb_errf(B, "k3_vit_bind: slot table overflow\n"); B->bad++; return; }
    for (int i = 0; i < nc; i++) {
        const K3Tensor *t = k3_st_find(B->st, cand[i]);
        if (!t || !fits(t, want, rows)) continue;
        VSlot *s = &B->s[B->n++];
        snprintf(s->name, sizeof s->name, "%s", cand[i]);
        s->t = t; s->dest = dest; s->narrow = narrow; s->off = 0;
        if (narrow) {
            if (t->dtype != K3_DT_BF16 && t->dtype != K3_DT_F32) {
                vb_errf(B, "k3_vit_bind: %s has dtype %d, expected BF16 or F32\n",
                        cand[i], (int)t->dtype);
                B->bad++;
            }
            if (t->dtype != K3_DT_BF16) B->non_bf16_matrix = 1;
        } else if (t->dtype == K3_DT_U8) {
            /* A U8 "norm gain" would widen to raw byte VALUES and look plausible. */
            vb_errf(B, "k3_vit_bind: %s is U8; a vector consumed elementwise cannot "
                       "be quantised\n", cand[i]);
            B->bad++;
        }
        return;
    }
    B->bad++;
    if (rows > 0)
        vb_errf(B, "k3_vit_bind: cannot resolve %s (want %lld elems, leading dim %lld)."
                   " Tried:\n", what, (long long)want, (long long)rows);
    else
        vb_errf(B, "k3_vit_bind: cannot resolve %s (want %lld elems). Tried:\n",
                what, (long long)want);
    for (int i = 0; i < nc; i++) {
        const K3Tensor *t = k3_st_find(B->st, cand[i]);
        if (!t) vb_errf(B, "    %s (absent)\n", cand[i]);
        else    vb_errf(B, "    %s (present, %lld elems, wrong shape)\n",
                        cand[i], (long long)k3_st_numel(t));
    }
}

static size_t align8(size_t x) { return (x + 7u) & ~(size_t)7u; }

/* Probe a prefix list with a suffix list; returns the index of the first prefix
 * under which ANY suffix exists, or -1. Prefix resolution happens ONCE, against
 * the probe tensor, and every other tensor then uses that prefix: a checkpoint
 * that mixed prefixes would be malformed, and per-tensor prefix search would
 * quietly paper over exactly that. */
static int vprefix(const K3St *st, const char **prefixes, int np,
                   const char **suffixes, int ns)
{
    char nm[VNAME];
    for (int i = 0; i < np; i++)
        for (int j = 0; j < ns; j++) {
            snprintf(nm, sizeof nm, "%s%s", prefixes[i], suffixes[j]);
            if (k3_st_find(st, nm)) return i;
        }
    return -1;
}

int k3_vit_bind(K3Vit *v, const K3St *st, char *err, size_t errsz)
{
    const K3VitCfg *c = &v->cfg;
    const int64_t hid = c->hidden, inter = c->mlp_inter;
    const int64_t pp3 = 3LL * c->patch * c->patch;
    const int64_t mvw = (int64_t)c->merge * c->merge * hid;

    if (err && errsz) err[0] = 0;

    const int nslots = 8 + c->depth * 6;
    VB B; memset(&B, 0, sizeof B);
    B.st = st; B.err = err; B.errsz = errsz;
    B.s = (VSlot *)calloc((size_t)nslots, sizeof(VSlot));
    B.cap = nslots;
    if (!B.s) { vb_errf(&B, "k3_vit_bind: out of memory\n"); return -1; }

    /* ---- prefixes, resolved once ---- */
    static const char *tower_pre[] = { "vision_tower.", "model.vision_tower.", "vit." };
    static const char *patch_sufs[] = { "patch_embed.proj.weight", "patch_embed.weight",
                                        "embeddings.patch_embedding.weight" };
    static const char *proj_pre[] = { "projector.", "multi_modal_projector.",
                                      "model.multi_modal_projector." };
    static const char *proj_sufs[] = { "linear_1.weight", "fc1.weight" };

    int tp = vprefix(st, tower_pre, 3, patch_sufs, 3);
    if (tp < 0) {
        vb_errf(&B, "k3_vit_bind: no vision tower found. Probed the patch embedding "
                    "under prefixes:\n");
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                vb_errf(&B, "    %s%s\n", tower_pre[i], patch_sufs[j]);
        free(B.s);
        return -1;
    }
    int pj = vprefix(st, proj_pre, 3, proj_sufs, 2);
    if (pj < 0) {
        vb_errf(&B, "k3_vit_bind: no projector found. Probed linear_1 under:\n");
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++)
                vb_errf(&B, "    %s%s\n", proj_pre[i], proj_sufs[j]);
        free(B.s);
        return -1;
    }
    const char *TP = tower_pre[tp], *PP = proj_pre[pj];

    char c0[VNAME], c1[VNAME], c2[VNAME], c3[VNAME];
    const char *cand[VMAXC] = { c0, c1, c2, c3 };

    /* ---- patch embedding: [hidden][3*p*p] (or the conv-shaped equivalent) ---- */
    snprintf(c0, VNAME, "%spatch_embed.proj.weight", TP);
    snprintf(c1, VNAME, "%spatch_embed.weight", TP);
    snprintf(c2, VNAME, "%sembeddings.patch_embedding.weight", TP);
    vres(&B, &v->patch_w, 1, hid * pp3, hid, "patch embedding", 3, cand);

    /* ---- learned absolute position grid: P0 x P0 x hidden, P0 from the tensor
     * itself (init_pos_emb_height in the lineage config; deriving it from the
     * shape means one less field to refuse on). Resolved by hand because the
     * expected element count is not known until the tensor is seen. ---- */
    {
        static const char *pos_sufs[] = { "patch_embed.pos_emb", "pos_embed",
                                          "embeddings.position_embedding.weight" };
        const K3Tensor *pt = NULL;
        char pname[VNAME] = "";
        for (int i = 0; i < 3 && !pt; i++) {
            snprintf(pname, sizeof pname, "%s%s", TP, pos_sufs[i]);
            const K3Tensor *t = k3_st_find(st, pname);
            if (!t) continue;
            const int64_t numel = k3_st_numel(t);
            if (numel % hid) {
                vb_errf(&B, "k3_vit_bind: %s has %lld elems, not a multiple of "
                            "hidden %lld\n", pname, (long long)numel, (long long)hid);
                B.bad++;
                break;
            }
            int64_t g2 = numel / hid, g = 1;
            while (g * g < g2) g++;
            if (g * g != g2) {
                vb_errf(&B, "k3_vit_bind: %s holds %lld positions, not a square "
                            "grid\n", pname, (long long)g2);
                B.bad++;
                break;
            }
            v->pos_grid = (int)g;
            pt = t;
        }
        if (!pt && !B.bad) {
            B.bad++;
            vb_errf(&B, "k3_vit_bind: cannot resolve position embedding. Tried:\n");
            for (int i = 0; i < 3; i++)
                vb_errf(&B, "    %s%s\n", TP, pos_sufs[i]);
        }
        if (pt) {
            VSlot *s = &B.s[B.n++];
            snprintf(s->name, sizeof s->name, "%s", pname);
            s->t = pt; s->dest = (const void **)&v->pos_emb; s->narrow = 0; s->off = 0;
        }
    }

    /* ---- the 27 (here: depth) blocks ---- */
    for (int L = 0; L < c->depth; L++) {
        char what[64];
        /* Candidate order per block tensor: the canonical "encoder.blocks.N."
         * spelling, the same suffix without "encoder.", then the alternate
         * suffix under the canonical path. */
#define BCAND(f0, f1) do { \
        snprintf(c0, VNAME, "%sencoder.blocks.%d." f0, TP, L); \
        snprintf(c1, VNAME, "%sblocks.%d." f0, TP, L); \
        snprintf(c2, VNAME, "%sencoder.blocks.%d." f1, TP, L); } while (0)

        snprintf(what, sizeof what, "block %d norm1", L);
        BCAND("norm1.weight", "input_layernorm.weight");
        vres(&B, (const void **)&v->blk[L].norm1, 0, hid, 0, what, 3, cand);

        snprintf(what, sizeof what, "block %d wqkv", L);
        BCAND("attn.wqkv.weight", "attn.qkv.weight");
        vres(&B, &v->blk[L].wqkv, 1, 3 * hid * hid, 3 * hid, what, 3, cand);

        snprintf(what, sizeof what, "block %d attn out proj", L);
        BCAND("attn.proj.weight", "attn.out_proj.weight");
        vres(&B, &v->blk[L].wo, 1, hid * hid, hid, what, 3, cand);

        snprintf(what, sizeof what, "block %d norm2", L);
        BCAND("norm2.weight", "post_attention_layernorm.weight");
        vres(&B, (const void **)&v->blk[L].norm2, 0, hid, 0, what, 3, cand);

        /* The fc collision the file comment describes: shape decides. */
        snprintf(what, sizeof what, "block %d mlp fc1 (up)", L);
        BCAND("mlp.fc0.weight", "mlp.fc1.weight");
        vres(&B, &v->blk[L].fc1, 1, inter * hid, inter, what, 3, cand);

        snprintf(what, sizeof what, "block %d mlp fc2 (down)", L);
        BCAND("mlp.fc1.weight", "mlp.fc2.weight");
        vres(&B, &v->blk[L].fc2, 1, hid * inter, hid, what, 3, cand);
#undef BCAND
    }

    /* ---- final norm, before the merge. The lineage sometimes hangs this off the
     * projector as pre_norm, so that spelling is the last candidate. ---- */
    snprintf(c0, VNAME, "%sencoder.final_layernorm.weight", TP);
    snprintf(c1, VNAME, "%sfinal_layernorm.weight", TP);
    snprintf(c2, VNAME, "%snorm.weight", TP);
    snprintf(c3, VNAME, "%spre_norm.weight", PP);
    vres(&B, (const void **)&v->final_norm, 0, hid, 0, "final norm", 4, cand);

    /* ---- projector ---- */
    snprintf(c0, VNAME, "%slinear_1.weight", PP);
    snprintf(c1, VNAME, "%sfc1.weight", PP);
    vres(&B, &v->proj_fc1, 1, (int64_t)c->proj_hidden * mvw, c->proj_hidden,
         "projector linear_1", 2, cand);
    snprintf(c0, VNAME, "%slinear_2.weight", PP);
    snprintf(c1, VNAME, "%sfc2.weight", PP);
    vres(&B, &v->proj_fc2, 1, (int64_t)c->out_hidden * c->proj_hidden, c->out_hidden,
         "projector linear_2", 2, cand);

    /* OPTIONAL projector biases: bound when present, NULL when not, never an
     * error either way. The tower has none by report; the lineage projector may. */
    {
        static const char *bias_sufs[2][2] = { { "linear_1.bias", "fc1.bias" },
                                               { "linear_2.bias", "fc2.bias" } };
        const void **bdest[2] = { (const void **)&v->proj_b1, (const void **)&v->proj_b2 };
        const int64_t bwant[2] = { c->proj_hidden, c->out_hidden };
        for (int bi = 0; bi < 2; bi++)
            for (int j = 0; j < 2; j++) {
                char nm[VNAME];
                snprintf(nm, sizeof nm, "%s%s", PP, bias_sufs[bi][j]);
                const K3Tensor *t = k3_st_find(st, nm);
                if (!t) continue;
                if (!fits(t, bwant[bi], 0)) {
                    vb_errf(&B, "k3_vit_bind: %s has %lld elems, expected %lld\n",
                            nm, (long long)k3_st_numel(t), (long long)bwant[bi]);
                    B.bad++;
                    continue;
                }
                VSlot *s = &B.s[B.n++];
                snprintf(s->name, sizeof s->name, "%s", nm);
                s->t = t; s->dest = bdest[bi]; s->narrow = 0; s->off = 0;
                break;
            }
    }

    if (B.bad) { free(B.s); return -1; }

    /* ---- size, allocate, read. One tag for every matrix: if any is not BF16,
     * ALL load as fp32 (k3_bind_layer's wholesale rule, same reason). ---- */
    const int use_bf16 = !B.non_bf16_matrix;
    size_t off = 0;
    for (int i = 0; i < B.n; i++) {
        VSlot *s = &B.s[i];
        off = align8(off);
        s->off = off;
        off += (size_t)k3_st_numel(s->t) * ((s->narrow && use_bf16) ? 2u : 4u);
    }
    v->blob = malloc(off ? off : 1);
    if (!v->blob) {
        vb_errf(&B, "k3_vit_bind: cannot allocate %.1f MB for the tower\n",
                (double)off / 1e6);
        free(B.s);
        return -1;
    }
    v->nbytes = off;
    v->wdt = use_bf16 ? K3_WBF16 : K3_WF32;

    for (int i = 0; i < B.n; i++) {
        VSlot *s = &B.s[i];
        void *dst = (unsigned char *)v->blob + s->off;
        if (s->narrow && use_bf16) {
            if (k3_st_read(st, s->t, dst) != s->t->nbytes) {
                vb_errf(&B, "k3_vit_bind: short read of %s\n", s->name);
                free(B.s);
                return -1;
            }
        } else {
            if (k3_st_read_f32(st, s->t, (float *)dst) != k3_st_numel(s->t)) {
                vb_errf(&B, "k3_vit_bind: short read of %s\n", s->name);
                free(B.s);
                return -1;
            }
        }
        *s->dest = dst;
    }
    free(B.s);
    return 0;
}
