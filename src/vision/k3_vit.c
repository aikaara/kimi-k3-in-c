/* SPDX-License-Identifier: Apache-2.0 */
/* k3_vit.c - MoonViT-V2, the Kimi K3 native vision tower and projector, on CPU.
 *
 * WHAT IS PINNED AND WHAT IS INFERRED
 *   The technical report (2.4, Table 1) pins: 27 layers, ~401M parameters, patch 14,
 *   12 attention heads, RMSNorm with NO bias terms in the linear and attention
 *   projections, a pixel-shuffle with 2x2 downsampling before a lightweight MLP
 *   projector, and inputs up to 3584x3584. It does NOT restate the tower's internals.
 *   Where V2 is silent, this file follows the documented MoonViT lineage (Kimi-VL ->
 *   K2.5, which the report says K3's pathway "follows the overall design of").
 *   Every such choice is marked "LINEAGE:" at its point of use and tabulated in
 *   docs/VISION.md. If the released checkpoint contradicts one, the fix belongs at
 *   the marked site, not scattered through the file.
 *
 * VIDEO IS OUT OF SCOPE
 *   The report factorises attention into intra-frame spatial and inter-frame temporal
 *   passes with shared parameters. This file implements the SPATIAL pass over one
 *   image, which is the complete computation for still images. The temporal pass and
 *   temporal pooling would sit between blocks' spatial attention over per-frame token
 *   runs; nothing here precludes adding them, and nothing here implements them.
 *
 * NUMERIC DISCIPLINE
 *   Same contract as k3_ops.c: -ffp-contract=off, no -ffast-math, double
 *   accumulators everywhere a reduction happens (dot products, softmax sums,
 *   RMSNorm via k3_rmsnorm). Matmuls go through k3_mmw so the fixture (fp32) and a
 *   real checkpoint (bf16) share one code path, and OpenMP parallelism is only ever
 *   over independent outputs, so thread count never changes a result.
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "k3_vit_internal.h"

/* ------------------------------------------------------------ fatal errors ---- */
/* Same reasoning as k3_ops.c: a kernel-internal allocation failure cannot be
 * reported through a void path without leaving a half-written buffer that a caller
 * would consume as a result. Abort loudly instead of decoding garbage. */
static void vit_fatal_oom(const char *what, size_t bytes)
{
    fprintf(stderr,
            "k3_vit: FATAL, could not allocate %zu bytes for %s.\n"
            "    Aborting rather than continuing with an uninitialised buffer.\n",
            bytes, what);
    abort();
}

static void *vit_malloc(const char *what, size_t bytes)
{
    void *p = malloc(bytes);
    if (!p) vit_fatal_oom(what, bytes);
    return p;
}

static int vit_fail(char *err, size_t errsz, const char *fmt, ...)
{
    if (err && errsz) {
        va_list ap; va_start(ap, fmt);
        vsnprintf(err, errsz, fmt, ap);
        va_end(ap);
    }
    return -1;
}

/* ----------------------------------------------------------------- config ---- */
/* The same refuse-rather-than-guess discipline as k3_cfg.h, and for the same
 * reason: a defaulting reader pointed at a config it half understands produces a
 * DIFFERENT tower that still runs and still emits plausible rows. Every missing
 * field is collected and reported together, with the candidate spellings tried.
 *
 * Candidate names: ONE canonical set (first candidate, which is also what the
 * synthetic fixture writes) plus the alternates most likely for a Kimi
 * vision_config, tried in order. The canonical spellings follow the MoonViT
 * (Kimi-VL) config where one exists. */
typedef struct {
    jval *vc;                  /* the vision_config object                        */
    jval *root;                /* the document root, for out_hidden fallbacks     */
    char  missing[1024];       /* accumulated "field (tried: a, b, c)" lines      */
    int   nmissing;
} VitCfgSrc;

static void vcfg_miss(VitCfgSrc *s, const char *what, const char *c0,
                      const char *c1, const char *c2)
{
    size_t n = strlen(s->missing);
    snprintf(s->missing + n, sizeof s->missing - n, "    %s (tried: %s%s%s%s%s)\n",
             what, c0, c1 ? ", " : "", c1 ? c1 : "", c2 ? ", " : "", c2 ? c2 : "");
    s->nmissing++;
}

static jval *vcfg_find(VitCfgSrc *s, const char *c0, const char *c1, const char *c2)
{
    const char *names[3] = { c0, c1, c2 };
    for (int i = 0; i < 3; i++) {
        if (!names[i]) continue;
        jval *v = json_get(s->vc, names[i]);
        if (v) return v;
    }
    return NULL;
}

static int vcfg_i(VitCfgSrc *s, const char *what,
                  const char *c0, const char *c1, const char *c2)
{
    jval *v = vcfg_find(s, c0, c1, c2);
    if (!v || v->t != J_NUM) { vcfg_miss(s, what, c0, c1, c2); return 0; }
    return (int)v->num;
}

static float vcfg_f(VitCfgSrc *s, const char *what,
                    const char *c0, const char *c1, const char *c2)
{
    jval *v = vcfg_find(s, c0, c1, c2);
    if (!v || v->t != J_NUM) { vcfg_miss(s, what, c0, c1, c2); return 0.0f; }
    return (float)v->num;
}

static void vcfg_f3(VitCfgSrc *s, float out[3], const char *what,
                    const char *c0, const char *c1)
{
    jval *v = vcfg_find(s, c0, c1, NULL);
    if (!v || v->t != J_ARR || v->len != 3) { vcfg_miss(s, what, c0, c1, NULL); return; }
    for (int i = 0; i < 3; i++) {
        if (v->kids[i]->t != J_NUM) { vcfg_miss(s, what, c0, c1, NULL); return; }
        out[i] = (float)v->kids[i]->num;
    }
}

/* merge ships either as a scalar or as a [2,2]-style kernel array; a non-square
 * kernel has no meaning for this pixel-shuffle and is refused. */
static int vcfg_merge(VitCfgSrc *s, char *err, size_t errsz, int *bad)
{
    jval *v = vcfg_find(s, "merge_kernel_size", "spatial_merge_size", "merge");
    if (!v) { vcfg_miss(s, "merge", "merge_kernel_size", "spatial_merge_size", "merge"); return 0; }
    if (v->t == J_NUM) return (int)v->num;
    if (v->t == J_ARR && v->len == 2 &&
        v->kids[0]->t == J_NUM && v->kids[1]->t == J_NUM) {
        if ((int)v->kids[0]->num != (int)v->kids[1]->num) {
            vit_fail(err, errsz, "merge_kernel_size [%d,%d] is not square; the 2x2 "
                     "pixel-shuffle has no meaning for it",
                     (int)v->kids[0]->num, (int)v->kids[1]->num);
            *bad = 1;
            return 0;
        }
        return (int)v->kids[0]->num;
    }
    vcfg_miss(s, "merge", "merge_kernel_size", "spatial_merge_size", "merge");
    return 0;
}

int k3_vit_cfg_load(K3VitCfg *c, const char *config_json_path, char *err, size_t errsz)
{
    memset(c, 0, sizeof *c);

    FILE *f = fopen(config_json_path, "rb");
    if (!f) return vit_fail(err, errsz, "cannot open %s", config_json_path);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return vit_fail(err, errsz, "seek failed on %s", config_json_path); }
    long n = ftell(f);
    if (n < 0 || n > (1L << 28)) {
        fclose(f);
        return vit_fail(err, errsz, "%s: implausible config size %ld", config_json_path, n);
    }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return vit_fail(err, errsz, "seek failed on %s", config_json_path); }
    char *txt = (char *)vit_malloc("config text", (size_t)n + 1);
    size_t got = fread(txt, 1, (size_t)n, f);
    fclose(f);
    txt[got] = 0;

    char *arena = NULL;
    jval *root = json_parse(txt, &arena);
    free(txt);
    if (!root) return vit_fail(err, errsz, "%s: not valid JSON", config_json_path);

    VitCfgSrc s; memset(&s, 0, sizeof s);
    s.root = root;
    /* The released config nests the block under "vision_config"; a file that IS the
     * vision_config (the fixture's bad-config variant, a hand-extracted block) is
     * also accepted by treating the root as the block itself. */
    s.vc = json_get(root, "vision_config");
    if (!s.vc) s.vc = root;

    c->depth      = vcfg_i(&s, "depth",             "depth", "num_hidden_layers", NULL);
    c->hidden     = vcfg_i(&s, "hidden_size",       "hidden_size", "embed_dim", NULL);
    c->heads      = vcfg_i(&s, "num_attention_heads","num_attention_heads", "num_heads", NULL);
    c->mlp_inter  = vcfg_i(&s, "intermediate_size", "intermediate_size", "mlp_dim", NULL);
    c->patch      = vcfg_i(&s, "patch_size",        "patch_size", "patch", NULL);
    int merge_bad = 0;
    c->merge      = vcfg_merge(&s, err, errsz, &merge_bad);
    if (merge_bad) { free(arena); return -1; }
    c->proj_hidden = vcfg_i(&s, "projector_hidden_size",
                            "projector_hidden_size", "projector_intermediate_size", NULL);
    c->max_side   = vcfg_i(&s, "max_side",          "max_side", "max_image_size", "image_size");
    c->rms_eps    = vcfg_f(&s, "rms_norm_eps",      "rms_norm_eps", "layer_norm_eps", NULL);
    vcfg_f3(&s, c->mean, "image_mean", "image_mean", "mean");
    vcfg_f3(&s, c->std,  "image_std",  "image_std",  "std");

    /* out_hidden is the LLM width the projector emits. It is a property of the
     * text model, so the vision_config spelling is tried first and the text
     * config's own hidden_size is the fallback -- the one place this loader looks
     * outside the vision block, and only ever at a field the text path also
     * refuses to default. */
    jval *oh = vcfg_find(&s, "projector_output_size", "projector_output_dim", NULL);
    if (!oh) {
        jval *tc = json_get(root, "text_config");
        if (tc) oh = json_get(tc, "hidden_size");
        if (!oh && s.vc != root) oh = json_get(root, "hidden_size");
    }
    if (!oh || oh->t != J_NUM) {
        vcfg_miss(&s, "out_hidden", "projector_output_size", "projector_output_dim",
                  "text_config.hidden_size");
    } else {
        c->out_hidden = (int)oh->num;
    }

    if (s.nmissing) {
        vit_fail(err, errsz,
                 "%s vision_config is missing %d required field(s):\n%s"
                 "  refusing to substitute defaults: a config this reader cannot fully\n"
                 "  understand would silently produce a DIFFERENT tower.",
                 config_json_path, s.nmissing, s.missing);
        free(arena);
        return -1;
    }
    free(arena);

    /* ---- structural checks: a config that parses but cannot describe this
     * architecture fails HERE, not 27 layers into a forward pass. ---- */
    if (c->depth <= 0 || c->hidden <= 0 || c->heads <= 0 || c->mlp_inter <= 0 ||
        c->patch <= 0 || c->merge <= 0 || c->proj_hidden <= 0 || c->out_hidden <= 0)
        return vit_fail(err, errsz, "%s: non-positive dimension in vision_config",
                        config_json_path);
    if (c->hidden % c->heads != 0)
        return vit_fail(err, errsz, "%s: hidden %d is not divisible by heads %d",
                        config_json_path, c->hidden, c->heads);
    /* LINEAGE: 2D rotary embeddings split each head in half, row dims and column
     * dims, and each half rotates in PAIRS, so head_dim must divide by 4. */
    if ((c->hidden / c->heads) % 4 != 0)
        return vit_fail(err, errsz, "%s: head_dim %d is not divisible by 4, which the "
                        "2D rotary split (half row, half column, rotated in pairs) "
                        "requires", config_json_path, c->hidden / c->heads);
    if (c->max_side < c->patch * c->merge)
        return vit_fail(err, errsz, "%s: max_side %d is smaller than one merged "
                        "patch (%d)", config_json_path, c->max_side, c->patch * c->merge);
    for (int i = 0; i < 3; i++)
        if (c->std[i] == 0.0f)
            return vit_fail(err, errsz, "%s: image_std[%d] is zero", config_json_path, i);
    return 0;
}

/* ----------------------------------------------------------- grid snapping ---- */
/* Width and height snap to multiples of patch*merge (28 for the released numbers)
 * so that the patch grid divides evenly by the 2x2 merge; aspect is preserved by a
 * single scale, the longest side is capped at max_side, and each side keeps at
 * least one merged patch. Rounding is floor(x + 0.5), NOT the C library round()
 * or Python's banker's rounding: the two implementations must snap identically or
 * k3_vit_ntokens and the preprocessor disagree about the same image. */
void k3_vit_snap(const K3VitCfg *cfg, int w, int h, int *W, int *H)
{
    const int unit = cfg->patch * cfg->merge;
    const int lng = w > h ? w : h;
    double s = 1.0;
    if (lng > cfg->max_side) s = (double)cfg->max_side / (double)lng;

    int maxu = cfg->max_side / unit;
    if (maxu < 1) maxu = 1;

    int wu = (int)floor((double)w * s / (double)unit + 0.5);
    int hu = (int)floor((double)h * s / (double)unit + 0.5);
    if (wu < 1) wu = 1;
    if (hu < 1) hu = 1;
    if (wu > maxu) wu = maxu;
    if (hu > maxu) hu = maxu;
    *W = wu * unit;
    *H = hu * unit;
}

int k3_vit_ntokens(const K3VitCfg *cfg, int w, int h)
{
    int W, H;
    k3_vit_snap(cfg, w, h, &W, &H);
    const int unit = cfg->patch * cfg->merge;
    return (W / unit) * (H / unit);
}

/* ------------------------------------------------------------- preprocess ---- */
/* RGB8 HWC in, float CHW out (planar: patch gathering walks one channel plane at a
 * time, which is also why the patch-embedding rows are laid out channel-planar).
 *
 * Bilinear resize, align_corners=false convention: src = (dst + 0.5)*in/out - 0.5,
 * the interpolation weight computed BEFORE the index clamp (edge samples then
 * degenerate to the border pixel, which is the standard replicate behaviour).
 * All arithmetic in double; tools/k3_vit_ref.py implements the identical formula,
 * so an identity resize (dims already snapped) reproduces the pixels exactly.
 *
 * Normalisation: (x/255 - mean[c]) / std[c], per channel, from vision_config. */
static void vit_preprocess(const K3VitCfg *cfg, const unsigned char *rgb,
                           int w, int h, int W, int H, float *out)
{
    for (int ch = 0; ch < 3; ch++) {
        const double mean = (double)cfg->mean[ch], sd = (double)cfg->std[ch];
        float *plane = out + (size_t)ch * W * H;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int Y = 0; Y < H; Y++) {
            const double fy = ((double)Y + 0.5) * (double)h / (double)H - 0.5;
            int y0 = (int)floor(fy);
            const double dy = fy - (double)y0;
            int y1 = y0 + 1;
            if (y0 < 0) y0 = 0;
            if (y0 > h - 1) y0 = h - 1;
            if (y1 < 0) y1 = 0;
            if (y1 > h - 1) y1 = h - 1;
            for (int X = 0; X < W; X++) {
                const double fx = ((double)X + 0.5) * (double)w / (double)W - 0.5;
                int x0 = (int)floor(fx);
                const double dx = fx - (double)x0;
                int x1 = x0 + 1;
                if (x0 < 0) x0 = 0;
                if (x0 > w - 1) x0 = w - 1;
                if (x1 < 0) x1 = 0;
                if (x1 > w - 1) x1 = w - 1;
                const double v00 = (double)rgb[((size_t)y0 * w + x0) * 3 + ch];
                const double v01 = (double)rgb[((size_t)y0 * w + x1) * 3 + ch];
                const double v10 = (double)rgb[((size_t)y1 * w + x0) * 3 + ch];
                const double v11 = (double)rgb[((size_t)y1 * w + x1) * 3 + ch];
                const double v = (1.0 - dy) * ((1.0 - dx) * v00 + dx * v01)
                               + dy * ((1.0 - dx) * v10 + dx * v11);
                plane[(size_t)Y * W + X] = (float)((v / 255.0 - mean) / sd);
            }
        }
    }
}

/* ------------------------------------------------------ position embedding ---- */
/* LINEAGE: the MoonViT lineage carries BOTH a learned absolute grid and 2D rotary
 * embeddings. The learned grid ships at a fixed P0 x P0 resolution and is
 * interpolated to the actual patch grid. The lineage interpolates bicubically;
 * BILINEAR is used here (documented deviation, same align_corners=false sampling
 * as the image resize) because the engine has one interpolation kernel and the
 * synthetic gate covers whichever is implemented -- revisit against the real
 * checkpoint. Added AFTER the patch linear, before block 0. */
static void vit_add_pos_emb(const K3Vit *v, float *hbuf, int Hp, int Wp)
{
    const int hid = v->cfg.hidden, P0 = v->pos_grid;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < Hp; r++) {
        const double fy = ((double)r + 0.5) * (double)P0 / (double)Hp - 0.5;
        int y0 = (int)floor(fy);
        const double dy = fy - (double)y0;
        int y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y0 > P0 - 1) y0 = P0 - 1;
        if (y1 < 0) y1 = 0;
        if (y1 > P0 - 1) y1 = P0 - 1;
        for (int cx = 0; cx < Wp; cx++) {
            const double fx = ((double)cx + 0.5) * (double)P0 / (double)Wp - 0.5;
            int x0 = (int)floor(fx);
            const double dx = fx - (double)x0;
            int x1 = x0 + 1;
            if (x0 < 0) x0 = 0;
            if (x0 > P0 - 1) x0 = P0 - 1;
            if (x1 < 0) x1 = 0;
            if (x1 > P0 - 1) x1 = P0 - 1;
            const float *e00 = v->pos_emb + ((size_t)y0 * P0 + x0) * hid;
            const float *e01 = v->pos_emb + ((size_t)y0 * P0 + x1) * hid;
            const float *e10 = v->pos_emb + ((size_t)y1 * P0 + x0) * hid;
            const float *e11 = v->pos_emb + ((size_t)y1 * P0 + x1) * hid;
            float *row = hbuf + ((size_t)r * Wp + cx) * hid;
            for (int k = 0; k < hid; k++) {
                const double e = (1.0 - dy) * ((1.0 - dx) * (double)e00[k] + dx * (double)e01[k])
                               + dy * ((1.0 - dx) * (double)e10[k] + dx * (double)e11[k]);
                row[k] = (float)((double)row[k] + e);
            }
        }
    }
}

/* --------------------------------------------------------------- 2D rotary ---- */
/* LINEAGE: 2D RoPE on q and k, theta 10000, NeoX-style half rotation. With head
 * width d: the first d/2 angle slots pair element i with element i + d/2; the
 * first d/4 angles come from the patch ROW index, the next d/4 from the COLUMN
 * index, each with inv_freq[j] = theta^(-2j/(d/2)), j < d/4. This is the
 * Qwen2-VL / MoonViT vision-rotary construction. Absolute patch indices, no
 * scaling: the tower never sees more than 256 patches per side. */
static void vit_rope_tables(int npos, int rot, double *cosb, double *sinb)
{
    for (int p = 0; p < npos; p++) {
        for (int j = 0; j < rot; j++) {
            const double inv = pow(10000.0, -2.0 * (double)j / (2.0 * (double)rot));
            const double a = (double)p * inv;
            cosb[(size_t)p * rot + j] = cos(a);
            sinb[(size_t)p * rot + j] = sin(a);
        }
    }
}

static void vit_rope_apply(float *x, int d, int rot,
                           const double *rc, const double *rs,
                           const double *cc, const double *cs)
{
    const int half = d / 2;
    for (int i = 0; i < half; i++) {
        const double co = i < rot ? rc[i] : cc[i - rot];
        const double si = i < rot ? rs[i] : cs[i - rot];
        const float a = x[i], b = x[i + half];
        x[i]        = (float)((double)a * co - (double)b * si);
        x[i + half] = (float)((double)b * co + (double)a * si);
    }
}

/* ------------------------------------------------------------------- GELU ---- */
/* LINEAGE: exact erf GELU, not the tanh approximation. The MoonViT lineage tower
 * MLP uses standard GELU (the SiTU-GLU named in the report is the LLM's
 * activation, not the tower's); torch.nn.functional.gelu defaults to the exact
 * form, and the reference uses that default. */
static inline float vit_gelu(float x)
{
    return (float)(0.5 * (double)x * (1.0 + erf((double)x * 0.70710678118654752440)));
}

/* ---------------------------------------------------------------- forward ---- */
int k3_vit_encode_trace(K3Vit *v, const unsigned char *rgb, int w, int h,
                        float *out, K3VitTrace *tr, char *err, size_t errsz)
{
    if (!rgb || !out) return vit_fail(err, errsz, "k3_vit_encode: NULL buffer");
    if (w < 1 || h < 1) return vit_fail(err, errsz, "k3_vit_encode: %dx%d image", w, h);

    const K3VitCfg *c = &v->cfg;
    const int p = c->patch, m = c->merge, hid = c->hidden, heads = c->heads;
    const int d = hid / heads, rot = d / 4;
    int W, H;
    k3_vit_snap(c, w, h, &W, &H);
    const int Wp = W / p, Hp = H / p, np = Wp * Hp;
    const int nm = (Wp / m) * (Hp / m);
    const float scale = 1.0f / sqrtf((float)d);   /* LINEAGE: head_dim^-0.5 */

    /* ---- preprocess: resize + normalise into planar CHW float ---- */
    float *img = (float *)vit_malloc("preprocessed image", (size_t)3 * W * H * sizeof(float));
    vit_preprocess(c, rgb, w, h, W, H, img);

    /* ---- patchify: one unbiased linear over each 14x14x3 patch ----
     * Patch pixel ordering is CHANNEL-PLANAR, row-major within each channel:
     * element (ch*p + py)*p + px. This is exactly the flattening of a conv2d
     * weight [hidden][3][p][p], so a checkpoint that stores the patch embedding
     * as a convolution binds with no reshuffle. tools/k3_vit_ref.py uses the
     * identical ordering; change one and the other must follow. */
    float *hbuf = (float *)vit_malloc("token buffer", (size_t)np * hid * sizeof(float));
    {
        float *vec = (float *)vit_malloc("patch vector", (size_t)3 * p * p * sizeof(float));
        for (int t = 0; t < np; t++) {
            const int gy = t / Wp, gx = t % Wp;
            for (int ch = 0; ch < 3; ch++) {
                const float *plane = img + (size_t)ch * W * H;
                for (int py = 0; py < p; py++)
                    for (int px = 0; px < p; px++)
                        vec[((size_t)ch * p + py) * p + px] =
                            plane[(size_t)(gy * p + py) * W + (gx * p + px)];
            }
            k3_mmw(hbuf + (size_t)t * hid, vec, v->patch_w, v->wdt, 3 * p * p, hid);
        }
        free(vec);
    }
    free(img);
    if (tr && tr->patchify) memcpy(tr->patchify, hbuf, (size_t)np * hid * sizeof(float));

    /* ---- interpolated absolute position embedding ---- */
    vit_add_pos_emb(v, hbuf, Hp, Wp);
    if (tr && tr->embed) memcpy(tr->embed, hbuf, (size_t)np * hid * sizeof(float));

    /* ---- rotary tables for this grid ---- */
    double *rowc = (double *)vit_malloc("rope tables", (size_t)(Hp + Wp) * rot * 4 * sizeof(double));
    double *rows = rowc + (size_t)Hp * rot;
    double *colc = rows + (size_t)Hp * rot;
    double *cols = colc + (size_t)Wp * rot;
    vit_rope_tables(Hp, rot, rowc, rows);
    vit_rope_tables(Wp, rot, colc, cols);

    /* ---- shared scratch across blocks ---- */
    float *xn   = (float *)vit_malloc("norm buffer", (size_t)np * hid * sizeof(float));
    float *qkv  = (float *)vit_malloc("qkv buffer", (size_t)np * 3 * hid * sizeof(float));
    float *attn = (float *)vit_malloc("attention buffer", (size_t)np * hid * sizeof(float));
    float *tmp  = (float *)vit_malloc("row temporary", (size_t)hid * sizeof(float));
    float *mlp1 = (float *)vit_malloc("mlp temporary", (size_t)c->mlp_inter * sizeof(float));

    for (int L = 0; L < c->depth; L++) {
        const K3VitBlk *b = &v->blk[L];

        /* LINEAGE: pre-norm residual wiring, h += Attn(RMSNorm(h)). */
        for (int t = 0; t < np; t++)
            k3_rmsnorm(xn + (size_t)t * hid, hbuf + (size_t)t * hid, b->norm1, hid, c->rms_eps);
        for (int t = 0; t < np; t++)
            k3_mmw(qkv + (size_t)t * 3 * hid, xn + (size_t)t * hid, b->wqkv, v->wdt, hid, 3 * hid);

        /* rotate q and k in place; v is untouched */
        for (int t = 0; t < np; t++) {
            const int r = t / Wp, cx = t % Wp;
            const double *rc = rowc + (size_t)r * rot,  *rs = rows + (size_t)r * rot;
            const double *cc = colc + (size_t)cx * rot, *cs = cols + (size_t)cx * rot;
            for (int hh = 0; hh < heads; hh++) {
                vit_rope_apply(qkv + (size_t)t * 3 * hid + (size_t)hh * d,       d, rot, rc, rs, cc, cs);
                vit_rope_apply(qkv + (size_t)t * 3 * hid + hid + (size_t)hh * d, d, rot, rc, rs, cc, cs);
            }
        }

        /* full bidirectional attention over the image's patch tokens: every
         * (head, query) output is independent, so the parallel loop below
         * introduces no reduction and no ordering change, exactly the k3_matmul
         * property the fixtures rely on. Scores per query live in a per-thread
         * buffer: a shared [np][np] matrix would be 17 GB at the 3584 cap. */
        {
            const long total = (long)heads * np;
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                float  *sc  = (float *)malloc((size_t)np * sizeof(float));
                double *acc = (double *)malloc((size_t)d * sizeof(double));
                if (!sc || !acc) vit_fatal_oom("attention scratch",
                                               (size_t)np * sizeof(float) + (size_t)d * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (long ti = 0; ti < total; ti++) {
                    const int hh = (int)(ti / np), i = (int)(ti % np);
                    const float *qi = qkv + (size_t)i * 3 * hid + (size_t)hh * d;
                    double mx = -1e300;
                    for (int j = 0; j < np; j++) {
                        const float *kj = qkv + (size_t)j * 3 * hid + hid + (size_t)hh * d;
                        double dp = 0.0;
                        for (int k = 0; k < d; k++) dp += (double)qi[k] * (double)kj[k];
                        sc[j] = (float)dp * scale;
                        if ((double)sc[j] > mx) mx = (double)sc[j];
                    }
                    double sum = 0.0;
                    for (int j = 0; j < np; j++) sum += exp((double)sc[j] - mx);
                    for (int k = 0; k < d; k++) acc[k] = 0.0;
                    for (int j = 0; j < np; j++) {
                        const double pr = exp((double)sc[j] - mx) / sum;
                        const float *vj = qkv + (size_t)j * 3 * hid + 2 * hid + (size_t)hh * d;
                        for (int k = 0; k < d; k++) acc[k] += pr * (double)vj[k];
                    }
                    float *dst = attn + (size_t)i * hid + (size_t)hh * d;
                    for (int k = 0; k < d; k++) dst[k] = (float)acc[k];
                }
                free(sc);
                free(acc);
            }
        }

        for (int t = 0; t < np; t++) {
            k3_mmw(tmp, attn + (size_t)t * hid, b->wo, v->wdt, hid, hid);
            float *row = hbuf + (size_t)t * hid;
            for (int k = 0; k < hid; k++) row[k] += tmp[k];
        }

        /* h += MLP(RMSNorm(h)): unbiased fc1 -> exact GELU -> unbiased fc2 */
        for (int t = 0; t < np; t++) {
            k3_rmsnorm(xn, hbuf + (size_t)t * hid, b->norm2, hid, c->rms_eps);
            k3_mmw(mlp1, xn, b->fc1, v->wdt, hid, c->mlp_inter);
            for (int k = 0; k < c->mlp_inter; k++) mlp1[k] = vit_gelu(mlp1[k]);
            k3_mmw(tmp, mlp1, b->fc2, v->wdt, c->mlp_inter, hid);
            float *row = hbuf + (size_t)t * hid;
            for (int k = 0; k < hid; k++) row[k] += tmp[k];
        }

        if (tr && tr->block && tr->block[L])
            memcpy(tr->block[L], hbuf, (size_t)np * hid * sizeof(float));
    }

    /* ---- final RMSNorm on every token, BEFORE the merge (LINEAGE placement) ---- */
    for (int t = 0; t < np; t++)
        k3_rmsnorm(xn + (size_t)t * hid, hbuf + (size_t)t * hid, v->final_norm, hid, c->rms_eps);
    if (tr && tr->final_norm) memcpy(tr->final_norm, xn, (size_t)np * hid * sizeof(float));

    /* ---- pixel-shuffle 2x2 merge + projector MLP ----
     * Each merge x merge patch neighbourhood concatenates ROW-MAJOR within the
     * neighbourhood into one merge^2*hidden vector; merged rows are emitted in
     * row-major order over the (Hp/merge) x (Wp/merge) grid. Then the projector:
     * fc1 (+ optional bias) -> exact GELU -> fc2 (+ optional bias). The tower has
     * no biases by report; the projector MAY (lineage), so both are supported and
     * the binder leaves absent ones NULL. */
    {
        const int mv_w = m * m * hid;
        float *mv = (float *)vit_malloc("merge vector", (size_t)mv_w * sizeof(float));
        float *pj = (float *)vit_malloc("projector temporary", (size_t)c->proj_hidden * sizeof(float));
        const int Wm = Wp / m;
        for (int t = 0; t < nm; t++) {
            const int gy = t / Wm, gx = t % Wm;
            for (int dy = 0; dy < m; dy++)
                for (int dx = 0; dx < m; dx++) {
                    const int src = (gy * m + dy) * Wp + (gx * m + dx);
                    memcpy(mv + ((size_t)dy * m + dx) * hid,
                           xn + (size_t)src * hid, (size_t)hid * sizeof(float));
                }
            if (tr && tr->merged)
                memcpy(tr->merged + (size_t)t * mv_w, mv, (size_t)mv_w * sizeof(float));
            k3_mmw(pj, mv, v->proj_fc1, v->wdt, mv_w, c->proj_hidden);
            if (v->proj_b1)
                for (int k = 0; k < c->proj_hidden; k++) pj[k] += v->proj_b1[k];
            for (int k = 0; k < c->proj_hidden; k++) pj[k] = vit_gelu(pj[k]);
            float *dst = out + (size_t)t * c->out_hidden;
            k3_mmw(dst, pj, v->proj_fc2, v->wdt, c->proj_hidden, c->out_hidden);
            if (v->proj_b2)
                for (int k = 0; k < c->out_hidden; k++) dst[k] += v->proj_b2[k];
        }
        free(mv);
        free(pj);
    }

    free(rowc);
    free(xn); free(qkv); free(attn); free(tmp); free(mlp1);
    free(hbuf);
    return nm;
}

int k3_vit_encode(K3Vit *v, const unsigned char *rgb, int w, int h,
                  float *out, char *err, size_t errsz)
{
    return k3_vit_encode_trace(v, rgb, w, h, out, NULL, err, errsz);
}

/* ------------------------------------------------------------- open/close ---- */
K3Vit *k3_vit_open(const K3St *st, const K3VitCfg *cfg, char *err, size_t errsz)
{
    if (!st || !cfg) { vit_fail(err, errsz, "k3_vit_open: NULL argument"); return NULL; }
    /* The same checks k3_vit_cfg_load ran; repeated because a caller may build a
     * K3VitCfg by hand, and an invalid one must fail here, not mid-encode. */
    if (cfg->depth <= 0 || cfg->hidden <= 0 || cfg->heads <= 0 ||
        cfg->hidden % cfg->heads != 0 || (cfg->hidden / cfg->heads) % 4 != 0 ||
        cfg->patch <= 0 || cfg->merge <= 0 || cfg->mlp_inter <= 0 ||
        cfg->proj_hidden <= 0 || cfg->out_hidden <= 0 ||
        cfg->max_side < cfg->patch * cfg->merge) {
        vit_fail(err, errsz, "k3_vit_open: invalid vision config "
                 "(depth %d hidden %d heads %d patch %d merge %d)",
                 cfg->depth, cfg->hidden, cfg->heads, cfg->patch, cfg->merge);
        return NULL;
    }

    K3Vit *v = (K3Vit *)calloc(1, sizeof *v);
    if (!v) { vit_fail(err, errsz, "k3_vit_open: out of memory"); return NULL; }
    v->cfg = *cfg;
    v->blk = (K3VitBlk *)calloc((size_t)cfg->depth, sizeof(K3VitBlk));
    if (!v->blk) { free(v); vit_fail(err, errsz, "k3_vit_open: out of memory"); return NULL; }

    if (k3_vit_bind(v, st, err, errsz) != 0) {
        k3_vit_close(v);
        return NULL;
    }
    return v;
}

void k3_vit_close(K3Vit *v)
{
    if (!v) return;
    free(v->blob);
    free(v->blk);
    free(v);
}
