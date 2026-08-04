/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_vit.h - MoonViT-V2, the Kimi K3 native vision pathway.
 *
 * WHAT THE TOWER IS (technical report 2.4)
 *   A 27-layer, ~0.4B-parameter vision transformer trained from scratch with
 *   next-token prediction. It adopts RMSNorm and removes ALL bias terms from its
 *   linear and attention projections. Patch size 14. Images up to 3584x3584. Before
 *   the projector, a pixel-shuffle with 2x2 downsampling reduces the visual tokens by
 *   4x; a lightweight MLP projector then maps into the LLM's hidden width, and the
 *   projected rows enter the decoder exactly where embedded text tokens would
 *   (k3_engine_prefill_embed).
 *
 * WHAT IS READ, AND WHAT IS REFUSED
 *   Every dimension comes from the checkpoint's own config.json vision_config block,
 *   in the same refuse-rather-than-guess discipline as k3_cfg.h: absent fields are an
 *   error, never a default. The weights bind from the checkpoint's vision tower
 *   tensor names, which sit OUTSIDE the language_model.* namespace that the text path
 *   binds (tools/budget.py has always classified them separately).
 *
 * VALIDATION HONESTY
 *   The C forward is gated against a committed PyTorch reference
 *   (tools/k3_vit_ref.py) through a tiny synthetic fixture, the same pattern as every
 *   other kernel in this repository. That proves the C code computes the architecture
 *   the reference describes. Confirming the reference against the RELEASED tower
 *   additionally needs the real checkpoint on disk, exactly like the full-scale gates
 *   in Part III of the README; docs/VISION.md states what has and has not been run.
 */
#ifndef K3_VIT_H
#define K3_VIT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct K3Vit K3Vit;
typedef struct K3St K3St;

typedef struct {
    int   depth;          /* 27                                          */
    int   hidden;         /* tower width                                 */
    int   heads;          /* attention heads                             */
    int   mlp_inter;      /* MLP intermediate width                      */
    int   patch;          /* 14                                          */
    int   merge;          /* pixel-shuffle factor, 2                     */
    int   proj_hidden;    /* projector MLP hidden width                  */
    int   out_hidden;     /* LLM hidden width the projector emits (7168) */
    int   max_side;       /* longest permitted image side, 3584          */
    float rms_eps;
    float mean[3], std[3];/* preprocessing normalisation                 */
} K3VitCfg;

/* Read vision_config from the checkpoint config. Missing fields are an ERROR. */
int k3_vit_cfg_load(K3VitCfg *c, const char *config_json_path,
                    char *err, size_t errsz);

/* Bind the tower + projector from the shard index and build the runtime. */
K3Vit *k3_vit_open(const K3St *st, const K3VitCfg *cfg, char *err, size_t errsz);
void   k3_vit_close(K3Vit *v);

/* Number of LLM-side embedding rows a w x h image produces after patching and the
 * 2x2 merge, following the same snap-to-grid the preprocessor applies. */
int k3_vit_ntokens(const K3VitCfg *cfg, int w, int h);

/* Encode one RGB8 image (w x h, row-major, 3 bytes per pixel) into out: exactly
 * k3_vit_ntokens rows of cfg->out_hidden floats, ready for k3_engine_prefill_embed.
 * Returns the row count, or -1 on failure. */
int k3_vit_encode(K3Vit *v, const unsigned char *rgb, int w, int h,
                  float *out, char *err, size_t errsz);

#ifdef __cplusplus
}
#endif

#endif /* K3_VIT_H */
