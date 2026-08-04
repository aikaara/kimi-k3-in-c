/* SPDX-License-Identifier: Apache-2.0 */
/* k3_vit_internal.h - the MoonViT-V2 runtime struct and the test-only surface.
 *
 * Everything here is INTERNAL. The public contract is include/k3/k3_vit.h; this
 * header exists so k3_vit.c, k3_vit_bind.c and tests/unit/test_vit.c can share the
 * runtime layout and the per-stage debug hooks without widening the public API.
 * The debug encode is how the test compares patchify / per-block / merged rows
 * against the committed reference: without it the fixture could only gate the final
 * output, and a failure there localises nothing (the same reasoning as the per-op
 * fixtures beside the full-model oracle, see tests/unit/test_ops.c).
 */
#ifndef K3_VIT_INTERNAL_H
#define K3_VIT_INTERNAL_H

#include "k3.h"
#include "k3_st.h"
#include "k3_vit.h"

/* One transformer block. Norm gains stay fp32 (read elementwise by k3_rmsnorm);
 * the four matrices are tagged pointers consumed through k3_mmw, fp32 in the
 * fixture and bf16 against a real checkpoint - same discipline as K3MlaW. */
typedef struct {
    const float *norm1, *norm2;      /* [hidden] each                              */
    const void  *wqkv;               /* [3*hidden][hidden], rows ordered q, k, v   */
    const void  *wo;                 /* [hidden][hidden]                           */
    const void  *fc1;               /* [mlp_inter][hidden], the MLP up projection */
    const void  *fc2;               /* [hidden][mlp_inter], the down projection   */
} K3VitBlk;

struct K3Vit {
    K3VitCfg cfg;
    int      wdt;                    /* K3_WF32 / K3_WBF16, one tag for EVERY
                                      * matrix - the same wholesale rule as
                                      * k3_bind_layer, because a mixed model
                                      * cannot be described by per-struct tags */

    const void  *patch_w;            /* [hidden][3*patch*patch], channel-planar    */
    const float *pos_emb;            /* [pos_grid*pos_grid][hidden], ALWAYS fp32:
                                      * it is interpolated elementwise, never fed
                                      * through k3_mmw                             */
    int          pos_grid;           /* P0: the learned grid is P0 x P0            */

    K3VitBlk    *blk;                /* [depth]                                    */
    const float *final_norm;         /* [hidden]                                   */

    const void  *proj_fc1;           /* [proj_hidden][merge*merge*hidden]          */
    const void  *proj_fc2;           /* [out_hidden][proj_hidden]                  */
    const float *proj_b1, *proj_b2;  /* OPTIONAL, NULL when the checkpoint has
                                      * none. The tower is bias-free by report;
                                      * the projector may not be (lineage)         */

    void   *blob;                    /* one allocation backing every pointer above */
    size_t  nbytes;
};

/* Resolve every tensor name against the shard index, size one blob, read the
 * weights, and fill the pointers. Returns 0, or -1 with the failure (including
 * every candidate name tried for an unresolved tensor) in err. v->cfg must
 * already be set and v->blk allocated. */
int k3_vit_bind(K3Vit *v, const K3St *st, char *err, size_t errsz);

/* The preprocessor's snap-to-grid, exposed so tests and trace-buffer sizing use
 * THE function the encoder uses rather than a reimplementation that can drift.
 * Writes the resized dimensions (multiples of patch*merge, longest side capped
 * at max_side, at least one patch each way). */
void k3_vit_snap(const K3VitCfg *cfg, int w, int h, int *W, int *H);

/* Per-stage capture for the fixture test. Any non-NULL pointer is filled; every
 * buffer is caller-owned and sized from k3_vit_snap:
 *   np = (H/patch)*(W/patch)      patch tokens
 *   nm = np/(merge*merge)         merged rows
 *   patchify, embed   [np][hidden]      after the patch linear / + pos-emb
 *   block[i]          [np][hidden]      hidden state after block i (i < depth)
 *   final_norm        [np][hidden]      after the last RMSNorm, before the merge
 *   merged            [nm][merge*merge*hidden]
 */
typedef struct {
    float  *patchify, *embed;
    float **block;                   /* array of cfg.depth pointers, or NULL */
    float  *final_norm;
    float  *merged;
} K3VitTrace;

/* k3_vit_encode with capture. tr == NULL is exactly k3_vit_encode. */
int k3_vit_encode_trace(K3Vit *v, const unsigned char *rgb, int w, int h,
                        float *out, K3VitTrace *tr, char *err, size_t errsz);

#endif /* K3_VIT_INTERNAL_H */
