# The vision pathway: MoonViT-V2

This document covers the MoonViT-V2 tower and projector under `src/vision/`: what the
technical report actually pins down, what had to be inferred from the MoonViT lineage
(and is marked as such), what the committed fixture proves, and what still requires the
released checkpoint.

The public API is `include/k3/k3_vit.h`: load dimensions with `k3_vit_cfg_load`, bind
weights with `k3_vit_open` against a `K3St` shard index, size the caller's buffer with
`k3_vit_ntokens`, and turn an RGB8 image into LLM-ready embedding rows with
`k3_vit_encode`.

## The pipeline

```
RGB8 (w x h)
  | bilinear resize: sides snap to multiples of patch*merge (28), aspect preserved,
  | longest side capped at 3584, at least one merged patch each way
  | normalise (x/255 - mean)/std per channel     -> float CHW, W x H
  | patchify: ONE unbiased linear over each 14x14x3 patch   -> [np][hidden]
  | + interpolated learned absolute pos-emb (P0 x P0 grid -> Hp x Wp, bilinear)
  | 27 blocks, pre-norm:
  |    h += Attn(RMSNorm(h))     unbiased qkv/out, 2D RoPE on q and k,
  |                              softmax scale head_dim^-0.5, FULL bidirectional
  |    h += MLP(RMSNorm(h))      unbiased fc1 -> exact GELU -> unbiased fc2
  | final RMSNorm
  | pixel-shuffle merge: each 2x2 patch neighbourhood concatenates (row-major
  |    within the neighbourhood) into one 4*hidden vector      -> [np/4][4*hidden]
  | projector: fc1 (+optional bias) -> exact GELU -> fc2 (+optional bias)
  v
[k3_vit_ntokens(w,h)][7168]   rows that enter the decoder where text embeddings would
```

Every dimension above comes from `config.json`'s `vision_config` at runtime. An absent
field is an error, never a default - the same discipline, and for the same reason, as
`k3_cfg.h`: a half-understood config produces a DIFFERENT tower that still runs and
still emits plausible rows.

**Video is out of scope.** The report factorises attention into intra-frame spatial and
inter-frame temporal passes with shared parameters, plus temporal pooling. This
implementation is the SPATIAL pass over a single image, which is the complete
computation for still images. The temporal pass would interleave with the spatial one
over per-frame token runs; nothing implemented here precludes it, and nothing here
implements it.

## Report-pinned versus lineage-inferred

The K3 technical report (section 2.4 and Table 1) states the first column outright.
For everything else it says only that the pathway "follows the overall design of Kimi
K2.5", whose encoder lineage is MoonViT (Kimi-VL). Each inferred choice is marked
`LINEAGE:` at its point of use in `src/vision/k3_vit.c` and `tools/k3_vit_ref.py`.

| Fact | Status | Detail |
|---|---|---|
| 27 layers, ~401M parameters | REPORT-PINNED | Table 1 |
| 12 attention heads | REPORT-PINNED | Table 1 (`#Attention Heads of ViT`) |
| Patch size 14 | REPORT-PINNED | Table 1 |
| RMSNorm; NO bias in linear/attention projections | REPORT-PINNED | 2.4 "adopts RMSNorm and removes all bias terms" |
| Pixel-shuffle 2x2 before projection (4x token cut) | REPORT-PINNED | 2.4 |
| Lightweight MLP projector into the LLM (7168) | REPORT-PINNED | 2.4 |
| Inputs up to 3584x3584 | REPORT-PINNED | 2.4 |
| Trained from scratch, next-token prediction | REPORT-PINNED | 2.4 (no architectural effect here) |
| Spatial/temporal factorised attention, shared image/video params | REPORT-PINNED | 2.4; only the spatial pass is implemented (see above) |
| Interpolated learned absolute pos-emb PLUS 2D RoPE | LINEAGE-INFERRED | MoonViT carries both; added after patchify / applied to q,k |
| 2D RoPE construction | LINEAGE-INFERRED | NeoX half-rotation, theta 10000, first half of angle slots from patch row, second half from column (the Qwen2-VL / MoonViT vision-rotary form); head_dim must divide by 4 |
| Pos-emb interpolation kernel | DEVIATION | lineage interpolates bicubically; BILINEAR here (align_corners=false, same kernel as the image resize). Both sides of the gate use the same kernel; revisit against the real checkpoint |
| Pre-norm block wiring, final norm before the merge | LINEAGE-INFERRED | h += Attn(RMSNorm(h)); h += MLP(RMSNorm(h)); final RMSNorm on every token before pixel-shuffle |
| Softmax scale | LINEAGE-INFERRED | head_dim^-0.5 |
| Tower MLP activation: plain GELU (exact erf) | LINEAGE-INFERRED | the report's SiTU-GLU is the LLM's activation, not the tower's; MoonViT uses standard GELU tower MLPs. Exact erf form, not the tanh approximation (torch's default, mirrored in C via `erf()`) |
| Patch embedding = unbiased linear over 14x14x3 | LINEAGE-INFERRED | pixel order CHANNEL-PLANAR, row-major within each channel: element `(c*14+py)*14+px`. A conv2d weight `[hidden][3][14][14]` flattens to exactly this, so the checkpoint's conv shape binds without reshuffling |
| Projector shape: fc1 -> GELU -> fc2, biases optional | LINEAGE-INFERRED | tower is bias-free by report; the lineage projector carries biases, so the binder binds them when present and leaves them NULL when not - both paths are gated |
| Attention span: full bidirectional over the image's patch tokens | LINEAGE-INFERRED | no mask; a ViT encoder attends both ways even in an autoregressive LLM |

## Runtime configuration

`k3_vit_cfg_load` reads `vision_config` (nested under the config root, or the root
itself when handed an extracted block). One canonical spelling plus documented
alternates, tried in order; if none resolves the load fails and names every missing
field at once:

| K3VitCfg field | canonical | alternates |
|---|---|---|
| depth | `depth` | `num_hidden_layers` |
| hidden | `hidden_size` | `embed_dim` |
| heads | `num_attention_heads` | `num_heads` |
| mlp_inter | `intermediate_size` | `mlp_dim` |
| patch | `patch_size` | `patch` |
| merge | `merge_kernel_size` (scalar or square `[2,2]`) | `spatial_merge_size`, `merge` |
| proj_hidden | `projector_hidden_size` | `projector_intermediate_size` |
| out_hidden | `projector_output_size` | `projector_output_dim`, then `text_config.hidden_size` at the root |
| max_side | `max_side` | `max_image_size`, `image_size` |
| rms_eps | `rms_norm_eps` | `layer_norm_eps` |
| mean / std | `image_mean` / `image_std` (arrays of 3) | `mean` / `std` |

The learned position grid's side P0 is NOT a config field: the binder derives it from
the pos-emb tensor's element count and refuses a non-square grid.

## Tensor binding

`src/vision/k3_vit_bind.c` resolves names once at open, through a candidate table:
prefixes `vision_tower.` / `model.vision_tower.` / `vit.` (probed once, against the
patch embedding) and `projector.` / `multi_modal_projector.` /
`model.multi_modal_projector.` for the projector. Per-tensor suffix candidates are in
the table in that file; the FIRST candidate everywhere is the canonical naming the
synthetic fixture writes, so the fixture test exercises the real resolution path.

Shape is part of resolution: a candidate matches only if its name exists AND its
element count (and leading dimension, for matrices) agree. This is what disambiguates
the MLP naming collision - `mlp.fc1.weight` is the FIRST layer in fc1/fc2 checkpoints
and the SECOND in fc0/fc1 ones - by the `[inter][hidden]` versus `[hidden][inter]`
shape. An unresolvable tensor is a clean error listing every candidate tried.

Storage follows `k3_bind.c`: matrices keep the checkpoint's bf16 bytes and are consumed
through `k3_mmw`; norm gains, the position grid and the optional projector biases widen
to fp32 because they are read elementwise. One `wdt` tag covers every matrix, with the
same wholesale fp32 fallback as the text path when any matrix is not BF16.

## What is validated, and what is not

**Validated by the committed fixture** (`tests/fixtures/vit/`, generated by
`tools/emit_vit_fixture.py` from the pure-torch reference `tools/k3_vit_ref.py`; gated
by `tests/unit/test_vit.c`, 34 checks):

- config reader: canonical spellings, every documented alternate (must produce the
  identical `K3VitCfg`), and the refusal path naming EVERY missing field;
- grid math: `k3_vit_snap` / `k3_vit_ntokens` across the 3584 cap, the one-patch
  floor, and aspect preservation;
- binding through the real safetensors reader and the real candidate tables, including
  the conv-shaped 4D patch embedding;
- the forward, stage by stage - patchify, +pos-emb, each block, final norm, merged
  rows, projected rows - at atol 1e-5 / rtol 1e-4. The tolerance is what fp32-vs-fp32
  with different summation orders needs: torch reduces in vectorised fp32, the C side
  in double, while the preprocessor and pos-emb interpolation are float64-identical by
  construction. Observed worst case is under 0.1x of tolerance;
- a non-square, non-snapped image end to end (drives the bilinear resize);
- the bf16 storage path: the same tower with every weight rounded to bf16, bound
  NARROW and multiplied by `k3_matmul_bf16`, against a reference holding the
  identically rounded values - same tolerance, since bf16 -> f32 widening is exact;
- error paths: refused configs, and a missing tensor reported with its candidate list.

**Requires the released checkpoint** (not yet run - the same honesty as Part III of
the README):

1. the real tensor NAMES: the candidate tables cover the likely spellings, but the
   released tower has not been enumerated. If a name misses, `k3_vit_open` fails
   loudly with the list it tried; extend the table in `k3_vit_bind.c`;
2. the real `vision_config` spellings, same argument, in `k3_vit_cfg_load`;
3. every LINEAGE-INFERRED row of the table above, end to end. The decisive check is
   simple: encode a test image and compare against the reference implementation
   shipped with the released model.

With a checkpoint on disk the confirmation is:

```
# 1. names and config resolve at all
./bin/test_vit tests/fixtures/vit          # still green: synthetic gate
# then point a small driver at the real files:
#   k3_vit_cfg_load(&cfg, "<ckpt>/config.json", ...)      must return 0
#   k3_st_open(&st, "<ckpt>")                              indexes the shards
#   k3_vit_open(&st, &cfg, ...)                            must bind (else it
#                                                          prints what it tried)
# 2. numerics: run the released reference (or transformers) on one image, dump the
#    projected rows, and compare k3_vit_encode's output at bf16-appropriate
#    tolerance. tools/k3_vit_ref.py documents each place a lineage choice would
#    show up first (pos-emb interpolation, rope layout, GELU form).
```

## Integration notes

- `k3_vit_ntokens(cfg, w, h)` before encoding; allocate `n * cfg.out_hidden` floats.
- `k3_vit_encode` fills those rows in row-major merged-grid order. They are meant to
  be spliced into the decoder's embedding sequence where the image sits in the prompt
  (`k3_engine_prefill_embed` in the engine interface sketch); the text path is
  unchanged.
- One `K3Vit` is immutable after open and safe to share across sequential encodes;
  scratch is per call. Peak transient memory is about `np * (6*hidden + ...)` floats -
  at the 3584 cap with the real dimensions roughly 2 GB, dominated by the qkv buffer.
- Thread count never changes results (OpenMP parallelism is over independent outputs
  only), so encoded rows are reproducible byte for byte at any `OMP_NUM_THREADS`.

Build and test commands live in `src/vision/BUILD_NOTES.md`.
