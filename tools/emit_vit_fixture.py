#!/usr/bin/env python
"""
emit_vit_fixture.py - the committed MoonViT-V2 fixture under tests/fixtures/vit/.

WHAT IS WRITTEN, AND WHY EACH FILE EXISTS
    moonvit-tiny.safetensors   tower + projector weights under the CANONICAL tensor
                               names (the first candidate of every list in
                               src/vision/k3_vit_bind.c), so the C test exercises
                               the real binder's resolution path, not a bypass.
                               The patch embedding is stored CONV-SHAPED
                               [hidden][3][14][14] on purpose: its flattening is
                               the channel-planar layout the engine strides, and
                               committing it 4D proves the binder accepts the
                               checkpoint's own shape.
    vision_config.json         canonical field spellings, nested under
                               "vision_config" like the released config.
    vision_config_alt.json     every ALTERNATE spelling the loader documents,
                               including out_hidden via text_config.hidden_size.
                               Must load to the identical K3VitCfg.
    vision_config_bad.json     missing two required fields; the loader must
                               refuse and name BOTH.
    image_56x84.rgb            raw RGB8 rows, dims already snapped (identity
    image_45x61.rgb            resize: preprocessing is exactly reproducible) and
                               NOT snapped (drives the bilinear resize), both
                               deterministic gradient+checker patterns.
    ref_vit.json               per-stage reference outputs with explicit shapes,
                               plus the grid-math cases for k3_vit_ntokens.

    Everything is generated from tools/k3_vit_ref.py with a fixed seed, and the
    whole set stays under ~400 KB so it can live in the repository, the same
    policy as tests/fixtures/ops/.
"""
from __future__ import annotations

import json
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import FIXTURES
from k3_vit_ref import MoonVitRef, ntokens, snap, tiny_vit_config

OUT = os.path.join(FIXTURES, "vit")
os.makedirs(OUT, exist_ok=True)


def T(x: torch.Tensor, note: str = "") -> dict:
    d = {"shape": list(x.shape), "data": [round(float(v), 7) for v in x.flatten().tolist()]}
    if note:
        d["note"] = note
    return d


def write_shard(path: str, tensors: dict, dtype: str = "F32") -> None:
    """[8B LE header length][JSON header][data], the format src/io/k3_st.c reads.
    Same writer as make_st_fixture.py: no safetensors dependency. dtype "BF16"
    stores torch's round-to-nearest bf16 bytes; the reference model for that
    shard must hold the SAME rounded values (see the bf16 gate below)."""
    header, blobs, off = {}, [], 0
    for name, t in tensors.items():
        if dtype == "BF16":
            raw = t.detach().to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        else:
            raw = t.detach().to(torch.float32).numpy().tobytes()
        header[name] = {"dtype": dtype, "shape": list(t.shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def synth_image(w: int, h: int) -> torch.Tensor:
    """Deterministic gradient + checker, uint8 [h, w, 3]. The gradients make the
    patch rows distinguishable (a transposed patchify fails loudly); the checker
    adds high-frequency content so the bilinear resize is not an identity on
    smooth data."""
    y = torch.arange(h).view(h, 1).expand(h, w)
    x = torch.arange(w).view(1, w).expand(h, w)
    r = (x * 255) // max(w - 1, 1)
    g = (y * 255) // max(h - 1, 1)
    b = torch.where((x // 7 + y // 7) % 2 == 0, torch.tensor(32), torch.tensor(255))
    return torch.stack([r, g, b], dim=-1).to(torch.uint8)


@torch.no_grad()
def main():
    torch.manual_seed(11)
    c = tiny_vit_config()
    m = MoonVitRef(c)

    # Seeded, spread-out weights. Norm gains near 1 so nothing collapses; matrix
    # scales chosen so two blocks keep activations O(1) without saturating GELU.
    m.patch_embed.normal_(std=0.05)
    m.pos_emb.normal_(std=0.4)
    for blk in m.blocks:
        blk.norm1.weight.normal_(mean=1.0, std=0.1)
        blk.norm2.weight.normal_(mean=1.0, std=0.1)
        blk.wqkv.weight.normal_(std=0.15)
        blk.wo.weight.normal_(std=0.15)
        blk.fc0.weight.normal_(std=0.15)
        blk.fc1.weight.normal_(std=0.12)
    m.final_norm.weight.normal_(mean=1.0, std=0.1)
    m.linear_1.weight.normal_(std=0.10)
    m.linear_1.bias.normal_(std=0.20)
    m.linear_2.weight.normal_(std=0.10)
    m.linear_2.bias.normal_(std=0.20)

    # ---- weights, canonical names (first candidate of every binder list) ----
    tensors = {
        "vision_tower.patch_embed.proj.weight": m.patch_embed,     # 4D on purpose
        "vision_tower.patch_embed.pos_emb": m.pos_emb,             # [P0, P0, hid]
        "vision_tower.encoder.final_layernorm.weight": m.final_norm.weight,
        "projector.linear_1.weight": m.linear_1.weight,
        "projector.linear_1.bias": m.linear_1.bias,
        "projector.linear_2.weight": m.linear_2.weight,
        "projector.linear_2.bias": m.linear_2.bias,
    }
    for i, blk in enumerate(m.blocks):
        pre = "vision_tower.encoder.blocks.%d." % i
        tensors[pre + "norm1.weight"] = blk.norm1.weight
        tensors[pre + "attn.wqkv.weight"] = blk.wqkv.weight
        tensors[pre + "attn.proj.weight"] = blk.wo.weight
        tensors[pre + "norm2.weight"] = blk.norm2.weight
        tensors[pre + "mlp.fc0.weight"] = blk.fc0.weight
        tensors[pre + "mlp.fc1.weight"] = blk.fc1.weight
    st_path = os.path.join(OUT, "moonvit-tiny.safetensors")
    write_shard(st_path, tensors)
    print("wrote %s  (%d tensors)" % (st_path, len(tensors)))

    # ---- configs ----
    canonical = {"vision_config": {
        "model_type": "moonvit",
        "depth": c.depth, "hidden_size": c.hidden,
        "num_attention_heads": c.heads, "intermediate_size": c.mlp_inter,
        "patch_size": c.patch, "merge_kernel_size": [c.merge, c.merge],
        "projector_hidden_size": c.proj_hidden,
        "projector_output_size": c.out_hidden,
        "max_side": c.max_side, "rms_norm_eps": c.rms_eps,
        "image_mean": c.mean, "image_std": c.std,
        "init_pos_emb_size": c.pos_grid,     # informational: the binder derives
                                             # P0 from the tensor shape
    }}
    alternate = {
        "text_config": {"hidden_size": c.out_hidden},   # out_hidden fallback path
        "vision_config": {
            "model_type": "moonvit",
            "num_hidden_layers": c.depth, "embed_dim": c.hidden,
            "num_heads": c.heads, "mlp_dim": c.mlp_inter,
            "patch": c.patch, "spatial_merge_size": c.merge,
            "projector_intermediate_size": c.proj_hidden,
            "max_image_size": c.max_side, "layer_norm_eps": c.rms_eps,
            "mean": c.mean, "std": c.std,
        }}
    bad = {"vision_config": {   # missing intermediate_size AND image_std
        "depth": c.depth, "hidden_size": c.hidden,
        "num_attention_heads": c.heads,
        "patch_size": c.patch, "merge_kernel_size": [c.merge, c.merge],
        "projector_hidden_size": c.proj_hidden,
        "projector_output_size": c.out_hidden,
        "max_side": c.max_side, "rms_norm_eps": c.rms_eps,
        "image_mean": c.mean,
    }}
    for name, obj in (("vision_config.json", canonical),
                      ("vision_config_alt.json", alternate),
                      ("vision_config_bad.json", bad)):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1)
        print("wrote %s" % os.path.join(OUT, name))

    # ---- images + reference forward ----
    images = []
    # (w, h): 56x84 is already snapped (identity resize); 45x61 snaps to 56x56
    # and drives the bilinear path; the second also being non-square on input
    # covers the w/h ordering end to end.
    cases = [((56, 84), ("patchify", "embed", "block_0", "block_1",
                         "final_norm", "merged", "projected")),
             ((45, 61), ("patchify", "projected"))]
    for (w, h), keep in cases:
        img = synth_image(w, h)
        fn = "image_%dx%d.rgb" % (w, h)
        with open(os.path.join(OUT, fn), "wb") as f:
            f.write(img.numpy().tobytes())          # row-major RGBRGB, no header
        stages = m(img, w, h)
        W, H = stages.pop("snapped")
        entry = {"file": fn, "w": w, "h": h, "snapped": [W, H],
                 "ntokens": ntokens(c, w, h), "stages": {}}
        for k in keep:
            entry["stages"][k] = T(stages[k])
        images.append(entry)
        print("wrote %s  (snapped %dx%d, %d output rows)" % (fn, W, H, entry["ntokens"]))

    # ---- bf16 gate: the SAME model with every weight rounded to bf16, stored
    # as BF16 bytes in a subdirectory (same names, so it cannot share the F32
    # shard's directory: the index would hold duplicates). The reference forward
    # holds the identically rounded values in fp32, so C (which widens bf16
    # exactly: a pure left shift) must agree to the ordinary tolerance. This is
    # what gates k3_matmul_bf16's stride handling and the binder's narrow path;
    # the F32 fixture alone never takes either. ----
    bdir = os.path.join(OUT, "bf16")
    os.makedirs(bdir, exist_ok=True)
    write_shard(os.path.join(bdir, "moonvit-tiny-bf16.safetensors"), tensors, dtype="BF16")
    for prm in m.parameters():
        prm.copy_(prm.to(torch.bfloat16).float())
    w, h = cases[0][0]
    bf16_stages = m(synth_image(w, h), w, h)
    bf16_ref = {"dir": "bf16", "file": "image_%dx%d.rgb" % (w, h), "w": w, "h": h,
                "projected": T(bf16_stages["projected"],
                               "same tolerance as fp32: both sides hold the SAME "
                               "rounded weights, only summation order differs")}
    print("wrote %s" % os.path.join(bdir, "moonvit-tiny-bf16.safetensors"))

    # ---- grid math for k3_vit_ntokens, including the cap and the floor ----
    grid = []
    for (w, h) in [(56, 84), (45, 61), (28, 28), (1, 1), (300, 500),
                   (3584, 3584), (7168, 7168), (10000, 20), (100, 3600),
                   (2000, 300)]:
        W, H = snap(c, w, h)
        grid.append({"w": w, "h": h, "W": W, "H": H, "n": ntokens(c, w, h)})

    ref = {
        "config": {"depth": c.depth, "hidden": c.hidden, "heads": c.heads,
                   "mlp_inter": c.mlp_inter, "patch": c.patch, "merge": c.merge,
                   "proj_hidden": c.proj_hidden, "out_hidden": c.out_hidden,
                   "max_side": c.max_side, "pos_grid": c.pos_grid,
                   "rms_eps": c.rms_eps, "mean": c.mean, "std": c.std},
        "tolerance": {"atol": 1e-5, "rtol": 1e-4,
                      "note": "both sides are fp32 with different summation orders "
                              "(torch vectorised fp32 vs C double accumulators); "
                              "preprocessing and pos-emb interpolation are "
                              "float64-identical by construction, so the drift is "
                              "matmul/softmax rounding only"},
        "images": images,
        "bf16": bf16_ref,
        "ntokens": grid,
    }
    with open(os.path.join(OUT, "ref_vit.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=1)
    total = sum(os.path.getsize(os.path.join(OUT, fn)) for fn in os.listdir(OUT))
    print("wrote %s\nfixture total: %.1f KB" % (os.path.join(OUT, "ref_vit.json"), total / 1024))


if __name__ == "__main__":
    main()
