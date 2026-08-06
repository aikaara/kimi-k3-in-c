#!/usr/bin/env python3
"""
make_conform_model.py - a TINY random Kimi-K3-architecture checkpoint, for
CPU-vs-GPU conformance testing (tools/gpu_conform.sh) without the 1.56 TB weights.

WHAT THIS IS FOR
    gpu_conform.sh compares the logits the CPU engine and the CUDA backend produce
    for the SAME checkpoint and the SAME ids. That comparison does not need the real
    weights, it needs a checkpoint the loader accepts end to end: nested config.json,
    safetensors shard with the released tensor NAMES and dtypes (bf16 trunk, fp32
    vectors, MXFP4 experts as weight_packed/weight_scale U8 pairs), and expert
    geometry that satisfies k3_expert_ref (each expert's six tensors contiguous,
    scale_cols * 32 == packed_cols * 2). This emits exactly that, ~small, with
    seeded random weights, so the whole load-bind-stream-decode path runs for real
    on both engines and only the arithmetic differs.

    It is NOT an accuracy fixture: the weights are random and the outputs mean
    nothing. The tiny oracle (tests/fixtures + tools/k3_ref.py) is the accuracy
    story; this is the hardware-conformance story.

DIMENSION CONSTRAINTS, inherited from the real format
    - latent and moe_inter must be multiples of 32 (MXFP4 group size: the scale
      count check is scale_cols * 32 == packed_cols * 2), and of 512 if the fixture
      is to exercise the GPU backend's fast expert matvec rather than its fallback.
    - full_attn_layers is ONE-based, like the released config.

Usage: make_conform_model.py <out_dir> [seed]
"""
from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

# ---- the tiny architecture ---------------------------------------------------------
HIDDEN = 64
LAYERS = 6
VOCAB = 300
FULL_ATTN_1BASED = [4, 6]      # zero-based MLA layers 3 and 5; the rest KDA
KDA_HEADS, KDA_HDIM, CONV_K = 2, 16, 4
N_HEADS = 2
Q_LORA, KV_LORA = 24, 32
QK_NOPE, QK_ROPE, V_HEAD = 16, 8, 16
N_EXPERTS, TOPK, N_SHARED = 8, 2, 1
# Multiples of 512, not merely of the 32-element MXFP4 group. The GPU backend's fast
# expert matvec requires K to be a whole number of 512-element steps and falls back to
# the generic kernel otherwise, so a 32-wide fixture would gate the fallback and leave
# the kernel production actually runs completely untested - which is exactly what it
# did until this was caught. The released model uses 3584 and 3072; 512 is the
# smallest value that exercises the same code path.
LATENT, MOE_INTER = 512, 512
DENSE_INTER = 96
ATTN_RES_BLOCK = 2
MAX_POS = 4096

P = KDA_HEADS * KDA_HDIM       # 32
QH = QK_NOPE + QK_ROPE         # 24
SI = MOE_INTER * N_SHARED      # 512


def bf16_bits(f32: np.ndarray) -> np.ndarray:
    """Top 16 bits of each float32: truncation, the same convention the fixtures use."""
    return (np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


class Shard:
    """Accumulate tensors in insertion order and write one safetensors file.
    Insertion order IS file order, which is what makes each expert's six tensors
    contiguous and k3_expert_ref's one-pread fast path light up."""

    def __init__(self):
        self.entries = []  # (name, dtype_str, raw_bytes, shape)

    def add(self, name: str, dt: str, arr: np.ndarray, shape):
        self.entries.append((name, dt, arr.tobytes(), list(shape)))

    def bf16(self, name, f32, shape):
        self.add(name, "BF16", bf16_bits(f32), shape)

    def f32(self, name, f32, shape):
        self.add(name, "F32", np.ascontiguousarray(f32, dtype=np.float32), shape)

    def u8(self, name, arr, shape):
        self.add(name, "U8", np.ascontiguousarray(arr, dtype=np.uint8), shape)

    def write(self, path):
        header, off = {}, 0
        for name, dt, raw, shape in self.entries:
            header[name] = {"dtype": dt, "shape": shape,
                            "data_offsets": [off, off + len(raw)]}
            off += len(raw)
        hj = json.dumps(header).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            for _, _, raw, _ in self.entries:
                f.write(raw)


def main():
    if len(sys.argv) < 2:
        print("usage: make_conform_model.py <out_dir> [seed]", file=sys.stderr)
        return 2
    out = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)

    def w(*shape, scale=0.05):
        return rng.standard_normal(shape).astype(np.float32) * scale

    PRE = "language_model.model."
    sh = Shard()

    # ---- model level ----
    sh.bf16(PRE + "embed_tokens.weight", w(VOCAB, HIDDEN), (VOCAB, HIDDEN))
    sh.f32(PRE + "norm.weight", 1.0 + w(HIDDEN, scale=0.02), (HIDDEN,))
    sh.f32(PRE + "output_attn_res_norm.weight", 1.0 + w(HIDDEN, scale=0.02), (HIDDEN,))
    sh.f32(PRE + "output_attn_res_proj.weight", w(1, HIDDEN), (1, HIDDEN))
    sh.bf16("language_model.lm_head.weight", w(VOCAB, HIDDEN), (VOCAB, HIDDEN))

    mla_zero_based = {x - 1 for x in FULL_ATTN_1BASED}

    for L in range(LAYERS):
        p = PRE + f"layers.{L}."
        sh.f32(p + "input_layernorm.weight", 1.0 + w(HIDDEN, scale=0.02), (HIDDEN,))
        sh.f32(p + "post_attention_layernorm.weight", 1.0 + w(HIDDEN, scale=0.02), (HIDDEN,))
        sh.f32(p + "self_attention_res_norm.weight", 1.0 + w(HIDDEN, scale=0.02), (HIDDEN,))
        sh.f32(p + "self_attention_res_proj.weight", w(1, HIDDEN), (1, HIDDEN))
        sh.f32(p + "mlp_res_norm.weight", 1.0 + w(HIDDEN, scale=0.02), (HIDDEN,))
        sh.f32(p + "mlp_res_proj.weight", w(1, HIDDEN), (1, HIDDEN))

        if L in mla_zero_based:
            a = p + "self_attn."
            sh.bf16(a + "q_a_proj.weight", w(Q_LORA, HIDDEN), (Q_LORA, HIDDEN))
            sh.f32(a + "q_a_layernorm.weight", 1.0 + w(Q_LORA, scale=0.02), (Q_LORA,))
            sh.bf16(a + "q_b_proj.weight", w(N_HEADS * QH, Q_LORA), (N_HEADS * QH, Q_LORA))
            sh.bf16(a + "kv_a_proj_with_mqa.weight",
                    w(KV_LORA + QK_ROPE, HIDDEN), (KV_LORA + QK_ROPE, HIDDEN))
            sh.f32(a + "kv_a_layernorm.weight", 1.0 + w(KV_LORA, scale=0.02), (KV_LORA,))
            sh.bf16(a + "kv_b_proj.weight",
                    w(N_HEADS * (QK_NOPE + V_HEAD), KV_LORA),
                    (N_HEADS * (QK_NOPE + V_HEAD), KV_LORA))
            sh.bf16(a + "g_proj.weight", w(N_HEADS * V_HEAD, HIDDEN), (N_HEADS * V_HEAD, HIDDEN))
            sh.bf16(a + "o_proj.weight", w(HIDDEN, N_HEADS * V_HEAD), (HIDDEN, N_HEADS * V_HEAD))
        else:
            a = p + "self_attn."
            sh.bf16(a + "q_proj.weight", w(P, HIDDEN), (P, HIDDEN))
            sh.bf16(a + "k_proj.weight", w(P, HIDDEN), (P, HIDDEN))
            sh.bf16(a + "v_proj.weight", w(P, HIDDEN), (P, HIDDEN))
            sh.bf16(a + "g_proj.weight", w(P, HIDDEN), (P, HIDDEN))
            # conv kernels ship rank-3 [P][1][K]; taps mildly positive so the causal
            # conv passes signal through
            sh.f32(a + "q_conv1d.weight", 0.25 + w(P, 1, CONV_K, scale=0.05), (P, 1, CONV_K))
            sh.f32(a + "k_conv1d.weight", 0.25 + w(P, 1, CONV_K, scale=0.05), (P, 1, CONV_K))
            sh.f32(a + "v_conv1d.weight", 0.25 + w(P, 1, CONV_K, scale=0.05), (P, 1, CONV_K))
            sh.bf16(a + "f_a_proj.weight", w(KDA_HDIM, HIDDEN), (KDA_HDIM, HIDDEN))
            sh.bf16(a + "f_b_proj.weight", w(P, KDA_HDIM), (P, KDA_HDIM))
            sh.bf16(a + "b_proj.weight", w(KDA_HEADS, HIDDEN), (KDA_HEADS, HIDDEN))
            # A_log ships padded to head_dim with only the first KDA_HEADS meaningful
            alog = np.zeros(KDA_HDIM, dtype=np.float32)
            alog[:KDA_HEADS] = w(KDA_HEADS, scale=0.5)
            sh.f32(a + "A_log", alog, (KDA_HDIM,))
            sh.f32(a + "dt_bias", w(P, scale=0.2), (P,))
            sh.f32(a + "o_norm.weight", 1.0 + w(KDA_HDIM, scale=0.02), (KDA_HDIM,))
            sh.bf16(a + "o_proj.weight", w(HIDDEN, P), (HIDDEN, P))

        if L == 0:
            m = p + "mlp."
            sh.bf16(m + "gate_proj.weight", w(DENSE_INTER, HIDDEN), (DENSE_INTER, HIDDEN))
            sh.bf16(m + "up_proj.weight", w(DENSE_INTER, HIDDEN), (DENSE_INTER, HIDDEN))
            sh.bf16(m + "down_proj.weight", w(HIDDEN, DENSE_INTER), (HIDDEN, DENSE_INTER))
        else:
            m = p + "block_sparse_moe."
            sh.f32(m + "gate.weight", w(N_EXPERTS, HIDDEN, scale=0.2), (N_EXPERTS, HIDDEN))
            sh.f32(m + "gate.e_score_correction_bias", w(N_EXPERTS, scale=0.1), (N_EXPERTS,))
            sh.bf16(m + "routed_expert_down_proj.weight", w(LATENT, HIDDEN), (LATENT, HIDDEN))
            sh.bf16(m + "routed_expert_up_proj.weight", w(HIDDEN, LATENT), (HIDDEN, LATENT))
            sh.f32(m + "routed_expert_norm.weight", 1.0 + w(LATENT, scale=0.02), (LATENT,))
            sh.bf16(m + "shared_experts.gate_proj.weight", w(SI, HIDDEN), (SI, HIDDEN))
            sh.bf16(m + "shared_experts.up_proj.weight", w(SI, HIDDEN), (SI, HIDDEN))
            sh.bf16(m + "shared_experts.down_proj.weight", w(HIDDEN, SI), (HIDDEN, SI))

            # Routed experts, MXFP4. Six tensors per expert, written CONSECUTIVELY so
            # each expert is one contiguous run (the fast path the real checkpoint
            # takes). Scales stay near 127 (unit) and never 255 (NaN by spec).
            for E in range(N_EXPERTS):
                e = m + f"experts.{E}."
                for nm, rows, cols in (("w1", MOE_INTER, LATENT),
                                       ("w2", LATENT, MOE_INTER),
                                       ("w3", MOE_INTER, LATENT)):
                    nib = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
                    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
                    scales = rng.integers(123, 128, size=(rows, cols // 32), dtype=np.uint8)
                    sh.u8(e + nm + ".weight_packed", packed, packed.shape)
                    sh.u8(e + nm + ".weight_scale", scales, scales.shape)

    sh.write(os.path.join(out, "model-00001-of-00001.safetensors"))

    # ---- config.json, the NESTED released shape ----
    cfg = {
        "model_type": "kimi_k3",
        "text_config": {
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-5,
            "num_attention_heads": N_HEADS,
            "q_lora_rank": Q_LORA,
            "kv_lora_rank": KV_LORA,
            "qk_nope_head_dim": QK_NOPE,
            "qk_rope_head_dim": QK_ROPE,
            "v_head_dim": V_HEAD,
            "mla_use_output_gate": True,
            "num_experts": N_EXPERTS,
            "num_experts_per_token": TOPK,
            "num_shared_experts": N_SHARED,
            "routed_expert_hidden_size": LATENT,
            "moe_intermediate_size": MOE_INTER,
            "routed_scaling_factor": 1.0,
            "moe_renormalize": True,
            "latent_moe_use_norm": True,
            "first_k_dense_replace": 1,
            "intermediate_size": DENSE_INTER,
            "attn_res_block_size": ATTN_RES_BLOCK,
            "activation_situ_beta": 4.0,
            "activation_situ_linear_beta": 25.0,
            "max_position_embeddings": MAX_POS,
            "linear_attn_config": {
                "num_heads": KDA_HEADS,
                "head_dim": KDA_HDIM,
                "short_conv_kernel_size": CONV_K,
                "gate_lower_bound": -5.0,
                "full_attn_layers": FULL_ATTN_1BASED,
            },
        },
    }
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    total = sum(len(raw) for _, _, raw, _ in sh.entries)
    print(f"conform model: {len(sh.entries)} tensors, {total/1e3:.1f} KB -> {out} "
          f"(seed {seed})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
