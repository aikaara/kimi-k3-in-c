#!/usr/bin/env python
"""
k3_vit_ref.py - a pure-PyTorch reference for MoonViT-V2, the Kimi K3 vision tower.

WHY THIS EXISTS
    Same two-tier strategy as k3_ref.py: this file is the porting target and the
    oracle for src/vision/k3_vit.c. It is deliberately naive - no fusion, no
    flash-attention, no einops - and is written to be read line by line while
    writing C. tools/emit_vit_fixture.py drives it to produce the committed
    fixture under tests/fixtures/vit/.

WHAT IS PINNED AND WHAT IS INFERRED
    The K3 technical report (2.4, Table 1) pins for MoonViT-V2: 27 layers, ~401M
    parameters, 12 attention heads, patch size 14, RMSNorm with NO bias terms in
    the linear and attention projections, pixel-shuffle 2x2 before a lightweight
    MLP projector into the LLM (hidden 7168), inputs up to 3584x3584, trained
    from scratch with next-token prediction. It does NOT restate the internals.
    Everything else follows the MoonViT lineage (Kimi-VL -> K2.5), which the
    report says the pathway "follows the overall design of". Each inferred choice
    is marked LINEAGE below and tabulated in docs/VISION.md:

      LINEAGE  interpolated learned absolute pos-emb PLUS 2D rotary on q/k
      LINEAGE  2D RoPE: NeoX half-rotation, theta 10000, first half of the angle
               slots from the patch ROW, second half from the COLUMN
      LINEAGE  pre-norm blocks: h += Attn(RMSNorm(h)); h += MLP(RMSNorm(h))
      LINEAGE  softmax scale head_dim^-0.5
      LINEAGE  plain GELU tower MLP (exact erf form, torch's default). The
               SiTU-GLU named in the report is the LLM's activation, not the
               tower's; the MoonViT lineage uses a standard GELU MLP.
      LINEAGE  patch embedding = ONE unbiased linear over the 14x14x3 patch,
               pixel order CHANNEL-PLANAR (a conv2d weight [h][3][14][14]
               flattens to exactly this layout)
      LINEAGE  final RMSNorm before the merge; projector = fc1 -> GELU -> fc2,
               biases OPTIONAL (the tower is bias-free by report; the lineage
               projector carries biases)
      DEVIATION pos-emb interpolation is BILINEAR here (lineage: bicubic); both
               sides of the gate use the same kernel, revisit on the real
               checkpoint.

VIDEO IS OUT OF SCOPE
    The report factorises attention into intra-frame spatial and inter-frame
    temporal passes. This reference implements the SPATIAL pass over one image,
    which is the complete computation for still images.

EXACTNESS CONTRACT WITH THE C SIDE
    The preprocessor (snap, bilinear resize, normalise) and the pos-emb
    interpolation are computed in float64 with the SAME expressions as the C
    code, so their float32 results are bit-identical; matmuls, softmax and GELU
    differ only in accumulation order, which the fixture tolerance covers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- config
@dataclass
class VitConfig:
    """Field names mirror K3VitCfg in include/k3/k3_vit.h."""
    depth: int = 27           # REPORT-PINNED for the real tower
    hidden: int = 1152        # lineage guess; the real value comes from config.json
    heads: int = 12           # REPORT-PINNED (Table 1)
    mlp_inter: int = 4304
    patch: int = 14           # REPORT-PINNED
    merge: int = 2            # REPORT-PINNED (pixel-shuffle 2x2)
    proj_hidden: int = 4608
    out_hidden: int = 7168    # the LLM width
    max_side: int = 3584      # REPORT-PINNED
    pos_grid: int = 64        # P0: the learned pos-emb ships as P0 x P0
    rms_eps: float = 1e-5
    mean: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    std: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])


def tiny_vit_config() -> VitConfig:
    """Small enough to commit, big enough that nothing degenerates: two blocks
    (residual wiring is exercised across a block boundary), two heads (head
    striding), head_dim 16 (the 2D rope needs a multiple of 4), a 4x4 learned
    grid (interpolation to 6x4 and 4x4 patch grids is real work, not identity),
    and mlp_inter != hidden so the binder's fc0/fc1 shape disambiguation stays
    live. Patch stays 14: shrinking it would silently change the one constant
    the report pins hardest."""
    return VitConfig(depth=2, hidden=32, heads=2, mlp_inter=64, patch=14,
                     merge=2, proj_hidden=96, out_hidden=48, max_side=3584,
                     pos_grid=4, rms_eps=1e-5,
                     mean=[0.48145466, 0.4578275, 0.40821073],
                     std=[0.26862954, 0.26130258, 0.27577711])


# ----------------------------------------------------------------- preprocessing
def snap(c: VitConfig, w: int, h: int) -> tuple[int, int]:
    """Mirror of k3_vit_snap: sides snap to multiples of patch*merge, aspect
    preserved by one scale, longest side capped, at least one merged patch.
    floor(x + 0.5), NOT Python's banker round: the two sides must agree."""
    unit = c.patch * c.merge
    lng = max(w, h)
    s = 1.0
    if lng > c.max_side:
        s = float(c.max_side) / float(lng)
    maxu = max(c.max_side // unit, 1)
    wu = math.floor(w * s / unit + 0.5)
    hu = math.floor(h * s / unit + 0.5)
    wu = min(max(wu, 1), maxu)
    hu = min(max(hu, 1), maxu)
    return wu * unit, hu * unit


def _bilinear_axis(n_out: int, n_in: int):
    """align_corners=False sampling: src = (dst+0.5)*in/out - 0.5, weight taken
    BEFORE the index clamp (replicate at the border). float64 throughout."""
    f = (torch.arange(n_out, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5
    i0 = torch.floor(f)
    d = f - i0
    i0 = i0.long()
    i1 = (i0 + 1).clamp(0, n_in - 1)
    i0 = i0.clamp(0, n_in - 1)
    return i0, i1, d


def preprocess(c: VitConfig, rgb: torch.Tensor, w: int, h: int) -> torch.Tensor:
    """uint8 [h, w, 3] -> float32 [3, H, W], resized to the snapped grid and
    normalised (x/255 - mean)/std. Identical arithmetic to vit_preprocess()."""
    W, H = snap(c, w, h)
    src = rgb.to(torch.float64)                       # [h, w, 3]
    x0, x1, dx = _bilinear_axis(W, w)
    y0, y1, dy = _bilinear_axis(H, h)
    top = (1.0 - dx)[None, :, None] * src[y0][:, x0] + dx[None, :, None] * src[y0][:, x1]
    bot = (1.0 - dx)[None, :, None] * src[y1][:, x0] + dx[None, :, None] * src[y1][:, x1]
    img = (1.0 - dy)[:, None, None] * top + dy[:, None, None] * bot      # [H, W, 3]
    mean = torch.tensor(c.mean, dtype=torch.float64)
    std = torch.tensor(c.std, dtype=torch.float64)
    img = (img / 255.0 - mean) / std
    return img.permute(2, 0, 1).to(torch.float32)     # planar CHW, like the C side


# --------------------------------------------------------------------- pieces
class RMSNorm(nn.Module):
    """Same as k3_ref.py: float32 upcast, eps inside the rsqrt."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        d = x.float()
        d = d * torch.rsqrt(d.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * d).to(x.dtype)


def rope_2d(hp: int, wp: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables [hp*wp, head_dim/2] in float64. Angle slot i pairs element
    i with element i + head_dim/2 (NeoX half rotation); slots [0, d/4) rotate
    with the patch ROW, slots [d/4, d/2) with the COLUMN; theta 10000."""
    rot = head_dim // 4
    j = torch.arange(rot, dtype=torch.float64)
    inv = 10000.0 ** (-2.0 * j / (2.0 * rot))
    rows = torch.arange(hp, dtype=torch.float64)[:, None] * inv[None, :]   # [hp, rot]
    cols = torch.arange(wp, dtype=torch.float64)[:, None] * inv[None, :]   # [wp, rot]
    ang = torch.cat([rows[:, None, :].expand(hp, wp, rot),
                     cols[None, :, :].expand(hp, wp, rot)], dim=-1)        # [hp,wp,d/2]
    ang = ang.reshape(hp * wp, head_dim // 2)
    return ang.cos(), ang.sin()


def rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [np, heads, d]; cos/sin [np, d/2] float64. Applied in float64 and cast
    back, mirroring the C code's double-precision rotation of float values."""
    half = x.shape[-1] // 2
    a = x[..., :half].double()
    b = x[..., half:].double()
    co = cos[:, None, :]
    si = sin[:, None, :]
    return torch.cat([(a * co - b * si), (b * co + a * si)], dim=-1).float()


class Block(nn.Module):
    """LINEAGE: pre-norm, unbiased qkv/out projections, softmax scale d^-0.5,
    full bidirectional attention, exact-GELU MLP."""

    def __init__(self, c: VitConfig):
        super().__init__()
        self.c = c
        self.norm1 = RMSNorm(c.hidden, c.rms_eps)
        self.wqkv = nn.Linear(c.hidden, 3 * c.hidden, bias=False)  # rows: q, k, v
        self.wo = nn.Linear(c.hidden, c.hidden, bias=False)
        self.norm2 = RMSNorm(c.hidden, c.rms_eps)
        self.fc0 = nn.Linear(c.hidden, c.mlp_inter, bias=False)    # lineage naming
        self.fc1 = nn.Linear(c.mlp_inter, c.hidden, bias=False)

    def forward(self, x, cos, sin):
        npos, hid = x.shape
        heads = self.c.heads
        d = hid // heads

        xn = self.norm1(x)
        qkv = self.wqkv(xn)                                        # [np, 3*hid]
        q = qkv[:, :hid].view(npos, heads, d)
        k = qkv[:, hid:2 * hid].view(npos, heads, d)
        v = qkv[:, 2 * hid:].view(npos, heads, d)
        q = rope_apply(q, cos, sin)
        k = rope_apply(k, cos, sin)

        scale = 1.0 / math.sqrt(d)
        outs = []
        for hh in range(heads):                                    # naive on purpose
            att = (q[:, hh] @ k[:, hh].T) * scale
            att = att.softmax(-1)                                  # NO mask: bidirectional
            outs.append(att @ v[:, hh])
        x = x + self.wo(torch.cat(outs, dim=-1))

        x = x + self.fc1(F.gelu(self.fc0(self.norm2(x))))          # exact erf GELU
        return x


class MoonVitRef(nn.Module):
    def __init__(self, c: VitConfig):
        super().__init__()
        self.c = c
        # ONE unbiased linear over the channel-planar patch vector. Stored conv
        # shaped [hidden][3][p][p] so the checkpoint's own layout is the fixture's.
        self.patch_embed = nn.Parameter(torch.zeros(c.hidden, 3, c.patch, c.patch))
        self.pos_emb = nn.Parameter(torch.zeros(c.pos_grid, c.pos_grid, c.hidden))
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.depth)])
        self.final_norm = RMSNorm(c.hidden, c.rms_eps)
        mv = c.merge * c.merge * c.hidden
        # LINEAGE: the projector may carry biases (the tower must not).
        self.linear_1 = nn.Linear(mv, c.proj_hidden, bias=True)
        self.linear_2 = nn.Linear(c.proj_hidden, c.out_hidden, bias=True)

    def interp_pos(self, hp: int, wp: int) -> torch.Tensor:
        """Bilinear, align_corners=False, float64 weights over the fp32 grid -
        the same arithmetic as vit_add_pos_emb. [hp*wp, hidden] float64."""
        g = self.c.pos_grid
        pe = self.pos_emb.detach().double()                        # [g, g, hid]
        x0, x1, dx = _bilinear_axis(wp, g)
        y0, y1, dy = _bilinear_axis(hp, g)
        top = (1.0 - dx)[None, :, None] * pe[y0][:, x0] + dx[None, :, None] * pe[y0][:, x1]
        bot = (1.0 - dx)[None, :, None] * pe[y1][:, x0] + dx[None, :, None] * pe[y1][:, x1]
        out = (1.0 - dy)[:, None, None] * top + dy[:, None, None] * bot
        return out.reshape(hp * wp, self.c.hidden)

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor, w: int, h: int) -> dict:
        """rgb uint8 [h, w, 3]. Returns every stage the C test compares."""
        c = self.c
        p, m = c.patch, c.merge
        W, H = snap(c, w, h)
        wp, hp = W // p, H // p
        img = preprocess(c, rgb, w, h)                             # [3, H, W]

        # patchify: [hp*wp, 3*p*p] channel-planar, row-major grid order
        patches = img.view(3, hp, p, wp, p).permute(1, 3, 0, 2, 4).reshape(hp * wp, 3 * p * p)
        wmat = self.patch_embed.detach().view(c.hidden, 3 * p * p)
        x = patches @ wmat.T                                       # [np, hid]
        stages = {"snapped": (W, H), "patchify": x.clone()}

        x = (x.double() + self.interp_pos(hp, wp)).float()
        stages["embed"] = x.clone()

        cos, sin = rope_2d(hp, wp, c.hidden // c.heads)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin)
            stages[f"block_{i}"] = x.clone()

        x = self.final_norm(x)
        stages["final_norm"] = x.clone()

        # pixel-shuffle merge: 2x2 neighbourhoods concatenated ROW-MAJOR within
        # the neighbourhood, merged rows emitted row-major over the merged grid
        hm, wm = hp // m, wp // m
        merged = (x.view(hm, m, wm, m, c.hidden)
                   .permute(0, 2, 1, 3, 4)
                   .reshape(hm * wm, m * m * c.hidden))
        stages["merged"] = merged.clone()

        y = F.gelu(self.linear_1(merged))
        y = self.linear_2(y)
        stages["projected"] = y.clone()
        return stages


def ntokens(c: VitConfig, w: int, h: int) -> int:
    """Mirror of k3_vit_ntokens."""
    W, H = snap(c, w, h)
    unit = c.patch * c.merge
    return (W // unit) * (H // unit)
