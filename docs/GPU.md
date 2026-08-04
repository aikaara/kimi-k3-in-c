# GPU backend

The CUDA backend (`src/gpu/k3_gpu.cu`) runs the per-token arithmetic on one NVIDIA
GPU. It is the same engine and the same memory discipline as the CPU path, one level
up the memory hierarchy: VRAM is a dial, not a floor.

- Build: `make gpu` (or `cmake -DK3_CUDA=ON`). Targets **sm_80 (A100)** and
  **sm_89 (L40/L40S)**. A plain `make` stays CPU-only.
- Use: `k3 <model> --gpu 0 --vram-gb X` or `k3-serve <model> --gpu 0`.
- Compile gate: `make gpu-check` compiles the backend for both archs with no device.
  CI runs it; it does not execute kernels.

## What it does

| Concern | Mechanism |
|---|---|
| Weights too big for HBM | Pin as many dense trunk layers as the budget allows; stream the rest host→device through a double-buffered ring, layer *L+1* uploading under layer *L* on a second stream. |
| Routed experts (1.45 TB) | A device-side MXFP4 LRU cache. Misses pull 17.55 MB from the host cache (which pulls from NVMe). Nibbles are expanded **inside** the matmul, never materialised. |
| KV cache | The **compressed-latent** layout, bf16: ~27.6 KB/position across the 24 MLA layers, so 1M positions is ~28 GB instead of the 2.37 TB the expanded fp32 layout needs. This is what makes the model's full context reachable on one card. |
| Weight binding | The CPU binder's contiguous per-layer blob is uploaded verbatim and every pointer is rebuilt as `dev + (host − host_base)`. No second binding logic to drift. |

## Numerics

Not bit-identical to the CPU path: device reductions accumulate in fp32 where the CPU
uses double, and the KV latent is bf16. The contract is **greedy-token equality plus
logit tolerance** against the CPU oracle, checked by `tools/gpu_conform.sh` on a
machine with a device. `make gpu-check` only proves it compiles.

**This has now been run.** On an NVIDIA A100 80GB (Modal, `deploy/modal_conform.py`,
2026-08-04), against a tiny random checkpoint with the real architecture and on-disk
format (`tools/make_conform_model.py`): argmax match, max relative logit diff
**2.2e-04** against a 1e-2 bar. The first execution campaign surfaced exactly one
kernel bug — the batched MXFP4 down-projection multiplying every expert against
expert 0's activation (see `k3g_mxfp4_gather`'s `xstride` comment) — found by the
per-layer digest bisection (`K3_DEBUG_LAYERS`), which is left in for the next one.

## Throughput: what to actually expect

The original goal was **300–400 tokens/s** on an A100 or L40S. That number is
reachable, but only as **aggregate throughput under batching**, and only with the
active weights **resident in HBM**. Here is the arithmetic, so the target is a plan
rather than a hope.

**Single-sequence decode is bandwidth-bound.** One token activates ~104.2 B
parameters: the 56.7 B always-active params (~113 GB at bf16) plus 16×92 routed
experts (~25.8 GB at MXFP4). Reading ~114 GB from HBM once per token caps a **single
stream** at, on an A100 (~2 TB/s HBM):

```
114 GB / 2 TB/s ≈ 57 ms/token  →  ~17 tok/s, single sequence, ALL weights resident
```

An L40S (~0.86 TB/s, 48 GB) is lower still and cannot hold the resident set at all.
So a lone request is tens of tokens per second, not hundreds — the matvecs are memory
bound, and one sequence reads every active weight for one token of output.

**Batching is what buys the target.** The trunk and each fired expert are read once
per *batch*, not per sequence, so aggregate throughput scales with batch size until
compute-bound (~312 bf16 TFLOP/s ⇒ ~208 GFLOP/token ⇒ a ~1500 tok/s compute ceiling).
A batch of ~20–30 concurrent sequences against resident weights lands in the
**300–400 tok/s aggregate** range. That requires two things this repository does not
yet do, both flagged honestly:

1. **Resident weights.** 113 GB does not fit in one 80 GB A100. The batched regime
   needs the always-active set in HBM: **2×A100 80 GB** (or more L40S) with the trunk
   split across devices, or the trunk pinned and only experts streamed. Streaming the
   trunk from disk per token, as the CPU engine does, caps you at storage bandwidth
   and never reaches hundreds of tok/s.
2. **Continuous batching.** The current backend decodes **one sequence at a time** and
   the server serialises requests through one worker. A batched decode loop (shared
   trunk pass, per-sequence KV, dynamic batch assembly) is the missing piece.

**So, concretely:**

| Setup | Regime | Expected |
|---|---|---|
| 1×A100 80 GB, trunk streamed from NVMe | single stream | storage-bound, single-digit to low-tens tok/s |
| 1×A100 80 GB, most of trunk pinned, experts streamed | single stream | ~15–20 tok/s |
| 2×A100 80 GB, weights resident, **batched** | aggregate | **~300–400 tok/s** (batch ~24), the target |
| L40S ×N, weights resident, batched | aggregate | scales with count; per-card HBM is the limit |

The delivered backend gets the single-stream rows right and makes the resident/latent
memory work; the batched-aggregate row is the next milestone (`docs/ROADMAP.md`).
Reporting it any other way would be dishonest about a memory-bound workload.

## Multi-GPU

Not yet. One device per process today. Tensor/expert parallelism across cards — the
path to the resident-weights batched regime above — is future work; the pointer-
translation binding and the per-layer streaming ring are structured so a device mesh
slots in without touching the kernels.
