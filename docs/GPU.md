# GPU backend

The CUDA backend (`src/gpu/k3_gpu.cu`) executes the exact Kimi K3 checkpoint on one
NVIDIA GPU. A plain `make` stays CPU-only.

- `make gpu`: CUDA 12, sm_80 (A100) and sm_89 (L40/L40S).
- `make gpu-b300`: CUDA 13.1, native sm_103 (B300).
- Run: `k3 <model> --gpu 0 --vram-gb X` or `k3-serve <model> --gpu 0`.
- Numeric gate: `tools/gpu_conform.sh`; Modal wrapper:
  `K3_GPU=B300 uv run modal run deploy/modal_conform.py`.

## One-B300 layout

Modal currently exposes a single B300 with 287.4 GB visible HBM. With a 280 GB
engine budget, allocation order is:

1. activations, recurrent state and compressed bf16 MLA KV;
2. reserve all 113.49 GB of always-active bf16 trunk;
3. give the remaining roughly 160 GB to packed MXFP4 experts.

The earlier fixed 80-slot GPU cache left most of a B300 empty. The cache now expands
to the budget after reserving the complete trunk. `K3_GPU_EXPERT_GB` can cap it.

The optional `K3_GPU_EXPERT_PROFILE` is a ranked text file produced from an earlier
representative routing trace:

```bash
python3 tools/make_expert_profile.py trace.bin expert_profile.txt
K3_GPU_EXPERT_PROFILE=expert_profile.txt ./bin/k3 ... --gpu 0
```

HBM is split into a protected hot pool and an 80-slot transient pool. A hot expert,
once touched, cannot be evicted by cold traffic. Cold and previously unseen experts
still load and execute with their original checkpoint bytes, so the profile changes
residency only—not routing, weights or output. Invalid or missing requested profiles
fail startup rather than silently disabling the policy.

Set `K3_GPU_PROFILE_PRELOAD=1` to pay the protected tier's disk/PCIe fill before the
server accepts traffic. The preload is removed from runtime cache statistics and
trace capture. `deploy/modal_app.py` enables it.

For very large host caches the backend deliberately avoids `cudaHostRegister` over
the whole arena; pinning hundreds of GB can stall startup or exceed locked-memory
limits. `K3_GPU_HOST_REGISTER_GB` controls the registration ceiling (64 GB default).

## Modal shape actually tested

A host-bandwidth probe (since removed from `deploy/`; results kept below)
successfully provisioned exactly one B300 beside Modal's
maximum 64-CPU, 1 TiB host allocation. A 128 GiB read-only streaming reduction
sustained 387.7–401.3 GB/s. Raw output is
[`data/modal-b300-host-bandwidth.txt`](data/modal-b300-host-bandwidth.txt).

The conformance gate compiled native sm_103 and ran the same tiny checkpoint
through CPU and GPU. Both normal LRU and a 24-hot/24-transient profile produced the
same greedy token; maximum relative logit difference was 2.249e-4 against a 1e-2 bar.
This validates execution and cache-policy exactness, not full-model speed.

## The 10-user, 33 token/s SLA

The literal target is a 30.303 ms decode tick containing one token for each of ten
users (330 aggregate token/s). `tools/plan_b300.py` replays a routing trace, trains the
profile on its first half, and evaluates only the second half:

```bash
python3 tools/plan_b300.py tests/fixtures/expert_trace.bin --batch 10 --expert-gb 160
```

That held-out replay averages 8,602 distinct fired experts per ten-token tick. The
unavoidable HBM traffic is therefore approximately:

```text
113.49 GB trunk + 8,602 * 17,547,264 expert bytes = 264.4 GB/tick
264.4 GB / 8,000 GB/s = 33.05 ms/tick (theoretical floor)
```

This floor excludes every multiply, reduction, KV read and kernel launch. Therefore
ordinary one-token continuous batching cannot meet 30.303 ms on one B300, and an A100
is further away: its roughly 2 TB/s HBM cannot read even the trunk once in the SLA.
CUDA flags, larger Linux pages and fused kernels reduce overhead but cannot reduce the
number of exact weight bytes.

The remaining exact-output route is multi-token verification: process two or more
candidate positions per user in one trunk pass, commit only the prefix verified by
the full K3 model, and roll back recurrent/KV state on the first rejection. The draft
may be prompt lookup or an auxiliary predictor, but the verifier remains this exact
checkpoint and sampling contract. At depth two, the measured byte arithmetic has
enough potential throughput only when the second candidate acceptance rate is above
roughly 50%; that acceptance rate and a multi-sequence state scheduler must be measured
before the SLA can be claimed.

## Current boundary

The repository now has the single-B300 resident layout, native build, protected expert
tier, exact cold/unseen fallback, reproducible byte planner, Modal deployment shape,
and B300 numeric gate. The current server still owns one sequence and serialises its
FIFO worker. It does **not** yet implement multi-sequence state or speculative
verification, so it does not claim ten-user/33 token/s service today.

That boundary is intentional: reporting a modelled or tiny-checkpoint number as a
full 1.56 TB, ten-user measurement would be false.
