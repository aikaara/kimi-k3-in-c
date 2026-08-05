# Deploying Kimi K3 on a GPU

Two ways to run the GPU server: a plain Docker image, or Modal (which uses the same
Dockerfile). Both give you the HTTP server exposing the **Anthropic Messages API**
(`POST /v1/messages`) and the **OpenAI Responses API** (`POST /v1/responses`), plus
`/v1/chat/completions`, `/v1/models` and `/healthz`.

## What runs where, honestly

Kimi K3 is **1.56 TB on disk** with a **109 GB packed trunk**. An A100 80 GB (or an
L40S 48 GB) cannot hold the resident set — that is the whole design of this engine.
On GPU it keeps as many dense trunk layers pinned in VRAM as the budget allows,
streams the rest per token, and streams the routed experts on demand from the host
cache (which streams from the volume). The **read bandwidth of wherever the
checkpoint and trunk live is the throughput ceiling** (see `docs/GPU.md`), so put
them on the fastest storage you have.

You stage the weights into a volume once; serving mounts them.

## Docker

```bash
# build (sm_80 = A100, sm_89 = L40S; both by default)
docker build -f deploy/Dockerfile -t kimi-k3:gpu .

# run: mount the checkpoint at /model and the packed trunk at /trunk
docker run --gpus all -p 8399:8399 \
  -v /path/to/k3model:/model:ro \
  -v /path/to/k3trunk:/trunk:ro \
  -e K3_VRAM_GB=76 -e K3_API_KEY=sk-yourkey \
  kimi-k3:gpu
```

Then:

```bash
curl localhost:8399/v1/messages -H 'content-type: application/json' \
  -H 'x-api-key: sk-yourkey' -d '{
    "model":"kimi-k3","max_tokens":64,
    "messages":[{"role":"user","content":"The capital of France is"}]}'
```

Environment variables the image honours: `K3_MODEL_DIR` (default `/model`),
`K3_TRUNK_DIR` (`/trunk`), `K3_PORT` (`8399`), `K3_VRAM_GB` (`0` = free VRAM minus
headroom), `K3_API_KEY` (optional auth), `K3_VISION` (set to enable the MoonViT-V2
tower).

## Modal (one B300)

`deploy/modal_app.py` uses exactly one B300, CUDA 13.1/sm_103, 64 CPU cores and 1 TiB
of host RAM. It keeps the full trunk and roughly 160 GB of profiled experts in HBM,
with 80 transient slots for exact cold/unseen fallback.

```bash
pip install modal
modal token new

# 1. stage the weights into Modal Volumes (one-time, ~1.56 TB — edit the source first)
HF_TOKEN=hf_xxx modal run deploy/modal_app.py::stage_model

# 2. serve (ephemeral URL, live reload) or deploy (persistent)
modal serve  deploy/modal_app.py
modal deploy deploy/modal_app.py
```

Set `K3_VRAM_GB` to cap the device budget, `K3_CACHE_GB` for the host expert arena,
and `K3_API_KEY` to require auth. The app caps itself at one container as well as one
GPU and preloads the expert profile before binding the HTTP port.

The deployment is an experimental exact-model layout, not a 33 token/s/user claim.
The current server is still single-sequence; the physical ten-user bound and remaining
multi-token verifier work are in `docs/GPU.md`.

## GPU vs CPU parity

The GPU path is **not** bit-identical to the CPU path (fp32 device reductions vs the
CPU's double accumulators). It is gated by greedy-token equality plus logit tolerance
against the CPU oracle — run `tools/gpu_conform.sh` on a machine with a device to
check it against the tiny model. CI compiles the CUDA backend for both archs but
cannot execute it. See `docs/GPU.md`.
