# Roadmap

Ordered by value, with the reasoning stated so the order can be argued with.

## Done

The items below shipped in the GPU + serving change. Each was previously on this list.

- **Chat template.** The K3 XTML format (`[open]`/`[sep]`/`[close]`/`[end_of_msg]`
  special tokens, think/response/tools channels, typed tool calls) — encoder and a
  streaming parser in `src/chat`, gated by `tests/unit/test_chat.c` (94 checks) with a
  synthetic tokenizer. The engine seeds the generation prefix, so a question is now
  answered rather than completed.
- **Vision.** MoonViT-V2 (`src/vision`): the 27-layer tower, pixel-shuffle merge and
  MLP projector, with a committed PyTorch reference and fixture (`tests/unit/test_vit.c`,
  34 checks). Projected rows enter the decoder via `k3_engine_prefill_embed`.
- **Serving.** `k3-serve` (`src/server`): an HTTP/1.1 server with SSE exposing the
  Anthropic Messages API and the OpenAI Responses API (plus chat/completions, models,
  healthz). End-to-end tested against a fake backend over a real socket
  (`tests/unit/test_server.c`). See `docs/SERVING.md`.
- **Full context, made reachable.** The context ceiling now comes from the config's
  `max_position_embeddings` (1M), not a compile-time constant. A **compressed-latent
  KV cache** (`k3_mla_latent`, `--kv latent`) stores ~55 KB/position instead of
  2.37 MB, gated by GATE 4 of the oracle (same greedy tokens, logits within
  tolerance). **Chunked prefill** lets long prompts complete in fixed memory.
- **Sampling.** Opt-in temperature + nucleus (top-p), seeded and reproducible; greedy
  stays the default so the gates hold.
- **GPU support.** A CUDA backend (`src/gpu/k3_gpu.cu`) for A100 (sm_80), L40/L40S
  (sm_89), and B300 (native sm_103): resident or streamed trunk, protected-profile
  plus transient MXFP4 expert cache, and latent KV in HBM. The one-B300 path keeps
  the full trunk resident and preloads its hot expert tier. See `docs/GPU.md`.
- **Engine as a library.** Setup, chunked prefill and the decode loop moved behind
  `include/k3/k3_engine.h`, shared by the CLI, the server and the tests, so there is
  one decode loop to keep correct.

## Next

## 1. Multi-sequence state + exact multi-token verification

One-token batching of ten users is below the requested 330 tok/s even at the B300's
theoretical HBM bandwidth. The next scheduler therefore needs per-sequence KDA/KV
state plus two-or-more-token exact verification and rollback. It must report accepted
tokens per verifier pass; candidate acceptance, not a paper peak, decides the result.

## 2. Blackwell tensor-core grouped MXFP4

Replace the auditable scalar-nibble conformance kernel with native block-scaled MXFP4
grouped GEMM on sm_103, keeping the current kernel as the oracle/fallback. This removes
arithmetic overhead but not the byte floor documented in `docs/GPU.md`.

## 3. GPU numeric conformance in CI-with-a-runner

`tools/gpu_conform.sh` checks CPU-vs-GPU token/logit agreement, but needs a device.
The Modal B300 gate has passed manually; a scheduled runner would make it continuous.

## 4. Re-run the published campaign under the replicating harness

The measured noise floor is 33% and most published figures are single samples; the
replicating harness (`benchmarks/`) defaults to 3 repeats. Re-run the 12 ladder rungs
and 12 splits and replace the single-sample tables.

## 5. Thread scaling

`OMP_NUM_THREADS` has never been swept on the CPU engine.

## 6. SIMD in the KDA recurrence

Still scalar C on the CPU path; the largest remaining un-vectorised kernel off the I/O
path.

## Explicitly not planned

**A precision dial for the trunk.** The trunk is streamed losslessly rather than
quantised, by design: post-hoc int4 measures ~17% mean relative weight error on K3
attention tensors against ~1% for int8. Streaming costs time, which more memory buys
back; rounding costs accuracy, which nothing does.
