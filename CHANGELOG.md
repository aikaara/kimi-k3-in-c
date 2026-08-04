# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **GPU support (CUDA).** A hand-written backend (`src/gpu/k3_gpu.cu`) mirroring every
  CPU kernel, for NVIDIA A100 (sm_80) and L40/L40S (sm_89). VRAM is a dial like RAM:
  pinned trunk prefix + host→device streaming ring, a device-side MXFP4 expert LRU,
  and the KV cache in HBM in the compressed-latent layout. `make gpu` /
  `cmake -DK3_CUDA=ON`; CI compiles both archs (`make gpu-check`). Not bit-identical
  to the CPU path — gated by token/logit conformance (`tools/gpu_conform.sh`). See
  `docs/GPU.md`, including an honest throughput model for the 300–400 tok/s target.
- **HTTP serving.** `k3-serve` (`src/server`): an HTTP/1.1 + SSE server exposing the
  **Anthropic Messages API** (`/v1/messages`) and the **OpenAI Responses API**
  (`/v1/responses`), plus `/v1/chat/completions`, `/v1/models`, `/healthz`. End-to-end
  tested over a real socket with a fake backend (`test_server`). See `docs/SERVING.md`.
- **XTML chat template.** The K3 chat format (`[open]`/`[sep]`/`[close]`/
  `[end_of_msg]`, think/response/tools channels, typed tool calls) — encoder and
  streaming parser (`src/chat`), 94-check test with a synthetic tokenizer. A question
  is now answered, not completed.
- **Native vision.** MoonViT-V2 (`src/vision`): 27-layer tower, pixel-shuffle merge,
  MLP projector, with a committed PyTorch reference and fixture (34-check test).
  Projected rows enter the decoder via the engine's embedding-injection path.
- **Full context length.** The ceiling now comes from `max_position_embeddings` (1M),
  not a compile-time constant. A **compressed-latent KV cache** (`--kv latent`,
  `k3_mla_latent`) stores ~55 KB/position instead of 2.37 MB (GATE 4), and **chunked
  prefill** lets long prompts complete in fixed memory.
- **Sampling.** Opt-in temperature + nucleus (top-p), seeded and reproducible; greedy
  remains the default so the equivalence gates hold.
- **Engine library** (`include/k3/k3_engine.h`): setup, chunked prefill and the decode
  loop behind one API shared by the CLI, the server and the tests.
- **Deployment.** A CUDA `Dockerfile` and a Modal app (`deploy/`) to run the server on
  an A100 80 GB.

### Changed

- The `k3` CLI is now a thin client of the engine library; new flags `--kv`, `--chunk`,
  `--max-positions`, `--temp`, `--top-p`, `--seed`, `--gpu`, `--vram-gb`, `--list-gpus`.

## [0.1.0] - 2026-07-31

First public release.

### Added

- Full 93-layer Kimi K3 inference: 69 KDA + 24 Gated MLA layers, 896 routed experts with
  top-16 selection, SiTU-GLU, Attention Residuals, native MXFP4 expert weights.
- **Trunk streaming**, which turns the memory budget into a dial rather than a floor. The
  model runs in 8 GB and in 224 GB and produces byte-identical output at every budget
  measured in between.
- MXFP4 matmul that consumes packed nibbles directly, never materialising a dequantised
  expert.
- BPE tokenizer in C, reading the released `tiktoken.model` directly, text in, text out
  with no external step.
- Config reader that loads the checkpoint's own `config.json` and **refuses** a config it
  cannot fully understand rather than defaulting missing fields.
- Incremental decode with a KV cache and carried recurrent state, verified to produce the
  same tokens as full recompute.
- Named memory presets (`--preset laptop|desktop|workstation|server|max`) derived from
  the measured memory ladder.
- `scripts/k3-doctor.sh`, reports whether a machine can run the model, which preset
  fits, and how fast its storage is.
- `scripts/download-model.sh`, fetches the checkpoint and verifies it byte-exactly
  against the published total, because a partial download produces wrong output silently.
- Test suite that runs entirely without model weights: op fixtures, expert cache,
  safetensors reader, config reader, and end-to-end oracle gates (teacher forcing,
  greedy decode, and incremental decode).
- CI: build matrix across GCC and Clang, warnings-as-errors, ASan and UBSan, Python and
  shell lint. Tokenizer parity is built and reported but CANNOT gate on a clean
  checkout, because it needs the vocabulary that ships with the model weights; run
  `make tok` locally against a downloaded checkpoint.

### Known limitations

- No chunked prefill, so long prompts are impractical despite a 32k context ceiling.
- Greedy decoding only; no chat template; no serving layer; no vision; CPU only.

See [docs/ROADMAP.md](docs/ROADMAP.md).

[Unreleased]: https://github.com/FareedKhan-dev/kimi-k3-in-c/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/FareedKhan-dev/kimi-k3-in-c/releases/tag/v0.1.0
