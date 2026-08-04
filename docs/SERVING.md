# Serving: the HTTP API

`k3-serve` (built by `make serve`) exposes Kimi K3 over two API dialects so existing
clients work unchanged:

- **Anthropic Messages** — `POST /v1/messages`
- **OpenAI Responses** — `POST /v1/responses`
- also `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz`

It is plain HTTP/1.1 with SSE streaming and no external dependencies. **Terminate TLS
at a reverse proxy in front of it**; the server itself speaks cleartext.

```bash
make serve
./bin/k3-serve ~/k3model --tok ~/k3model --trunk ~/k3trunk \
     --preset server --port 8399 --api-key sk-yourkey
```

For the GPU build and container/Modal deployment see [deploy/README.md](../deploy/README.md).

## Request flow

Every request becomes one neutral conversation (`K3ChatMsg[]` + options), is
serialised through the **XTML chat template** (`docs`/appendix F; `src/chat`), fed to
the engine, and the generated token stream is parsed back into typed events
(text / thinking / tool-call) that each API renders in its own shape. One worker
decodes requests FIFO from a bounded queue; a full queue returns `429`. A client that
disconnects aborts its decode between tokens.

## Anthropic Messages — `POST /v1/messages`

Supported: `model`, `max_tokens` (required), `system` (string or blocks), `messages`
with text / `image` / `tool_use` / `tool_result` / `thinking` content blocks,
`tools` + `tool_choice`, `temperature`, `top_p`, `stop_sequences`, `stream`, and
`thinking: {type: enabled|disabled}` (mapped to the think channel; `budget_tokens` is
accepted and ignored). Streaming emits the real event sequence — `message_start`,
`content_block_start/delta/stop` (thinking → text → tool_use, correctly indexed),
`message_delta`, `message_stop`, with `ping` keepalives. `stop_reason` is one of
`end_turn`, `max_tokens`, `stop_sequence`, `tool_use`.

## OpenAI Responses — `POST /v1/responses`

Supported: `model`, `input` (string or item array with `input_text` / `input_image` /
`output_text` and function-call items), `instructions` (→ system), `tools`
(flat function shape), `tool_choice`, `temperature`, `top_p`, `max_output_tokens`,
`reasoning: {effort}` (→ thinking-effort option), `stream`. Streaming emits
`response.created` → `response.output_item.added` → `response.output_text.delta` →
… → `response.completed` with sequence numbers. The server is **stateless**:
`store` is ignored and `previous_response_id` is refused with a clear message.

## Sampling

Greedy by default (`temperature` absent or 0), which keeps output reproducible.
`temperature` + `top_p` enable nucleus sampling, seeded per request so a run is
repeatable from its seed. Sampling is opt-in precisely because greedy decode is what
makes output identical across memory budgets — the property the test-suite depends on.

## Vision

Start with `--vision` (needs a `vision_config` and vision-tower shards in the model
directory). Image blocks — Anthropic `image` (base64) and OpenAI `input_image` — are
decoded, run through **MoonViT-V2** (`src/vision`), and the projected rows enter the
decoder exactly where text embeddings would. Built-in image decoders: PPM (P6) and
uncompressed 24/32-bit BMP; PNG/JPEG require building with `stb_image.h`
(`-DK3_HAVE_STB`). Without `--vision`, an image block returns a clear `400` naming the
limitation.

## Testing

`make test` runs `test_server`: it starts the real server on an ephemeral port with a
scripted fake backend (no model) and drives it over a real socket — health, auth,
both API dialects non-stream, tool-call round trips, and error envelopes. The model
path is exercised separately by the engine gates.
