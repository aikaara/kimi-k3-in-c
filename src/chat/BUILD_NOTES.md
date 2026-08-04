# XTML chat template module — build notes

Implements `include/k3/k3_chat.h` (the committed contract): the Kimi K3 XTML chat
template encoder and the streaming parser, per the technical report (appendix F,
Fig 16), plus a synthetic-tokenizer test suite that runs with no model files.

## 1. Files added

| File | What it is |
|---|---|
| `include/k3/k3_chat.h` | The public contract. **Not authored here** — materialised unchanged from commit `171dde0` ("feat: define public interfaces…"), which is on a sibling branch and not yet on this one. Zero edits. |
| `src/chat/k3_chat.c` | Encoder + streaming parser implementation. |
| `src/chat/BUILD_NOTES.md` | This file. |
| `src/tokenizer/k3_tok.h` | **Extended, additively** (existing content untouched except one comment realigned to 90 cols): `k3_tok_special_id()` (const-correct added-token lookup by content), `k3_tok_encode_text()` (encode with NO added-token scan, returns the true total even past the caller's cap), `k3_tok_decode_id()` (single-id decode for the streaming parser). The added-token block of `tokenizer_config.json` was already loaded by the existing `k3_tok_load()`; no loader change was needed. |
| `tests/unit/test_chat.c` | Standalone test binary (same harness style as `test_tok`): 94 checks — encoder goldens, parser event streams, round trips. |
| `tests/fixtures/chat/tiktoken.model` | Synthetic vocabulary: ranks 0–255 are the raw bytes (so text encodes to its own UTF-8 bytes and goldens are hand-derivable), ranks 256 `"Zq"` / 257 `"Zqx"` are the only merges (multi-byte-token test). |
| `tests/fixtures/chat/tokenizer_config.json` | `added_tokens_decoder` with the five structural specials at ids 260–264: `[open]` `[sep]` `[close]` `[end_of_msg]` `[media]`. Tests resolve them BY CONTENT via `k3_chat_ids`, never by value. |

The Makefile / CMakeLists were deliberately not touched (out of scope). To wire the
test into `make test`, add a `$(BIN)/test_chat` rule modelled on the `test_tok` one
plus `src/chat/k3_chat.c`, and a run line `./$(BIN)/test_chat tests/fixtures/chat`.

## 2. Exact build & run commands (verified green from the repo root)

```sh
# build (same flag family the Makefile uses for the portable C99 tests):
gcc -O2 -std=c99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla \
    -Wno-unused-parameter -Wno-unused-function \
    -Iinclude -Iinclude/k3 -Ithird_party -Isrc/core -Isrc/io -Isrc/cache \
    -Isrc/model -Isrc/tokenizer -Isrc/chat \
    tests/unit/test_chat.c src/chat/k3_chat.c -o bin/test_chat

# run:
./bin/test_chat tests/fixtures/chat
# -> chat template: 94 passed, 0 failed
```

Also verified:

```sh
# ASan + UBSan build: 94 passed, no errors, no undefined behaviour.
gcc -O1 -g -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla \
    -Wno-unused-parameter -Wno-unused-function \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Iinclude -Iinclude/k3 -Ithird_party -Isrc/core -Isrc/io -Isrc/cache \
    -Isrc/model -Isrc/tokenizer -Isrc/chat \
    tests/unit/test_chat.c src/chat/k3_chat.c -o bin/test_chat_asan
ASAN_OPTIONS=detect_leaks=0 ./bin/test_chat_asan tests/fixtures/chat
```

LeakSanitizer reports only the known process-lifetime allocations inside
`k3_tok_load` / `json.h` (the loader keeps the parsed config strings alive by
design, see the comment in `third_party/tok.h`); zero leak frames are in
`src/chat/k3_chat.c`. `make test` (the full weightless gate) and a rebuild of
`test_tok` against the extended `k3_tok.h` both still pass.

Note on formatting: `.clang-format` exists at the repo root but the existing tree
does not strictly conform to it (e.g. `clang-format --dry-run` flags ~800 lines in
`src/core/k3_ops.c`); the new files follow the tree's actual hand style (4-space
indent, ≤90 columns, K&R braces) rather than machine reformatting.

## 3. Contract deviations

**None.** Every signature in `include/k3/k3_chat.h` is implemented exactly as
committed. One note: the header forward-declares `struct Tok`, while the vendored
`tok.h` defines `Tok` as a typedef of an *anonymous* struct — the two are distinct
C types with the same referent. `k3_chat.c` bridges them with a single documented
pointer cast (`k3c_tok`), all uses read-only.

## 4. Documented policy choices

These are this engine's choices; the report pins the mechanism but not these
details. Each is documented at its point of use in `src/chat/k3_chat.c` (P1–P7 in
the file header) and pinned by tests.

1. **Whitespace (P1).** Exactly one `"\n"` after every `[sep]` — both open-header
   and close-unit — except (a) the final `[sep]` of the generation prefix (the
   model writes the body, which canonically begins with that `"\n"`), and (b) the
   `[sep]`s of an *inline* image element inside body text. A body is therefore
   serialised as `"\n" + body`; the parser strips exactly one leading `"\n"` per
   body and tolerates its absence. Text between two structural tokens is always
   BPE-encoded as ONE contiguous chunk.
2. **Attribute escaping (P2).** In `attr="value"`: `\` → `\\`, `"` → `\"`,
   newline → `\n`. The parser reverses these and maps any other `\x` to literal
   `x` (lenient forward compatibility).
3. **Option-message wording (P3).** Option messages render as
   `[open]message role="system" type="..."[sep]` with natural-language bodies.
   Types emitted: `tool-declare` (lead line + verbatim `tools_json`),
   `thinking-effort`, `tool-choice` (only when not `"auto"`), `response-format`
   (lead line + verbatim body). All wording lives in the single `k3_wording`
   table. `effort` is interpolated verbatim (not validated against low/medium/
   high/max, forward-compatible).
4. **Unknown elements (P4).** Unknown `[open]` tags anywhere — container or body —
   are skipped whole (balanced, depth-counted), emitting nothing; body text
   resumes verbatim afterwards (nothing stripped: inside a body, filler cannot be
   told from content). Known tags in an impossible context (`call` outside
   `tools`, nested `message`, mismatched `[close]`) are parse errors.
5. **Image serialization (P5, inferred).** `[open]image[sep]` + `n_media` copies
   of the `[media]` id + `[close]image[sep]`, inline at the part's position, no
   injected newlines. If the tokenizer has no `[media]` token, encoding an IMAGE
   part fails with an error naming vision support. IMAGE parts are accepted in
   user messages only.
6. **Tool arguments (P6).** String argument bodies are raw text; every other JSON
   type is compact-serialised JSON (`number`/`boolean`/`null`/`array`/`object` in
   the `type` attribute). The parser validates non-string bodies with a strict
   little JSON validator (the vendored `json.h` is too lenient to reject garbage)
   and splices them verbatim into the canonical `args_json`, string values
   re-quoted with the same minimal escaper the encoder uses — so compact input
   round-trips byte-exactly, argument order preserved. A missing `type` attribute
   defaults to `"string"`.
7. **Termination & abrupt stops (P7).** `[end_of_msg]` ends the parse wherever it
   appears outside an element header (unclosed elements tolerated; a half-open
   tool call emits no `TOOL_END`). `finish()` flushes buffered implicit-channel
   text as a final delta and DROPS a torn UTF-8 tail — a partial code point is
   never emitted, which is also the per-feed rule (partial code points buffer
   across feeds).
8. **History semantics.** Thinking mode: every historical assistant message
   carries a `think` channel, even empty. Instruct mode: THINKING parts are
   dropped entirely. A `response` channel is emitted iff the message has at least
   one TEXT part; a `tools` channel iff it has TOOL_CALL parts. Historical
   assistant messages keep their `[end_of_msg]`. A tool message emits one
   `message` element per TOOL_RESULT part (the (tool, index) pair lives on the
   message header). Channel order: think, response, tools; attribute order is
   fixed per element — canonical form must be token-stable or KV-prefix reuse
   breaks.
