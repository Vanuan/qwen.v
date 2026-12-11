# Qwen4 Agentic Harness

A zero-runtime-dependency Bun project that sits between an agentic client (Zed +
MCP tools) and the bare-metal Qwen4 engine in the parent directory. It owns
everything the engine deliberately does not: HTTP/SSE, Qwen4 prompt rendering,
streaming reasoning/tool-call parsing, cancellation, and live telemetry.

```text
Zed Agent (+ MCP)                             Browser / phone HUD
POST /v1/chat/completions (SSE)               GET /hud + WS /ws/telemetry
             │                                           ▲
             ▼                                           │ 10 Hz merged frames
┌────────────────────────────────────────────────────────┴─────────┐
│                    BUN GATEWAY + HUD (:8000)                     │
│  auth + validation · Qwen4 renderer · streaming parser · telemetry│
└───────────────────────────────────┬──────────────────────────────┘
                                    │ NDJSON over Unix socket
                                    │ /tmp/engine.sock
                                    ▼
┌───────────────────────────────────────────────────────────────────┐
│                    BARE-METAL INFERENCE ENGINE                    │
│  weights · KV/prefix cache · raw prompt in · raw token text out   │
└───────────────────────────────────────────────────────────────────┘
```

## Quickstart

```sh
cd harness
bun test          # T1–T12 + tokenizer + cross-language echo, no GPU required
bun run demo      # fake engine + HUD on http://127.0.0.1:8000/hud
```

With the real engine:

```sh
# 1. Pack the V detokenizer once (5.6 MB; no JSON parsing at engine runtime)
python3 ../tools/export_tokenizer.py $HOME/qwen4/tokenizer.json ../build/tokenizer.bin

# 2. Start the engine first — it LISTENS on the socket and keeps weights loaded
#    (prints READY once weights are mapped; the gateway reports 503 until then)
../bin/qwen4_serve --serve-uds ../build/full/qwen4_core.q4e ../build/tokenizer.bin 6 /tmp/engine.sock

# 3. Start the gateway with the exact BPE encoder (separate terminal)
QWEN4_TOKENIZER=$HOME/qwen4/tokenizer.json bun run start
# HUD:    http://127.0.0.1:8000/hud
# OpenAI: http://127.0.0.1:8000/v1
# Health: http://127.0.0.1:8000/healthz
```

Point an OpenAI-compatible agent at `http://127.0.0.1:8000/v1` with model id
`qwen4-35b-a3b` (or whatever the engine reports in `meta.model_id`). If
`QWEN4_API_KEY` is set, send `Authorization: Bearer <key>`; the HUD accepts
`/hud?token=<key>` and `/ws/telemetry?token=<key>`.

## Layout

| Path | Role |
| --- | --- |
| `src/server.ts` | `Bun.serve`: routes, SSE framing, engine lifecycle, WS broadcast |
| `src/engine-client.ts` | NDJSON Unix-socket client (`generate`/`cancel`/`meta`) |
| `src/qwen4-template.ts` | Validation, tool-result reorder, ChatML/XML rendering |
| `src/tokenizer.ts` | Exact byte-level BPE prompt encoder (validated vs HF) |
| `src/qwen4-parser.ts` | Streaming FSM: reasoning / content / `<tool_call>` |
| `src/telemetry.ts` | TTFT, tok/s, phase, KV stats, rolling sparkline |
| `src/hw-metrics.ts` | `nvidia-smi` CSV + `/proc/stat` + `/proc/meminfo` |
| `src/hud.html` | Single-file monochrome HUD + canvas sparkline |
| `tests/spec.test.ts` | T1–T10 |
| `tests/gateway.test.ts` | T11–T12 |
| `tests/helpers/mock-engine.ts` | Scripted UDS engine + in-process fake engine |
| `tests/tokenizer.test.ts` | BPE IDs vs HuggingFace fixtures |
| `tests/engine-echo.test.ts` | Bun → V UDS bridge → binary detokenizer |
| `scripts/demo.ts` | Fake-engine HUD demo (`bun run demo`) |
| `docs/PROTOCOL.md` | Authoritative wire contract |
| `protocol/engine_protocol.h` | Op strings/limits for the V/CUDA engine side |
| `../src/uds/` | V UDS bridge, binary detokenizer, UTF-8 buffer |
| `../src/serve_uds.v` | `--serve-uds` / `--uds-echo` engine commands |
| `../tools/export_tokenizer.py` | `tokenizer.json` → `build/tokenizer.bin` |

## Configuration

| Env var | Default | Meaning |
| --- | --- | --- |
| `QWEN4_ENGINE_SOCKET` | `/tmp/engine.sock` | Engine Unix socket |
| `QWEN4_PORT` | `8000` | HTTP port |
| `QWEN4_HOST` | `127.0.0.1` | Bind address (keep loopback unless auth is set) |
| `QWEN4_API_KEY` | unset | If set, `Bearer` auth is required for `/v1/*`, `/hud`, WS |
| `QWEN4_TOKENIZER` | unset | Path to `tokenizer.json`; required by the V engine (`prompt_ids`) |
| `QWEN4_DEFAULT_THINKING` | `1` | `0` starts the parser in `CONTENT` |
| `QWEN4_THINK_OPEN` | `<think>` | Pipe-separated open markers to strip |
| `QWEN4_THINK_CLOSE` | `</think>` | Reasoning close marker |
| `QWEN4_ALLOW_CONTROL_TOKENS` | unset | `1` disables the injection guard (trusted debugging only) |

`createGateway()` also accepts overrides (`thinkOpen`, `thinkClose`,
`defaultThinking`, `maxCtx`, `modelId`, `guardToolResults`,
`rejectToolSchemaRequired`, `maxBodyBytes`, `engine`, `hw`, …) for tests or
embedding.

## HTTP surface

| Route | Notes |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-compatible, streaming and non-streaming |
| `GET /v1/models` | Model id, context window, quantization, engine version |
| `GET /healthz` | Engine link state + uptime |
| `GET /hud` | Monochrome HUD |
| `WS /ws/telemetry` | Merged engine/session/host frames, ~10 Hz |

Streaming emits standard `chat.completion.chunk` objects:

- `delta.reasoning_content` for the thinking trace,
- `delta.content` for the answer,
- `delta.tool_calls[]` with `{index, id, type:"function", function:{name, arguments}}`,
  where `arguments` is a JSON string,
- a final chunk with `finish_reason` (`stop`/`length`/`tool_calls`/`error`),
- `[DONE]`.

Validation failures are JSON errors with OpenAI-shaped bodies. Pre-stream
failures use real HTTP statuses (`400`, `401`, `413`, `422`, `503`). Once an SSE
stream is open, an engine or tool parse failure is sent as a `data: {"error":…}`
frame followed by `[DONE]`, because the status line is already committed.

## Prompt and parser behaviour

- Rendering follows the **Qwen3-Coder** template (the XML tool dialect):
  `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`.
  Consecutive `tool` messages collapse into one `<|im_start|>user` turn with
  multiple `<tool_response>` blocks, so tool results are reordered to match the
  assistant's `tool_calls[]` order before rendering.
- This checkpoint's added tokens are `<|im_start|>` 248045, `<|im_end|>` 248046,
  `<tool_call>` 248058, `</tool_call>` 248059, `<tool_response>` 248066,
  `</tool_response>` 248067, `<think>` 248068, `</think>` 248069. The engine
  stops on 248044 (`<|endoftext|>`) and 248046. (These are **not** the Qwen3
  `151xxx` ids.)
- With `enable_thinking:false` the prompt prefills the empty reasoning block
  `<think>\n\n</think>\n\n`, and the parser starts in `CONTENT`.
- The Bun encoder produces exact `prompt_ids`; the V writer thread detokenizes
  ids, buffers incomplete UTF-8, and frames `tok.text` off the decode thread.
- Tool-call parameter values are coerced using the request's JSON Schema
  (`integer`, `number`, `boolean`, `object`, `array`, `null`), and malformed
  values become `tool_parse_error`.
- The parser starts in `THINKING`, holds only an ambiguous delimiter suffix
  (≤ delimiter length), flushes everything else immediately, treats
  `<tool_call>` as an implicit end of reasoning, and supports open markers both
  in the prompt and at the start of the stream.
- Tool names are validated against `[A-Za-z0-9_.:/-]` and preserved byte for
  byte, so MCP namespaces (`filesystem:read`, `mcp/server.tool`) route correctly.
- User/system text (and, by default, tool results) containing `<|im_start|>`,
  `<|im_end|>`, `<tool_call>`, `<tool_response>` or think markers is rejected
  with `400 control_token_injection`. Set `QWEN4_ALLOW_CONTROL_TOKENS=1` when
  developing the harness itself and pasting its source into a prompt.

## Tests (T1–T12)

| ID | Coverage |
| --- | --- |
| T1 | ChatML rendering, tool preamble, assistant XML calls, sampling clamps |
| T2 | Tool-result reorder, orphan rejection, unmatched-id warning |
| T3 | Injection guard, MCP names, schema `required` policy, `tool_choice` |
| T4 | Every two-way and byte-at-a-time split of think delimiters |
| T5 | Thinking disabled, truncated reasoning, immediate close marker |
| T6 | XML tool calls split at every byte, multi-function blocks, JSON fallback |
| T7 | `<think>`, newline/space-prefixed and absent open markers |
| T8 | Schema coercion for every JSON type; `tool_parse_error` paths |
| T9 | Sequential calls, content between calls, implicit reasoning end, `<|im_end|>` |
| T10 | Real UDS client against a split-frame mock engine; cancel; disconnect |
| T11 | Models/auth, streaming SSE, non-stream usage, 413/422, body cap, abort, offline 503 |
| T12 | HUD HTML, WS telemetry cadence and request totals |
| Prefix | LCP/snapshot-ring logic; `make test-prefix` runs the real-logits gate |

`bun run typecheck` (TypeScript 7, `strict`) is clean.

Gates:

```sh
make test-uds      # V prefix/uds unit tests + this Bun suite
make test-prefix PREFIX_ALLOW_SWAP=1   # real-logits equivalence; auto-selects a nonzero core
```

`PREFIX_CORE=/path/to/core.q4e` overrides the artifact. `--allow-swap` (or
`QWEN4_NO_RAM_GUARD=1`) is the explicit opt-in past the `experts + 2 GiB` guard.
`PREFIX_NO_REBUILD=1` reuses the existing `bin/qwen4_serve` (useful while an
unrelated source file is mid-edit).

## Design decisions and spec deviations

1. **Tokenizer split.** The `.q4e` artifact carries no tokenizer, and V 0.5.3's
   regex engine rejects Qwen's `\p{L}`/lookahead pre-tokenizer. The gateway runs
   the exact byte-level BPE encoder (IDs match `tokenizers` on every fixture), and
   the engine detokenizes ids from a 5.6 MB binary sidecar. This keeps the
   engine's zero-allocation decode loop intact: ids go through a channel to a
   writer thread, which does detokenization, UTF-8 buffering, JSON and socket I/O.
   `bin/qwen4_serve` is a GC build for the long-lived control threads;
   `bin/qwen4_gp107` stays `-gc none` for the deterministic gates.
2. **Template is verified, not guessed.** The renderer mirrors the public
   Qwen3-Coder Jinja template and the checkpoint's `response_template`, which
   declares `<think>` / `</think>` and the `<tool_call>` XML grammar.
3. **MCP names keep their namespaces.** The allowlist was expanded instead of
   aliasing, so the name returned to Zed is exactly the name it sent.
4. **`required` is accepted with a warning.** The Qwen template renders it as
   metadata (`<required>…</required>`), and MCP schemas use it heavily.
   `rejectToolSchemaRequired: true` restores the stricter v1 behaviour.
5. **TTFT only starts on a post-prefill frame.** `is_prefill_done:false` frames
   do not start the clock; engines that omit the field are treated as
   post-prefill.
6. **`preserve_thinking:false` is allowed but warned.** Dropping earlier
   assistant reasoning mutates history and invalidates the KV prefix cache,
   which is the main reason to keep the default `true`.
7. **Streaming tool calls are emitted whole.** Arguments are assembled until
   `</tool_call>` and sent as one `arguments` JSON string. This is valid OpenAI
   streaming and avoids exposing partial XML to the client.
8. **Prefix reuse restores state, it does not truncate KV.** An exact
   continuation keeps the live state and skips the cached prefix. A partial
   match restores the highest snapshot whose position is <= the LCP and
   prefills from there; QSA KV/indexer entries after the resume point are
   overwritten. Snapshots cover GDN recurrent+conv, PLE conv, and the indexer
   rolling sums. Two snapshots are C-malloc'd lazily on first capture (up to
   ~126 MiB): slot 0 is the system/tools prefix (`snapshot_at`), slot 1 is the
   last completed turn. The first `tok` frame carries `kv_hit_pct` (prompt
   tokens skipped).

## Known gaps / next steps

- `make test-prefix` was executed against the real nonzero core
  `$HOME/qwen4/qwen4_core.q4e` with `PREFIX_ALLOW_SWAP=1`:
  `PREFIX snapshot-bytes PASS`; exact, turn and system restores all reported
  `cos=1.000000000` and `max_delta=0`. The synthetic `build/full` core is
  zero-weight, so the gate refuses it (cold logits all zero); `PREFIX_CORE`
  auto-prefers the real core.
- The tree-wide rebuild is currently blocked by unrelated in-progress
  `src/gguf_model.v` changes (`GgufProf`); the gate above used the existing
  `bin/qwen4_serve`. Once that work lands, plain `make test-prefix` rebuilds.
- Snapshots add at most ~126 MiB (2 lazy slots) beyond the arena guard. The
  2 GiB headroom covers it.
- Only `<|im_end|>`/`<|endoftext|>` are stop tokens. User-supplied stop strings
  are accepted but not yet enforced in V.
- `top_p`/`top_k` are forwarded; the current V sampler uses temperature only.
- The gate ran real 35B prefills (300/100/64-token sequences), not a full
  conversation/generation; the UDS protocol path is covered by
  `tests/engine-echo.test.ts`.
- Optional request timeout and per-request cancellation budget.
