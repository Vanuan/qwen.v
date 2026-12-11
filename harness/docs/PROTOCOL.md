# Engine ↔ Gateway Protocol (v1)

The bare-metal engine has no HTTP server, no JSON chat parser, and no knowledge
of OpenAI request shapes. It accepts a rendered Qwen4 prompt over a Unix domain
socket and streams raw text back. This document is the contract; the TypeScript
source of truth is `src/protocol.ts`, and `protocol/engine_protocol.h` mirrors the
op strings for the engine side.

## Transport

| Property | Value |
| --- | --- |
| Socket | `SOCK_STREAM` Unix domain socket |
| Listener | **Engine** (`--serve-uds`); the Bun gateway connects with `Bun.connect` |
| Default path | `/tmp/engine.sock` (`QWEN4_ENGINE_SOCKET` / 4th CLI arg) |
| Encoding | UTF-8 JSON, one object per LF-terminated line (NDJSON) |
| Direction | Bidirectional, multiplexed |
| Max frame | 8 MiB (`QWEN4_MAX_FRAME_BYTES`) |
| Max prompt | 32 MiB (`QWEN4_MAX_PROMPT_BYTES`) |
| Version | `protocol: 1` on every `generate` |

Both sides must tolerate:

- multiple frames in one read,
- one frame split across arbitrary reads,
- UTF-8 code points split across reads.

A line that fails `JSON.parse` is a protocol error. The gateway drops the broken
request; the engine should close the connection after a malformed client line.

## Frame summary

| Direction | `op` | Purpose |
| --- | --- | --- |
| Bun → Engine | `generate` | Start one completion |
| Bun → Engine | `cancel` | Abort one in-flight completion |
| Engine → Bun | `meta` | Model/engine identity, sent on every connect |
| Engine → Bun | `tok` | Generated text + decode stats |
| Engine → Bun | `done` | Terminal success (stop/length/abort) |
| Engine → Bun | `err` | Terminal failure |

There are no other frame types in v1.

## Bun → Engine

### `generate`

```json
{"op":"generate","req_id":"req_01H...","prompt":"<|im_start|>system\n...<|im_start|>assistant\n","prompt_ids":[248045,846,198,12675,248046,198,248045,74455,198],"snapshot_at":64,"temperature":0.7,"top_p":0.95,"top_k":20,"max_tokens":2048,"stop":["<|im_end|>"],"preserve_thinking":true,"protocol":1}
```

| Field | Type | Notes |
| --- | --- | --- |
| `req_id` | string | Unique per generation; echoed on every response frame |
| `prompt` | string | Fully rendered Qwen4 prompt (debugging/audit) |
| `prompt_ids` | u32[] | **Required by `--serve-uds`.** Exact BPE ids from the gateway |
| `snapshot_at` | integer | Token index at the end of the system/tools prefix; engine snapshots there |
| `temperature` | number | Clamped by the gateway to `[0.2, 2.0]` |
| `top_p` | number | `(0, 1]` |
| `top_k` | integer | `1..200` |
| `max_tokens` | integer | Decode budget; the engine may stop earlier |
| `stop` | string[] | Includes `<|im_end|>`; not emitted in `tok.text` |
| `preserve_thinking` | boolean | Gateway default is `true` to keep KV prefix hits |
| `protocol` | integer | `1` |

The engine must reject a malformed frame with `err` (or close), never guess.

### `cancel`

```json
{"op":"cancel","req_id":"req_01H..."}
```

Sent when the HTTP client aborts or the SSE stream is cancelled. After
`cancel`, the engine must stop decoding promptly. It may still emit one final
`done` with `reason:"abort"`; the gateway ignores frames for ids it has already
released.

## Engine → Bun

### `meta`

Sent once per accepted connection and after a model reload.

```json
{"op":"meta","model_id":"qwen4-35b-a3b","quant":"IQ3_XXS","max_ctx":8192,"engine_version":"0.4.2","vocab_size":248320,"layers":40,"experts":256}
```

| Field | Required | Notes |
| --- | --- | --- |
| `model_id` | yes | Advertised by `/v1/models`; matched against the request's `model` |
| `quant` | yes | e.g. `Q4_0`, `Q3_K`, `IQ3_XXS` |
| `max_ctx` | yes | KV capacity; drives prompt-length rejection |
| `engine_version` | yes | Opaque string |
| `vocab_size`, `layers`, `experts`, `expert_quant`, `max_batch`, `tokenizer` | no | Forwarded to the HUD |
| `think_open`, `think_close` | no | Lets the gateway override its parser markers |

`meta` is required before the gateway will accept a request; without it the
gateway returns `503 engine_unavailable`.

### `tok`

```json
{"op":"tok","req_id":"req_01H...","text":"Hel","is_prefill_done":true,"kv_used":1024,"kv_hit_pct":93.5,"n_tokens":1}
```

| Field | Required | Notes |
| --- | --- | --- |
| `req_id` | yes | Routed to the matching request |
| `text` | yes | Raw UTF-8 text from the engine's detokenizer. May split delimiters or code points |
| `is_prefill_done` | yes | `false` until prefill finishes; `true` for decode frames |
| `kv_hit_pct` | no | Prefix hit percentage; sent on the first emitted `tok` frame |
| `n_tokens` | no | Defaults to `1`; used for token accounting |
| `kv_used` | no | Current KV occupancy in tokens |
| `kv_hit_pct` | no | Prompt-prefix cache hit for this request, `0..100` |

`is_prefill_done` is what makes TTFT exact: the gateway timestamps the first
frame with a non-`false` value. Frames with an explicit `false` do not start the
TTFT clock.

Batching is encouraged: sending one `tok` every ~15–20 ms keeps syscall overhead
low while staying inside the gateway's 200 ms SSE cadence.

### `done`

```json
{"op":"done","req_id":"req_01H...","reason":"stop","tokens":182,"prompt_tokens":1180,"elapsed_ms":2411,"tok_per_s":75.5}
```

| Field | Required | Notes |
| --- | --- | --- |
| `req_id` | yes | |
| `reason` | yes | `stop` \| `length` \| `abort` \| `error` |
| `tokens`, `prompt_tokens` | no | Preferred over gateway estimates for `usage` |
| `elapsed_ms`, `tok_per_s` | no | Displayed in the HUD when present |

### `err`

```json
{"op":"err","req_id":"req_01H...","code":"context_length_exceeded","message":"prompt is 9210 tokens, context is 8192","fatal":true}
```

| Field | Required | Notes |
| --- | --- | --- |
| `code` | yes | See table below |
| `message` | yes | Human-readable; shipped to the client |
| `req_id` | no | Omit for connection-level failures |
| `fatal` | no | Defaults to `true`; when true the gateway releases the request |

| `code` | HTTP status |
| --- | --- |
| `context_length_exceeded`, `prompt_too_long` | 413 |
| `invalid_request` | 400 |
| `unsupported`, `tool_parse_error` | 422 |
| `busy` | 429 |
| `cancelled` | 499 |
| `model_not_loaded` | 503 |
| `internal` | 500 |
| anything else | 502 |

## Sequencing

```text
Bun                                   Engine
 |  connect -------------------------->  |
 |  <----------------------------- meta  |
 |  generate(req_A) ------------------>  |
 |  generate(req_B) ------------------>  |   multiplexed
 |  <------------- tok(req_A)            |
 |  <------------- tok(req_B)            |
 |  <------------- done(req_A)           |
 |  cancel(req_B) -------------------->  |
 |  <------------- done(req_B, abort)    |
```

Rules:

1. `meta` precedes any `tok`/`done`/`err`.
2. Every accepted `generate` ends in exactly one terminal frame (`done` or `err`).
3. Frames for different `req_id`s may interleave.
4. `cancel` is advisory and idempotent; a late terminal frame is ignored.
5. Unknown `op` values are protocol errors in v1. Additive fields within a known
   frame are ignored.

## Prefix reuse

The gateway re-sends the rendered conversation every turn. The engine keeps the
last forwarded token sequence (`cached_ids`) and the recurrent state:

- **Exact continuation:** if `prompt_ids` extends `cached_ids` exactly, the live
  state is already at `cached_ids.len`; prefill only the new suffix.
- **Partial match:** compute `lcp = common_prefix(prompt_ids, cached_ids)`, restore
  the highest snapshot with `pos <= lcp`, set `m.pos = snap.pos`, and prefill
  `prompt_ids[snap.pos..]`. Snapshots older than a divergence are invalidated.
- `snapshot_at` marks the end of the system/tools prefix; the engine takes a
  snapshot there on the first request that crosses it.
- A completed turn (stop or max-token cutoff) takes a turn snapshot at the last
  **forwarded** token. A sampled stop token (248046/248044) is not forwarded and
  is therefore not in `cached_ids`.
- `kv_hit_pct = 100 * skipped / prompt_ids.len` is attached to the first `tok`
  frame the writer actually emits (partial UTF-8 tokens may delay it by a frame).

Snapshots cover GDN recurrent state, GDN conv rings, PLE conv, and the indexer
rolling sums. QSA KV/indexer entries before the resume point stay valid; entries
from the resume point are overwritten by the re-prefill.

## Special token IDs

This checkpoint's `tokenizer_config.json` (`added_tokens_decoder`) is the source
of truth. These are **not** the Qwen3 `151xxx` ids.

| Token | ID |
| --- | --- |
| `<|endoftext|>` | 248044 |
| `<|im_start|>` | 248045 |
| `<|im_end|>` | 248046 |
| `<tool_call>` | 248058 |
| `</tool_call>` | 248059 |
| `<tool_response>` | 248066 |
| `</tool_response>` | 248067 |
| `<think>` | 248068 |
| `</think>` | 248069 |

The engine stops before emitting 248044 or 248046. `<think>`/`</think>` and
`<tool_call>`/`</tool_call>` are ordinary `tok.text` content: the gateway's FSM
needs to see them.

## Engine implementation checklist

- Parse NDJSON with a growable line buffer capped at 8 MiB.
- Require `prompt_ids`; return `err unsupported` if absent.
- Detokenize ids on a **writer thread**, never on the decode thread. Hold
  incomplete UTF-8 tails (≤3 bytes) until the next token completes them.
- On `cancel`, stop the decode loop; set a flag checked once per token.
- Never write a stop id (248044/248046) into `tok.text`.
- Set `is_prefill_done:false` on any pre-prefill progress frame, then `true`
  forever after.
- Emit `meta` again after reconnecting or reloading weights.
- Reset KV/GDN state per request when the prompt is a full conversation; a
  future incremental protocol can reuse the longest common prefix.
