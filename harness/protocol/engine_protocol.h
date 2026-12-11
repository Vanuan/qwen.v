#ifndef QWEN4_ENGINE_PROTOCOL_H
#define QWEN4_ENGINE_PROTOCOL_H

/*
 * Qwen4 engine <-> Bun gateway wire contract.
 *
 * Transport: SOCK_STREAM Unix domain socket (default /tmp/engine.sock).
 * Encoding:  UTF-8 JSON, exactly one object per LF-terminated line (NDJSON).
 *
 * There are no packed binary structs on this wire. The C/V side parses text
 * frames; the constants below are the shared vocabulary. The authoritative
 * TypeScript definitions live in ../src/protocol.ts.
 */

#define QWEN4_PROTOCOL_VERSION          1u

/* A single frame (line) must not exceed this; reject and close on overflow. */
#define QWEN4_MAX_FRAME_BYTES           (8u * 1024u * 1024u)
/* Gateway-side HTTP cap; the engine should only ever see a rendered prompt. */
#define QWEN4_MAX_PROMPT_BYTES          (32u * 1024u * 1024u)

/* Bun -> engine */
#define QWEN4_OP_GENERATE               "generate"
#define QWEN4_OP_CANCEL                 "cancel"

/* Engine -> Bun */
#define QWEN4_OP_META                   "meta"
#define QWEN4_OP_TOKEN                  "tok"
#define QWEN4_OP_DONE                   "done"
#define QWEN4_OP_ERROR                  "err"

/* done.reason */
#define QWEN4_DONE_STOP                 "stop"
#define QWEN4_DONE_LENGTH               "length"
#define QWEN4_DONE_ABORT                "abort"
#define QWEN4_DONE_ERROR                "error"

/* err.code values the gateway maps to HTTP status codes. */
#define QWEN4_ERR_CONTEXT_LENGTH        "context_length_exceeded"
#define QWEN4_ERR_PROMPT_TOO_LONG       "prompt_too_long"
#define QWEN4_ERR_INVALID_REQUEST       "invalid_request"
#define QWEN4_ERR_UNSUPPORTED           "unsupported"
#define QWEN4_ERR_TOOL_PARSE            "tool_parse_error"
#define QWEN4_ERR_MODEL_NOT_LOADED      "model_not_loaded"
#define QWEN4_ERR_BUSY                  "busy"
#define QWEN4_ERR_CANCELLED             "cancelled"
#define QWEN4_ERR_INTERNAL              "internal"

/*
 * This checkpoint's added_tokens_decoder ids (NOT the Qwen3 151xxx ids).
 * The engine stops before emitting QWEN4_ID_EOS or QWEN4_ID_IM_END.
 */
#define QWEN4_ID_EOS                    248044u
#define QWEN4_ID_IM_START               248045u
#define QWEN4_ID_IM_END                 248046u
#define QWEN4_ID_TOOL_CALL_OPEN         248058u
#define QWEN4_ID_TOOL_CALL_CLOSE        248059u
#define QWEN4_ID_TOOL_RESPONSE_OPEN     248066u
#define QWEN4_ID_TOOL_RESPONSE_CLOSE    248067u
#define QWEN4_ID_THINK_OPEN             248068u
#define QWEN4_ID_THINK_CLOSE            248069u

/*
 * Required JSON field names, kept here so the engine and gateway cannot drift.
 *
 * generate: req_id, prompt, prompt_ids, snapshot_at, temperature, top_p,
 *           top_k, max_tokens, stop, preserve_thinking, protocol
 * cancel:   req_id
 * meta:     model_id, quant, max_ctx, engine_version (optional: vocab_size,
 *           layers, experts, expert_quant, max_batch, tokenizer, think_open,
 *           think_close)
 * tok:      req_id, text, is_prefill_done (optional: n_tokens, kv_used,
 *           kv_hit_pct on the first emitted frame)
 * done:     req_id, reason (optional: tokens, prompt_tokens, elapsed_ms,
 *           tok_per_s)
 * err:      code, message (optional: req_id, fatal)
 *
 * Engine obligations:
 *   - Listen on the Unix socket; the gateway is the client.
 *   - Require `prompt_ids` (the V tokenizer is pack-time, not runtime JSON).
 *   - Emit `meta` on every accepted connection and after a model reload.
 *   - Detokenize ids on a writer thread; never emit stop-id text in `tok.text`.
 *   - Reuse the longest safe prompt prefix: exact continuation keeps live state;
 *     partial matches restore GDN/PLE/indexer snapshots at or before the LCP.
 *   - Never append a sampled stop token to cached_ids; it was not forwarded.
 *   - Emit `done` or `err` for every accepted `generate`.
 *   - On `cancel`, stop decoding promptly; `done` with reason "abort" is fine.
 *   - `tok.text` may split UTF-8 code points and delimiters arbitrarily.
 */

#endif /* QWEN4_ENGINE_PROTOCOL_H */
