/**
 * Wire contract between the Bun gateway and the bare-metal Qwen4 engine.
 *
 * Transport: a bidirectional Unix domain socket carrying one JSON object per
 * line (NDJSON). The engine never sees HTTP, SSE or OpenAI request shapes.
 *
 * This file is the single source of truth for the Bun side. The C header in
 * `protocol/engine_protocol.h` mirrors the op strings and hard limits for the
 * engine side.
 */

export const PROTOCOL_VERSION = 1;

/** Everything on one line must fit; protects the engine's line buffer. */
export const MAX_FRAME_BYTES = 8 * 1024 * 1024;

/** HTTP request cap, checked before JSON.parse. */
export const MAX_BODY_BYTES = 32 * 1024 * 1024;

export const DEFAULT_ENGINE_SOCKET = "/tmp/engine.sock";
export const DEFAULT_MODEL_ID = "qwen4-35b-a3b";
export const DEFAULT_MAX_CTX = 8192;
export const DEFAULT_TEMPERATURE = 0.7;
export const DEFAULT_TOP_P = 0.95;
export const DEFAULT_TOP_K = 20;
export const DEFAULT_MAX_TOKENS = 2048;

/**
 * The engine's sampler has no greedy mode. A value <= 0.2 collapses the
 * distribution and produces degenerate loops on this checkpoint, so the
 * gateway clamps into [MIN_TEMPERATURE, MAX_TEMPERATURE].
 */
export const MIN_TEMPERATURE = 0.2;
export const MAX_TEMPERATURE = 2.0;

export const MAX_STOP_STRINGS = 8;
export const MAX_STOP_LENGTH = 128;

/** Default stop set. `<|im_end|>` closes every ChatML turn. */
export const DEFAULT_STOP = ["<|im_end|>"] as const;

/**
 * Special token IDs for this checkpoint's `tokenizer_config.json`
 * (added_tokens_decoder 248044..248076). These are the values the V engine
 * already uses; they are NOT the Qwen3 151xxx IDs.
 */
export const QWEN4_SPECIAL = {
  eos: 248044,
  im_start: 248045,
  im_end: 248046,
  tool_call_open: 248058,
  tool_call_close: 248059,
  tool_response_open: 248066,
  tool_response_close: 248067,
  think_open: 248068,
  think_close: 248069,
} as const;

/**
 * Delimiters that must never arrive from a client inside free-form text.
 * The full list matters: forbidding only `<|im_start|>` lets a pasted log
 * line open a fake tool call or close a reasoning block.
 */
export const CONTROL_TOKENS = [
  "<|im_start|>",
  "<|im_end|>",
  "<|endoftext|>",
  "<|im_sep|>",
  "<|end_of_text|>",
  "<tool_call>",
  "</tool_call>",
  "<tool_response>",
  "</tool_response>",
  "<function=",
  "</function>",
  "<parameter=",
  "</parameter>",
  "</think>",
  "<think>",
] as const;

export interface EngineMeta {
  op: "meta";
  model_id: string;
  quant: string;
  max_ctx: number;
  engine_version: string;
  /** Optional extras are forwarded to /v1/models and the HUD. */
  vocab_size?: number;
  layers?: number;
  experts?: number;
  expert_quant?: string;
  max_batch?: number;
  tokenizer?: string;
  think_open?: string;
  think_close?: string;
}

export interface GenerateFrame {
  op: "generate";
  req_id: string;
  /** Fully rendered Qwen4 prompt. The engine never tokenises chat history. */
  prompt: string;
  /**
   * Prompt token IDs from the gateway's exact BPE encoder. The V engine uses
   * these directly; `prompt` is kept for debugging and future text-native
   * tokenizer support in the engine.
   */
  prompt_ids?: number[];
  /** Token index at the end of the system/tools prefix; engine snapshots here. */
  snapshot_at?: number;
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  stop: string[];
  preserve_thinking: boolean;
  protocol: number;
}

export interface CancelFrame {
  op: "cancel";
  req_id: string;
}

export type EngineRequestFrame = GenerateFrame | CancelFrame;

export interface TokenFrame {
  op: "tok";
  req_id: string;
  /** Raw UTF-8 text for this batch of tokens. May split any delimiter. */
  text: string;
  /** Flips true on the first token emitted after prefill completes. */
  is_prefill_done: boolean;
  kv_used?: number;
  /** Percentage of the prompt KV served from the prefix cache, 0..100. */
  kv_hit_pct?: number;
  /** Number of decode tokens represented by this frame (default 1). */
  n_tokens?: number;
}

export interface DoneFrame {
  op: "done";
  req_id: string;
  reason: "stop" | "length" | "abort" | "error";
  tokens?: number;
  prompt_tokens?: number;
  elapsed_ms?: number;
  /** Decode tokens per second measured inside the engine, if available. */
  tok_per_s?: number;
}

export interface ErrorFrame {
  op: "err";
  req_id?: string;
  code: string;
  message: string;
  /** If true the engine has dropped the request and will emit no `done`. */
  fatal?: boolean;
}

export type EngineResponseFrame = EngineMeta | TokenFrame | DoneFrame | ErrorFrame;

/** Engine error codes the gateway maps to specific HTTP statuses. */
export const ENGINE_ERROR_STATUS: Record<string, number> = {
  context_length_exceeded: 413,
  prompt_too_long: 413,
  invalid_request: 400,
  unsupported: 422,
  tool_parse_error: 422,
  model_not_loaded: 503,
  busy: 429,
  cancelled: 499,
  internal: 500,
};

export function isEngineResponseFrame(value: unknown): value is EngineResponseFrame {
  if (typeof value !== "object" || value === null) return false;
  const op = (value as { op?: unknown }).op;
  return op === "meta" || op === "tok" || op === "done" || op === "err";
}

export function isGenerateFrame(value: unknown): value is GenerateFrame {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as { op?: unknown }).op === "generate" &&
    typeof (value as { req_id?: unknown }).req_id === "string" &&
    typeof (value as { prompt?: unknown }).prompt === "string"
  );
}

/** Defaults used when the engine has not connected yet. */
export function fallbackMeta(): EngineMeta {
  return {
    op: "meta",
    model_id: DEFAULT_MODEL_ID,
    quant: "unknown",
    max_ctx: DEFAULT_MAX_CTX,
    engine_version: "unconnected",
  };
}
