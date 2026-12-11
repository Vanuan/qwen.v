/**
 * Single-pass streaming parser for Qwen4 output.
 *
 * Tokenizers split delimiters across arbitrary chunk boundaries (`<tool_` +
 * `call>`), so the parser keeps a bounded suffix lookahead: when the tail of
 * the buffer could still grow into a delimiter, only those ambiguous bytes are
 * held back. Everything else is flushed immediately, which keeps the gateway's
 * SSE cadence well under the 200 ms target.
 *
 * States:
 *   THINKING  -> reasoning_content until `</think>` (or an implicit tool call)
 *   CONTENT   -> content until `<tool_call>` or `<|im_end|>`
 *   TOOL_CALL -> buffered XML body until `</tool_call>`
 *
 * A `<tool_call>` seen while THINKING implicitly ends reasoning: Qwen's
 * template explicitly allows reasoning *before* a function call, and thinking
 * may be truncated or omitted entirely.
 */

import { ToolParseError } from "./errors";
import {
  DEFAULT_THINK_CLOSE,
  DEFAULT_THINK_OPEN,
  IM_END,
  TOOL_CLOSE,
  TOOL_OPEN,
  type JSONSchema,
} from "./qwen4-template";

export type ParserState = "THINKING" | "CONTENT" | "TOOL_CALL" | "DONE";
export type ParserPhase = "THINK" | "GEN" | "TOOL";

export interface ParsedToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  /** JSON.stringify(arguments), ready for OpenAI `function.arguments`. */
  rawArguments: string;
}

export type ParserEvent =
  | { type: "reasoning"; text: string }
  | { type: "content"; text: string }
  | { type: "tool_call"; tool: ParsedToolCall }
  | { type: "end"; reason: "stop" }
  | { type: "error"; error: ToolParseError };

export interface Qwen4ParserOptions {
  /** false starts in CONTENT (thinking disabled / non-thinking checkpoint). */
  thinking?: boolean;
  thinkOpen?: string[];
  thinkClose?: string;
  toolOpen?: string;
  toolClose?: string;
  endToken?: string;
  toolSchemas?: Record<string, JSONSchema>;
  idFactory?: () => string;
  maxToolCallBytes?: number;
  maxPendingBytes?: number;
}

type DelimiterKind = "think_close" | "tool_open" | "tool_close" | "end";

interface Delimiter {
  text: string;
  kind: DelimiterKind;
}

const DEFAULT_MAX_TOOL_BYTES = 1024 * 1024;
const DEFAULT_MAX_PENDING_BYTES = 32 * 1024 * 1024;

function defaultIdFactory(): string {
  return `call_${crypto.randomUUID().replaceAll("-", "").slice(0, 24)}`;
}

function findEarliest(buffer: string, delimiters: Delimiter[]): { index: number; delimiter: Delimiter } | null {
  let best: { index: number; delimiter: Delimiter } | null = null;
  for (const delimiter of delimiters) {
    const index = buffer.indexOf(delimiter.text);
    if (index < 0) continue;
    if (
      best === null ||
      index < best.index ||
      (index === best.index && delimiter.text.length > best.delimiter.text.length)
    ) {
      best = { index, delimiter };
    }
  }
  return best;
}

function coerceValue(
  raw: string,
  schema: JSONSchema | undefined,
  toolName: string,
  key: string,
): unknown {
  const declared = schema?.type;
  const type = Array.isArray(declared)
    ? (declared.find((entry) => entry !== "null") ?? "string")
    : declared;

  switch (type) {
    case "integer": {
      const value = Number(raw.trim());
      if (!Number.isFinite(value) || !Number.isInteger(value)) {
        throw new ToolParseError(
          `parameter ${JSON.stringify(key)} of ${toolName} must be an integer, got ${JSON.stringify(raw)}`,
        );
      }
      return value;
    }
    case "number": {
      const value = Number(raw.trim());
      if (!Number.isFinite(value)) {
        throw new ToolParseError(
          `parameter ${JSON.stringify(key)} of ${toolName} must be a number, got ${JSON.stringify(raw)}`,
        );
      }
      return value;
    }
    case "boolean": {
      const value = raw.trim().toLowerCase();
      if (value === "true") return true;
      if (value === "false") return false;
      throw new ToolParseError(
        `parameter ${JSON.stringify(key)} of ${toolName} must be true or false, got ${JSON.stringify(raw)}`,
      );
    }
    case "object":
    case "array": {
      let parsed: unknown;
      try {
        parsed = JSON.parse(raw.trim());
      } catch (err) {
        throw new ToolParseError(
          `parameter ${JSON.stringify(key)} of ${toolName} is not valid JSON`,
          err,
        );
      }
      if (type === "array" && !Array.isArray(parsed)) {
        throw new ToolParseError(`parameter ${JSON.stringify(key)} of ${toolName} must be an array`);
      }
      if (
        type === "object" &&
        (typeof parsed !== "object" || parsed === null || Array.isArray(parsed))
      ) {
        throw new ToolParseError(`parameter ${JSON.stringify(key)} of ${toolName} must be an object`);
      }
      return parsed;
    }
    case "null":
      return null;
    case "string":
    default:
      // No schema (or a string schema): keep the model's text verbatim.
      return raw;
  }
}

function parseJsonToolCall(
  body: string,
  schemas: Record<string, JSONSchema>,
  idFactory: () => string,
): ParsedToolCall {
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch (err) {
    throw new ToolParseError("tool call body is neither Qwen XML nor valid JSON", err);
  }
  if (typeof parsed !== "object" || parsed === null) {
    throw new ToolParseError("JSON tool call must be an object");
  }
  const record = parsed as Record<string, unknown>;
  const fn = record["function"];
  const nested = typeof fn === "object" && fn !== null ? (fn as Record<string, unknown>) : undefined;
  const name = record["name"] ?? nested?.["name"];
  if (typeof name !== "string" || name === "") {
    throw new ToolParseError("JSON tool call is missing a function name");
  }
  let args: unknown = record["arguments"] ?? nested?.["arguments"] ?? record["parameters"] ?? {};
  if (typeof args === "string") {
    try {
      args = JSON.parse(args);
    } catch (err) {
      throw new ToolParseError(`JSON tool call arguments for ${name} are not valid JSON`, err);
    }
  }
  if (typeof args !== "object" || args === null || Array.isArray(args)) {
    throw new ToolParseError(`JSON tool call arguments for ${name} must be an object`);
  }
  const object = args as Record<string, unknown>;
  // Apply schema coercion for values that arrived as strings.
  for (const [key, value] of Object.entries(object)) {
    if (typeof value === "string") {
      object[key] = coerceValue(value, schemas[name]?.properties?.[key], name, key);
    }
  }
  return {
    id: idFactory(),
    name,
    arguments: object,
    rawArguments: JSON.stringify(object),
  };
}

export function parseToolCallBlock(
  body: string,
  schemas: Record<string, JSONSchema>,
  idFactory: () => string = defaultIdFactory,
): ParsedToolCall[] {
  const trimmed = body.trim();
  if (trimmed === "") throw new ToolParseError("empty <tool_call> block");

  if (trimmed.startsWith("{")) {
    return [parseJsonToolCall(trimmed, schemas, idFactory)];
  }

  const functionRe = /<function=([^>\s]+)>([\s\S]*?)<\/function>/g;
  const calls: ParsedToolCall[] = [];
  for (let match = functionRe.exec(body); match !== null; match = functionRe.exec(body)) {
    const name = match[1]!;
    const inner = match[2]!;
    const args: Record<string, unknown> = {};
    const parameterRe = /<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?<\/parameter>/g;
    for (let p = parameterRe.exec(inner); p !== null; p = parameterRe.exec(inner)) {
      const key = p[1]!;
      const raw = p[2]!;
      args[key] = coerceValue(raw, schemas[name]?.properties?.[key], name, key);
    }
    calls.push({
      id: idFactory(),
      name,
      arguments: args,
      rawArguments: JSON.stringify(args),
    });
  }
  if (calls.length === 0) {
    throw new ToolParseError("no <function=NAME> block found inside <tool_call>");
  }
  return calls;
}

export class Qwen4StreamParser {
  state: ParserState;
  private readonly thinkOpen: string[];
  private readonly thinkClose: string;
  private readonly toolOpen: string;
  private readonly toolClose: string;
  private readonly endToken: string;
  private readonly schemas: Record<string, JSONSchema>;
  private readonly idFactory: () => string;
  private readonly maxToolCallBytes: number;
  private readonly maxPendingBytes: number;

  private buffer = "";
  private thinkOpenChecked: boolean;

  constructor(options: Qwen4ParserOptions = {}) {
    const thinking = options.thinking ?? true;
    this.state = thinking ? "THINKING" : "CONTENT";
    this.thinkOpen = options.thinkOpen ?? DEFAULT_THINK_OPEN;
    this.thinkClose = options.thinkClose ?? DEFAULT_THINK_CLOSE;
    this.toolOpen = options.toolOpen ?? TOOL_OPEN;
    this.toolClose = options.toolClose ?? TOOL_CLOSE;
    this.endToken = options.endToken ?? IM_END;
    this.schemas = options.toolSchemas ?? {};
    this.idFactory = options.idFactory ?? defaultIdFactory;
    this.maxToolCallBytes = options.maxToolCallBytes ?? DEFAULT_MAX_TOOL_BYTES;
    this.maxPendingBytes = options.maxPendingBytes ?? DEFAULT_MAX_PENDING_BYTES;
    // When thinking is disabled there is no open marker to strip.
    this.thinkOpenChecked = !thinking;
  }

  get phase(): ParserPhase {
    switch (this.state) {
      case "THINKING":
        return "THINK";
      case "TOOL_CALL":
        return "TOOL";
      case "CONTENT":
      case "DONE":
      default:
        return "GEN";
    }
  }

  /** Bytes currently held back for delimiter resolution. */
  get pendingLength(): number {
    return this.buffer.length;
  }

  feed(text: string): ParserEvent[] {
    const events: ParserEvent[] = [];
    if (this.state === "DONE" || text.length === 0) return events;

    this.buffer += text;
    if (this.buffer.length > this.maxPendingBytes) {
      events.push({
        type: "error",
        error: new ToolParseError(
          `pending output exceeded ${this.maxPendingBytes} bytes without a delimiter`,
        ),
      });
      this.buffer = "";
      this.state = "DONE";
      return events;
    }

    for (;;) {
      if ((this.state as ParserState) === "DONE") break;

      if (this.state === "THINKING" && !this.thinkOpenChecked) {
        if (this.consumeThinkOpen()) break;
        // A candidate may have been consumed; rescan, including an empty buffer.
      }

      const delimiters = this.activeDelimiters();
      const hit = findEarliest(this.buffer, delimiters);
      if (hit === null) {
        this.flushTail(events);
        break;
      }

      // The tool body is everything before `</tool_call>`; capture it before
      // slicing the delimiter out of the buffer.
      if (this.state === "TOOL_CALL" && hit.delimiter.kind === "tool_close") {
        const body = this.buffer.slice(0, hit.index);
        this.buffer = this.buffer.slice(hit.index + hit.delimiter.text.length);
        if (body.length > this.maxToolCallBytes) {
          events.push({
            type: "error",
            error: new ToolParseError(
              `tool call exceeded ${this.maxToolCallBytes} bytes without </tool_call>`,
            ),
          });
          this.state = "DONE";
          break;
        }
        try {
          for (const tool of parseToolCallBlock(body, this.schemas, this.idFactory)) {
            events.push({ type: "tool_call", tool });
          }
        } catch (err) {
          events.push({
            type: "error",
            error:
              err instanceof ToolParseError
                ? err
                : new ToolParseError("failed to parse tool call", err),
          });
        }
        this.state = "CONTENT";
        continue;
      }

      // `<|im_end|>` while inside an unclosed tool call means truncation.
      if (this.state === "TOOL_CALL" && hit.delimiter.kind === "end") {
        this.buffer = "";
        events.push({
          type: "error",
          error: new ToolParseError("unterminated <tool_call> at end of stream"),
        });
        this.state = "DONE";
        break;
      }

      if (hit.index > 0) {
        events.push(this.eventForState(this.buffer.slice(0, hit.index)));
      }
      this.buffer = this.buffer.slice(hit.index + hit.delimiter.text.length);

      if (hit.delimiter.kind === "end") {
        this.state = "DONE";
        events.push({ type: "end", reason: "stop" });
        break;
      }

      if (hit.delimiter.kind === "think_close") {
        this.state = "CONTENT";
        continue;
      }

      // tool_open
      this.state = "TOOL_CALL";
    }

    return events;
  }

  /**
   * Flush everything that cannot be part of a delimiter. Called once at EOS so
   * a truncated generation still surfaces its tail instead of losing it.
   */
  finish(): ParserEvent[] {
    if (this.state === "DONE") return [];
    const events: ParserEvent[] = [];

    // A full open marker at EOS is a marker, not reasoning. Partial markers
    // are left alone so truncated prose is never silently dropped.
    if (this.state === "THINKING" && !this.thinkOpenChecked) {
      for (const candidate of this.thinkOpen) {
        if (candidate.length > 0 && this.buffer.startsWith(candidate)) {
          this.buffer = this.buffer.slice(candidate.length);
          break;
        }
      }
      this.thinkOpenChecked = true;
    }

    if (this.state === "TOOL_CALL") {
      if (this.buffer.trim() !== "") {
        events.push({
          type: "error",
          error: new ToolParseError("unterminated <tool_call> at end of stream"),
        });
      }
    } else if (this.buffer.length > 0) {
      events.push(this.eventForState(this.buffer));
    }
    this.buffer = "";
    this.state = "DONE";
    return events;
  }

  private eventForState(text: string): ParserEvent {
    return this.state === "THINKING" ? { type: "reasoning", text } : { type: "content", text };
  }

  private activeDelimiters(): Delimiter[] {
    let candidates: Delimiter[];
    switch (this.state) {
      case "THINKING":
        candidates = [
          { text: this.thinkClose, kind: "think_close" },
          { text: this.toolOpen, kind: "tool_open" },
          { text: this.endToken, kind: "end" },
        ];
        break;
      case "CONTENT":
        candidates = [
          { text: this.toolOpen, kind: "tool_open" },
          { text: this.endToken, kind: "end" },
        ];
        break;
      case "TOOL_CALL":
        candidates = [
          { text: this.toolClose, kind: "tool_close" },
          { text: this.endToken, kind: "end" },
        ];
        break;
      default:
        return [];
    }
    return candidates.filter((delimiter) => delimiter.text.length > 0);
  }

  /**
   * Returns true when the parser must wait for more bytes. The open marker is
   * normally in the prompt, so at most a handful of bytes are ever held here.
   */
  private consumeThinkOpen(): boolean {
    for (const candidate of this.thinkOpen) {
      if (candidate.length > 0 && this.buffer.startsWith(candidate)) {
        this.buffer = this.buffer.slice(candidate.length);
        this.thinkOpenChecked = true;
        return false;
      }
    }
    if (this.buffer.length === 0) return true;
    const couldStillMatch = this.thinkOpen.some(
      (candidate) => candidate.length > this.buffer.length && candidate.startsWith(this.buffer),
    );
    if (couldStillMatch) return true;
    // Diverged from every candidate: the model is reasoning directly.
    this.thinkOpenChecked = true;
    return false;
  }

  private flushTail(events: ParserEvent[]): void {
    if (this.state === "TOOL_CALL") {
      // A tool body is opaque: never emit it as chat content.
      if (this.buffer.length > this.maxToolCallBytes) {
        events.push({
          type: "error",
          error: new ToolParseError(
            `tool call exceeded ${this.maxToolCallBytes} bytes without </tool_call>`,
          ),
        });
        this.buffer = "";
        this.state = "DONE";
      }
      return;
    }

    const delimiters = this.activeDelimiters();
    if (delimiters.length === 0) return;
    let maxLength = 0;
    for (const delimiter of delimiters) {
      maxLength = Math.max(maxLength, delimiter.text.length);
    }
    const limit = Math.min(this.buffer.length, maxLength - 1);
    let hold = 0;
    for (let length = limit; length >= 1; length--) {
      const suffix = this.buffer.slice(-length);
      if (delimiters.some((delimiter) => delimiter.text.startsWith(suffix))) {
        hold = length;
        break;
      }
    }
    const emitLength = this.buffer.length - hold;
    if (emitLength > 0) {
      events.push(this.eventForState(this.buffer.slice(0, emitLength)));
    }
    this.buffer = hold > 0 ? this.buffer.slice(-hold) : "";
  }
}
