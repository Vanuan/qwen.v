/**
 * Bun gateway + HUD server.
 *
 *   POST /v1/chat/completions  OpenAI-compatible (stream + non-stream)
 *   GET  /v1/models
 *   GET  /healthz
 *   GET  /hud                  single-file telemetry HUD
 *   WS   /ws/telemetry         10 Hz merged engine/session/hardware frames
 *
 * The bare-metal engine only ever sees rendered prompts and NDJSON token
 * frames; all chat/tool semantics live here.
 */

import type { ServerWebSocket } from "bun";
import { EngineClient, type InferenceEngine } from "./engine-client";
import { HttpError, errorBody } from "./errors";
import { HwMetrics, type HwSnapshot } from "./hw-metrics";
import {
  MAX_BODY_BYTES,
  DEFAULT_ENGINE_SOCKET,
  DEFAULT_MAX_CTX,
  ENGINE_ERROR_STATUS,
  PROTOCOL_VERSION,
  fallbackMeta,
  type DoneFrame,
  type EngineMeta,
  type ErrorFrame,
} from "./protocol";
import { Qwen4StreamParser, type ParserEvent, type ParsedToolCall } from "./qwen4-parser";
import { prepareChatRequest, type PreparedRequest } from "./qwen4-template";
import { TelemetryHub, type TelemetryView } from "./telemetry";
import { Qwen4Tokenizer, type TextTokenizer } from "./tokenizer";

const hudHtml = await Bun.file(new URL("./hud.html", import.meta.url)).text();

const CORS_HEADERS: Record<string, string> = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "authorization, content-type, x-api-key",
  "access-control-allow-methods": "GET, POST, OPTIONS",
};

export interface GatewayConfig {
  port?: number;
  hostname?: string;
  /** Inject a fake engine for tests; otherwise a UDS client is created. */
  engine?: InferenceEngine;
  engineSocket?: string;
  apiKey?: string;
  /** Exact BPE encoder for prompt IDs. Omit to disable prompt_ids. */
  tokenizer?: TextTokenizer | null;
  tokenizerPath?: string;
  maxBodyBytes?: number;
  allowControlTokens?: boolean;
  guardToolResults?: boolean;
  defaultThinking?: boolean;
  thinkOpen?: string[];
  thinkClose?: string;
  modelId?: string;
  maxCtx?: number;
  enforceModel?: boolean;
  hw?: HwMetrics | null;
  hwMetrics?: boolean;
  hwIntervalMs?: number;
  telemetryIntervalMs?: number;
  engineReadyTimeoutMs?: number;
}

export interface Gateway {
  server: ReturnType<typeof Bun.serve>;
  url: string;
  port: number;
  engine: InferenceEngine;
  hub: TelemetryHub;
  hw: HwMetrics | null;
  stop(): Promise<void>;
}

interface ChatCompletionId {
  id: string;
  created: number;
}

function json(body: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", ...CORS_HEADERS, ...extraHeaders },
  });
}

function jsonError(err: unknown, extraHeaders: Record<string, string> = {}): Response {
  const { status, body } = errorBody(err);
  return json(body, status, extraHeaders);
}

function safeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

function bearerToken(req: Request, url: URL): string {
  const header = req.headers.get("authorization");
  if (header !== null) {
    const match = /^Bearer\s+(.+)$/i.exec(header.trim());
    if (match !== null) return match[1]!.trim();
  }
  const apiKeyHeader = req.headers.get("x-api-key");
  if (apiKeyHeader !== null && apiKeyHeader !== "") return apiKeyHeader.trim();
  return url.searchParams.get("token") ?? "";
}

async function readBody(req: Request, maxBytes: number): Promise<string> {
  const declared = req.headers.get("content-length");
  if (declared !== null) {
    const length = Number(declared);
    if (Number.isFinite(length) && length > maxBytes) {
      throw new HttpError(413, "request_too_large", `request body exceeds ${maxBytes} bytes`);
    }
  }
  const buffer = await req.arrayBuffer();
  if (buffer.byteLength > maxBytes) {
    throw new HttpError(413, "request_too_large", `request body exceeds ${maxBytes} bytes`);
  }
  return new TextDecoder().decode(buffer);
}

function warningsHeader(warnings: string[]): Record<string, string> {
  if (warnings.length === 0) return {};
  const value = warnings
    .join(" | ")
    .replace(/[^\x20-\x7E]/g, "?")
    .slice(0, 1800);
  return { "x-qwen4-warnings": value };
}

function engineErrorStatus(code: string): number {
  return ENGINE_ERROR_STATUS[code] ?? 502;
}

function finishReasonFor(done: DoneFrame, toolCalls: ParsedToolCall[]): string {
  if (toolCalls.length > 0) return "tool_calls";
  switch (done.reason) {
    case "length":
      return "length";
    case "error":
      return "error";
    case "abort":
    case "stop":
    default:
      return "stop";
  }
}

export async function createGateway(config: GatewayConfig = {}): Promise<Gateway> {
  const maxBodyBytes = config.maxBodyBytes ?? MAX_BODY_BYTES;
  const apiKey = config.apiKey ?? process.env["QWEN4_API_KEY"];
  const defaultThinking =
    config.defaultThinking ?? (process.env["QWEN4_DEFAULT_THINKING"] !== "0");
  const thinkClose = config.thinkClose ?? process.env["QWEN4_THINK_CLOSE"];
  const thinkOpenEnv = process.env["QWEN4_THINK_OPEN"];
  const thinkOpen =
    config.thinkOpen ??
    (thinkOpenEnv === undefined || thinkOpenEnv === ""
      ? undefined
      : thinkOpenEnv.split("|").filter((entry) => entry !== ""));
  const tokenizerPath = config.tokenizerPath ?? process.env["QWEN4_TOKENIZER"];
  let tokenizer: TextTokenizer | null;
  if (config.tokenizer !== undefined) {
    tokenizer = config.tokenizer;
  } else if (tokenizerPath !== undefined && tokenizerPath !== "") {
    try {
      tokenizer = await Qwen4Tokenizer.load(tokenizerPath);
      console.log(`[tokenizer] loaded ${tokenizerPath}`);
    } catch (err) {
      console.warn(
        `[tokenizer] failed to load ${tokenizerPath}: ${err instanceof Error ? err.message : String(err)}`,
      );
      tokenizer = null;
    }
  } else {
    tokenizer = null;
  }
  const hub = new TelemetryHub();
  const ownsEngine = config.engine === undefined;
  const engine =
    config.engine ??
    new EngineClient({
      path: config.engineSocket ?? process.env["QWEN4_ENGINE_SOCKET"] ?? DEFAULT_ENGINE_SOCKET,
      onStatus: (connected, meta) => {
        if (!connected) {
          console.warn(`[engine] disconnected${meta === null ? "" : ` (${meta.model_id})`}`);
        }
      },
    });
  if (ownsEngine) {
    void (engine as EngineClient).connect().catch((err: unknown) => {
      console.warn(
        `[engine] initial connect failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    });
  }

  let hw: HwMetrics | null;
  if (config.hw !== undefined) hw = config.hw;
  else if (config.hwMetrics === false) hw = null;
  else hw = new HwMetrics({ intervalMs: config.hwIntervalMs ?? 500 });
  hw?.start();

  const clients = new Set<ServerWebSocket<unknown>>();
  const startedAt = Date.now();

  function currentMeta(): EngineMeta {
    if (engine.meta !== null) return engine.meta;
    const meta = fallbackMeta();
    if (config.modelId !== undefined) meta.model_id = config.modelId;
    if (config.maxCtx !== undefined) meta.max_ctx = config.maxCtx;
    return meta;
  }

  function telemetryFrame(): Record<string, unknown> {
    const view: TelemetryView = hub.view();
    const meta: EngineMeta = currentMeta();
    return {
      ts: Date.now(),
      uptime_s: Math.round((Date.now() - startedAt) / 1000),
      protocol: PROTOCOL_VERSION,
      engine: {
        connected: engine.connected,
        model_id: meta.model_id,
        quant: meta.quant,
        max_ctx: meta.max_ctx,
        engine_version: meta.engine_version,
      },
      session: view.last,
      sessions: view.sessions,
      totals: view.totals,
      spark: view.spark,
      hw: (hw?.snapshot() ?? null) as HwSnapshot | null,
    };
  }

  function authorized(req: Request, url: URL): boolean {
    if (apiKey === undefined || apiKey === "") return true;
    return safeEqual(bearerToken(req, url), apiKey);
  }

  function unauthorized(): Response {
    return json(
      { error: { message: "invalid API key", type: "authentication_error", code: "invalid_api_key" } },
      401,
      { "www-authenticate": "Bearer" },
    );
  }

  async function handleChat(req: Request): Promise<Response> {
    const raw = await readBody(req, maxBodyBytes);
    let body: unknown;
    try {
      body = JSON.parse(raw);
    } catch (err) {
      throw new HttpError(400, "invalid_json", "request body is not valid JSON", { cause: err });
    }

    if (engine.waitForReady !== undefined) {
      await engine.waitForReady(config.engineReadyTimeoutMs ?? 5000);
    } else if (!engine.connected) {
      throw new HttpError(503, "engine_unavailable", "engine is not connected");
    }

    const meta = engine.meta;
    const maxCtx = meta?.max_ctx ?? config.maxCtx ?? DEFAULT_MAX_CTX;
    const templateOptions = {
      modelId:
        config.enforceModel === false
          ? undefined
          : meta?.model_id ?? config.modelId ?? undefined,
      maxCtx,
      allowControlTokens: config.allowControlTokens,
      guardToolResults: config.guardToolResults,
      defaultThinking,
    };
    const prepared = prepareChatRequest(body, templateOptions);
    const promptIds = tokenizer?.encode(prepared.prompt);
    const promptTokens = promptIds?.length ?? prepared.promptTokensEstimate;
    let snapshotAt = 0;
    if (tokenizer !== null && prepared.systemPrefix !== "") {
      const prefixIds = tokenizer.encode(prepared.systemPrefix);
      if (prefixIds.length > 0 && (promptIds === undefined || prefixIds.length <= promptIds.length)) {
        snapshotAt = prefixIds.length;
      }
    }
    if (promptIds !== undefined && promptIds.length + prepared.max_tokens > maxCtx) {
      throw new HttpError(
        413,
        "context_length_exceeded",
        `prompt (${promptIds.length} tokens) + max_tokens (${prepared.max_tokens}) exceeds context ${maxCtx}`,
      );
    }

    const completion: ChatCompletionId = {
      id: `chatcmpl-${crypto.randomUUID().replaceAll("-", "")}`,
      created: Math.floor(Date.now() / 1000),
    };
    const reqId = `req_${crypto.randomUUID().replaceAll("-", "")}`;
    const headers = warningsHeader(prepared.warnings);

    hub.begin(reqId, {
      model: prepared.model,
      promptTokens,
      maxTokens: prepared.max_tokens,
    });

    if (prepared.stream) {
      return streamCompletion(
        engine,
        prepared,
        promptIds,
        promptTokens,
        snapshotAt,
        completion,
        reqId,
        req.signal,
        headers,
      );
    }
    return await collectCompletion(
      engine,
      prepared,
      promptIds,
      promptTokens,
      snapshotAt,
      completion,
      reqId,
      req.signal,
      headers,
    );
  }

  function streamCompletion(
    activeEngine: InferenceEngine,
    prepared: PreparedRequest,
    promptIds: number[] | undefined,
    promptTokens: number,
    snapshotAt: number,
    completion: ChatCompletionId,
    reqId: string,
    signal: AbortSignal,
    extraHeaders: Record<string, string>,
  ): Response {
    const encoder = new TextEncoder();
    const parser = new Qwen4StreamParser({
      thinking: prepared.thinking,
      toolSchemas: prepared.toolSchemas,
      thinkOpen: activeEngine.meta?.think_open ? [activeEngine.meta.think_open] : thinkOpen,
      thinkClose: activeEngine.meta?.think_close ?? thinkClose,
    });
    let closed = false;
    let finished = false;
    let toolCallIndex = 0;
    const toolCalls: ParsedToolCall[] = [];
    let completionTokens = 0;
    let sawError = false;
    let sawEnd = false;

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const writeRaw = (text: string): void => {
          if (closed) return;
          try {
            controller.enqueue(encoder.encode(text));
          } catch {
            closed = true;
          }
        };
        const send = (payload: unknown): void => {
          writeRaw(`data: ${JSON.stringify(payload)}\n\n`);
        };
        const close = (): void => {
          if (closed) return;
          closed = true;
          try {
            controller.close();
          } catch {
            // already closed by the consumer
          }
        };
        const chunk = (delta: Record<string, unknown>, finishReason: string | null = null) => ({
          id: completion.id,
          object: "chat.completion.chunk",
          created: completion.created,
          model: prepared.model,
          choices: [{ index: 0, delta, finish_reason: finishReason }],
        });

        const emit = (events: ParserEvent[]): void => {
          for (const event of events) {
            switch (event.type) {
              case "reasoning":
                send(chunk({ reasoning_content: event.text }));
                break;
              case "content":
                send(chunk({ content: event.text }));
                break;
              case "tool_call": {
                toolCalls.push(event.tool);
                send(
                  chunk({
                    tool_calls: [
                      {
                        index: toolCallIndex++,
                        id: event.tool.id,
                        type: "function",
                        function: {
                          name: event.tool.name,
                          arguments: event.tool.rawArguments,
                        },
                      },
                    ],
                  }),
                );
                break;
              }
              case "end":
                sawEnd = true;
                break;
              case "error": {
                sawError = true;
                send(event.error.toJSON());
                break;
              }
            }
          }
        };

        const finish = (done: DoneFrame): void => {
          if (finished) return;
          finished = true;
          emit(parser.finish());
          const reason = sawError && toolCalls.length === 0 ? "error" : finishReasonFor(done, toolCalls);
          hub.finish(reqId, {
            reason,
            tokens: done.tokens ?? completionTokens,
            promptTokens: done.prompt_tokens,
            elapsedMs: done.elapsed_ms,
            errorCode: sawError ? "tool_parse_error" : undefined,
          });
          send(chunk({}, reason));
          if (prepared.includeUsage) {
            const usedPromptTokens = done.prompt_tokens ?? promptTokens;
            const outputTokens = done.tokens ?? completionTokens;
            send({
              id: completion.id,
              object: "chat.completion.chunk",
              created: completion.created,
              model: prepared.model,
              choices: [],
              usage: {
                prompt_tokens: usedPromptTokens,
                completion_tokens: outputTokens,
                total_tokens: usedPromptTokens + outputTokens,
              },
            });
          }
          writeRaw("data: [DONE]\n\n");
          close();
        };

        const fail = (frame: ErrorFrame): void => {
          if (finished) return;
          finished = true;
          hub.fail(reqId, frame.code);
          send({
            error: {
              message: frame.message,
              type: "server_error",
              code: frame.code,
            },
          });
          writeRaw("data: [DONE]\n\n");
          close();
        };

        // OpenAI clients expect a role delta before any content.
        send(chunk({ role: "assistant", content: "" }));

        const abort = (): void => {
          if (finished) return;
          finished = true;
          activeEngine.cancel(reqId);
          hub.fail(reqId, "client_cancelled");
          close();
        };
        if (signal.aborted) {
          abort();
          return;
        }
        signal.addEventListener("abort", abort, { once: true });

        try {
          activeEngine.generate(
            reqId,
            {
              prompt: prepared.prompt,
              ...(promptIds === undefined ? {} : { prompt_ids: promptIds }),
              ...(snapshotAt > 0 ? { snapshot_at: snapshotAt } : {}),
              temperature: prepared.temperature,
              top_p: prepared.top_p,
              top_k: prepared.top_k,
              max_tokens: prepared.max_tokens,
              stop: prepared.stop,
              preserve_thinking: prepared.preserve_thinking,
            },
            {
              onToken: (frame) => {
                completionTokens += frame.n_tokens ?? 1;
                hub.token(reqId, {
                  n: frame.n_tokens ?? 1,
                  prefillDone: frame.is_prefill_done,
                  kvUsed: frame.kv_used,
                  kvHitPct: frame.kv_hit_pct,
                  phase: parser.phase,
                });
                emit(parser.feed(frame.text));
              },
              onDone: (frame) => finish(frame),
              onError: (frame) => fail(frame),
            },
          );
        } catch (err) {
          fail({
            op: "err",
            req_id: reqId,
            code: "engine_write_failed",
            message: err instanceof Error ? err.message : String(err),
            fatal: true,
          });
        }
        if (sawEnd) {
          // Defensive: the engine should send `done`, but a stop token seen
          // inside the text means generation is over regardless.
          finish({ op: "done", req_id: reqId, reason: "stop" });
        }
      },
      cancel() {
        if (!finished) {
          finished = true;
          activeEngine.cancel(reqId);
          hub.fail(reqId, "client_cancelled");
        }
        closed = true;
      },
    });

    return new Response(stream, {
      status: 200,
      headers: {
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-cache, no-transform",
        connection: "keep-alive",
        "x-accel-buffering": "no",
        "x-request-id": completion.id,
        ...CORS_HEADERS,
        ...extraHeaders,
      },
    });
  }

  async function collectCompletion(
    activeEngine: InferenceEngine,
    prepared: PreparedRequest,
    promptIds: number[] | undefined,
    promptTokens: number,
    snapshotAt: number,
    completion: ChatCompletionId,
    reqId: string,
    signal: AbortSignal,
    extraHeaders: Record<string, string>,
  ): Promise<Response> {
    const parser = new Qwen4StreamParser({
      thinking: prepared.thinking,
      toolSchemas: prepared.toolSchemas,
      thinkOpen: activeEngine.meta?.think_open ? [activeEngine.meta.think_open] : thinkOpen,
      thinkClose: activeEngine.meta?.think_close ?? thinkClose,
    });

    const result = await new Promise<
      | {
          ok: true;
          done: DoneFrame;
          reasoning: string;
          content: string;
          toolCalls: ParsedToolCall[];
          completionTokens: number;
        }
      | { ok: false; error: HttpError }
    >((resolve) => {
      let reasoning = "";
      let content = "";
      const toolCalls: ParsedToolCall[] = [];
      let completionTokens = 0;
      let parseError: HttpError | null = null;
      let settled = false;

      const settle = (
        value:
          | {
              ok: true;
              done: DoneFrame;
              reasoning: string;
              content: string;
              toolCalls: ParsedToolCall[];
              completionTokens: number;
            }
          | { ok: false; error: HttpError },
      ): void => {
        if (settled) return;
        settled = true;
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      };

      const onAbort = (): void => {
        activeEngine.cancel(reqId);
        hub.fail(reqId, "client_cancelled");
        settle({
          ok: false,
          error: new HttpError(499, "client_cancelled", "client aborted the request"),
        });
      };
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });

      const absorb = (events: ParserEvent[]): void => {
        for (const event of events) {
          if (event.type === "reasoning") reasoning += event.text;
          else if (event.type === "content") content += event.text;
          else if (event.type === "tool_call") toolCalls.push(event.tool);
          else if (event.type === "error") parseError = event.error;
        }
      };

      activeEngine.generate(
        reqId,
        {
          prompt: prepared.prompt,
          ...(promptIds === undefined ? {} : { prompt_ids: promptIds }),
          ...(snapshotAt > 0 ? { snapshot_at: snapshotAt } : {}),
          temperature: prepared.temperature,
          top_p: prepared.top_p,
          top_k: prepared.top_k,
          max_tokens: prepared.max_tokens,
          stop: prepared.stop,
          preserve_thinking: prepared.preserve_thinking,
        },
        {
          onToken: (frame) => {
            completionTokens += frame.n_tokens ?? 1;
            hub.token(reqId, {
              n: frame.n_tokens ?? 1,
              prefillDone: frame.is_prefill_done,
              kvUsed: frame.kv_used,
              kvHitPct: frame.kv_hit_pct,
              phase: parser.phase,
            });
            absorb(parser.feed(frame.text));
          },
          onDone: (done) => {
            absorb(parser.finish());
            hub.finish(reqId, {
              reason: done.reason,
              tokens: done.tokens ?? completionTokens,
              promptTokens: done.prompt_tokens,
              elapsedMs: done.elapsed_ms,
              errorCode: parseError === null ? undefined : "tool_parse_error",
            });
            if (parseError !== null) settle({ ok: false, error: parseError });
            else
              settle({
                ok: true,
                done,
                reasoning,
                content,
                toolCalls,
                completionTokens,
              });
          },
          onError: (frame) => {
            hub.fail(reqId, frame.code);
            settle({
              ok: false,
              error: new HttpError(engineErrorStatus(frame.code), frame.code, frame.message),
            });
          },
        },
      );
    });

    if (!result.ok) {
      return jsonError(result.error, { "x-request-id": completion.id, ...extraHeaders });
    }

    const { done, reasoning, content, toolCalls, completionTokens } = result;
    const finishReason = finishReasonFor(done, toolCalls);
    const usedPromptTokens = done.prompt_tokens ?? promptTokens;
    const outputTokens = done.tokens ?? completionTokens;
    const message: Record<string, unknown> = {
      role: "assistant",
      content: content === "" ? null : content,
      tool_calls:
        toolCalls.length === 0
          ? undefined
          : toolCalls.map((tool) => ({
              id: tool.id,
              type: "function",
              function: { name: tool.name, arguments: tool.rawArguments },
            })),
    };
    if (reasoning !== "") message["reasoning_content"] = reasoning;

    return json(
      {
        id: completion.id,
        object: "chat.completion",
        created: completion.created,
        model: prepared.model,
        choices: [{ index: 0, message, finish_reason: finishReason }],
        usage: {
          prompt_tokens: usedPromptTokens,
          completion_tokens: outputTokens,
          total_tokens: usedPromptTokens + outputTokens,
        },
      },
      200,
      { "x-request-id": completion.id, ...extraHeaders },
    );
  }

  const server = Bun.serve({
    port: config.port ?? Number(process.env["QWEN4_PORT"] ?? 8000),
    hostname: config.hostname ?? process.env["QWEN4_HOST"] ?? "127.0.0.1",
    idleTimeout: 0,
    async fetch(req, srv) {
      const url = new URL(req.url);

      if (req.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: CORS_HEADERS });
      }

      if (url.pathname === "/ws/telemetry") {
        if (!authorized(req, url)) return unauthorized();
        if (srv.upgrade(req)) return undefined;
        return json({ error: { message: "websocket upgrade failed", code: "upgrade_failed" } }, 400);
      }

      if (url.pathname === "/hud") {
        if (!authorized(req, url)) return unauthorized();
        return new Response(hudHtml, {
          status: 200,
          headers: {
            "content-type": "text/html; charset=utf-8",
            "cache-control": "no-store",
            ...CORS_HEADERS,
          },
        });
      }

      if (url.pathname === "/") {
        return Response.redirect(`${url.origin}/hud`, 302);
      }

      if (!authorized(req, url)) return unauthorized();

      try {
        if (url.pathname === "/healthz") {
          const meta = currentMeta();
          return json({
            ok: true,
            engine: {
              connected: engine.connected,
              model: meta.model_id,
              quant: meta.quant,
              max_ctx: meta.max_ctx,
              engine_version: meta.engine_version,
            },
            uptime_s: Math.round((Date.now() - startedAt) / 1000),
            hud: true,
          });
        }

        if (url.pathname === "/v1/models" && req.method === "GET") {
          const meta = currentMeta();
          return json({
            object: "list",
            data: [
              {
                id: meta.model_id,
                object: "model",
                created: 0,
                owned_by: "qwen4-local",
                context_window: meta.max_ctx,
                quantization: meta.quant,
                engine_version: meta.engine_version,
                max_batch: meta.max_batch ?? 1,
              },
            ],
          });
        }

        if (url.pathname === "/v1/chat/completions") {
          if (req.method !== "POST") {
            throw new HttpError(405, "method_not_allowed", "use POST");
          }
          return await handleChat(req);
        }

        throw new HttpError(404, "not_found", `no route for ${req.method} ${url.pathname}`);
      } catch (err) {
        if (err instanceof HttpError) return jsonError(err);
        console.error("[gateway]", err);
        return jsonError(err);
      }
    },
    websocket: {
      open(ws) {
        clients.add(ws as ServerWebSocket<unknown>);
        try {
          ws.send(JSON.stringify(telemetryFrame()));
        } catch {
          clients.delete(ws as ServerWebSocket<unknown>);
        }
      },
      close(ws) {
        clients.delete(ws as ServerWebSocket<unknown>);
      },
      message(ws, message) {
        if (message === "ping") {
          try {
            ws.send(JSON.stringify(telemetryFrame()));
          } catch {
            clients.delete(ws as ServerWebSocket<unknown>);
          }
        }
      },
    },
  });

  const telemetryInterval = setInterval(() => {
    if (clients.size === 0) return;
    let payload: string;
    try {
      payload = JSON.stringify(telemetryFrame());
    } catch (err) {
      console.error("[telemetry] failed to build frame", err);
      return;
    }
    for (const ws of clients) {
      try {
        ws.send(payload);
      } catch {
        clients.delete(ws);
      }
    }
  }, config.telemetryIntervalMs ?? 100);
  if (typeof telemetryInterval === "object" && "unref" in telemetryInterval) {
    (telemetryInterval as { unref?: () => void }).unref?.();
  }

  return {
    server,
    url: server.url.toString().replace(/\/$/, ""),
    port: server.port ?? config.port ?? 8000,
    engine,
    hub,
    hw,
    async stop() {
      clearInterval(telemetryInterval);
      hw?.stop();
      // Do not call ws.close()/terminate() here: in Bun 1.3.x, closing a
      // WebSocket immediately before server.stop() leaves the drain pending.
      // stop(true) closes the sockets itself and resolves promptly.
      clients.clear();
      engine.close();
      await server.stop(true);
    },
  };
}

if (import.meta.main) {
  const gateway = await createGateway();
  console.log(`qwen4 harness listening on ${gateway.url}`);
  console.log(`  OpenAI:  ${gateway.url}/v1`);
  console.log(`  HUD:     ${gateway.url}/hud`);
  console.log(`  Engine:  ${gateway.engine instanceof EngineClient ? gateway.engine.path : "injected"}`);
  const shutdown = async (signal: string): Promise<void> => {
    console.log(`\n${signal}: shutting down`);
    await gateway.stop();
    process.exit(0);
  };
  process.on("SIGINT", () => void shutdown("SIGINT"));
  process.on("SIGTERM", () => void shutdown("SIGTERM"));
}
