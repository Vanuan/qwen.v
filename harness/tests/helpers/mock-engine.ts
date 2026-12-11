import { randomUUID } from "node:crypto";
import { unlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { GenerateHandlers, GenerateParams, InferenceEngine } from "../../src/engine-client";
import type { EngineMeta, TokenFrame } from "../../src/protocol";

export type MockRequestFrame =
  | { op: "generate"; req_id: string; prompt: string; [key: string]: unknown }
  | { op: "cancel"; req_id: string };

export type MockHandler = (
  frame: MockRequestFrame,
  socket: Bun.Socket<unknown>,
) => void | Promise<void>;

/** A scripted Unix-socket engine that speaks NDJSON. */
export class MockEngine {
  readonly path: string;
  readonly received: MockRequestFrame[] = [];
  handler: MockHandler | null = null;
  onConnect: ((socket: Bun.Socket<unknown>) => void) | null = null;

  private readonly buffers = new Map<Bun.Socket<unknown>, string>();
  private readonly sockets = new Set<Bun.Socket<unknown>>();
  private server: ReturnType<typeof Bun.listen> | null = null;

  private constructor(path: string) {
    this.path = path;
  }

  static async start(): Promise<MockEngine> {
    const engine = new MockEngine(join(tmpdir(), `qwen4-mock-${randomUUID()}.sock`));
    engine.server = Bun.listen({
      unix: engine.path,
      socket: {
        open: (socket) => {
          engine.sockets.add(socket);
          engine.buffers.set(socket, "");
          if (engine.onConnect !== null) engine.onConnect(socket);
        },
        close: (socket) => {
          engine.sockets.delete(socket);
          engine.buffers.delete(socket);
        },
        data: (socket, data) => {
          const text = typeof data === "string" ? data : new TextDecoder().decode(data);
          let rest = (engine.buffers.get(socket) ?? "") + text;
          for (;;) {
            const newline = rest.indexOf("\n");
            if (newline < 0) break;
            const line = rest.slice(0, newline).trim();
            rest = rest.slice(newline + 1);
            if (line === "") continue;
            const frame = JSON.parse(line) as MockRequestFrame;
            engine.received.push(frame);
            if (engine.handler !== null) void engine.handler(frame, socket);
          }
          engine.buffers.set(socket, rest);
        },
      },
    });
    // Give Bun a tick to bind the socket filesystem entry.
    await Bun.sleep(5);
    return engine;
  }

  /** Sends `meta` to every current or future connection. */
  serveMeta(meta: Partial<EngineMeta> = {}): void {
    const full: EngineMeta = {
      op: "meta",
      model_id: "qwen4-test",
      quant: "Q4_0",
      max_ctx: 8192,
      engine_version: "mock-1.0",
      ...meta,
    };
    const send = (socket: Bun.Socket<unknown>): void => {
      socket.write(`${JSON.stringify(full)}\n`);
    };
    this.onConnect = send;
    for (const socket of this.sockets) send(socket);
  }

  send(socket: Bun.Socket<unknown>, frame: unknown): void {
    socket.write(`${JSON.stringify(frame)}\n`);
  }

  /** Writes raw bytes, deliberately splitting NDJSON frames. */
  sendRaw(socket: Bun.Socket<unknown>, parts: string[]): void {
    for (const part of parts) socket.write(part);
  }

  sendToken(
    socket: Bun.Socket<unknown>,
    reqId: string,
    text: string,
    extra: Partial<TokenFrame> = {},
  ): void {
    this.send(socket, {
      op: "tok",
      req_id: reqId,
      text,
      is_prefill_done: true,
      ...extra,
    });
  }

  sendDone(
    socket: Bun.Socket<unknown>,
    reqId: string,
    extra: Record<string, unknown> = {},
  ): void {
    this.send(socket, { op: "done", req_id: reqId, reason: "stop", ...extra });
  }

  async stop(): Promise<void> {
    for (const socket of [...this.sockets]) {
      try {
        socket.end();
      } catch {
        // ignore
      }
    }
    this.sockets.clear();
    await this.server?.stop(true);
    this.server = null;
    try {
      unlinkSync(this.path);
    } catch {
      // ignore
    }
  }
}

export type FakeScript = (
  reqId: string,
  params: GenerateParams,
  handlers: GenerateHandlers,
) => void | Promise<void>;

/** In-process engine used by gateway tests; no sockets involved. */
export class FakeEngine implements InferenceEngine {
  meta: EngineMeta;
  connected = true;
  readonly requests: Array<{ reqId: string; params: GenerateParams }> = [];
  readonly cancels: string[] = [];
  script: FakeScript;

  constructor(script?: FakeScript, meta: Partial<EngineMeta> = {}) {
    this.meta = {
      op: "meta",
      model_id: "qwen4-test",
      quant: "Q4_0",
      max_ctx: 8192,
      engine_version: "fake-1.0",
      ...meta,
    };
    this.script =
      script ??
      ((reqId, _params, handlers) => {
        handlers.onToken?.({
          op: "tok",
          req_id: reqId,
          text: "ok",
          is_prefill_done: true,
        });
        handlers.onDone?.({ op: "done", req_id: reqId, reason: "stop", tokens: 1 });
      });
  }

  generate(reqId: string, params: GenerateParams, handlers: GenerateHandlers): void {
    this.requests.push({ reqId, params });
    void this.script(reqId, params, handlers);
  }

  cancel(reqId: string): void {
    this.cancels.push(reqId);
  }

  close(): void {
    this.connected = false;
  }

  async waitForReady(): Promise<EngineMeta> {
    return this.meta;
  }
}

export function parseSse(text: string): { frames: Array<Record<string, unknown>>; done: boolean } {
  const frames: Array<Record<string, unknown>> = [];
  let done = false;
  for (const block of text.split("\n\n")) {
    const line = block.trim();
    if (!line.startsWith("data:")) continue;
    const payload = line.slice("data:".length).trim();
    if (payload === "[DONE]") {
      done = true;
      continue;
    }
    frames.push(JSON.parse(payload) as Record<string, unknown>);
  }
  return { frames, done };
}

export function toolCallFrom(
  frames: Array<Record<string, unknown>>,
): { name: string; arguments: string; id: string } | null {
  for (const frame of frames) {
    const choices = frame["choices"] as Array<Record<string, unknown>> | undefined;
    const delta = choices?.[0]?.["delta"] as Record<string, unknown> | undefined;
    const calls = delta?.["tool_calls"] as
      | Array<{ id: string; function: { name: string; arguments: string } }>
      | undefined;
    if (calls !== undefined && calls.length > 0) {
      return {
        id: calls[0]!.id,
        name: calls[0]!.function.name,
        arguments: calls[0]!.function.arguments,
      };
    }
  }
  return null;
}

export function collectDelta(
  frames: Array<Record<string, unknown>>,
  key: "reasoning_content" | "content",
): string {
  let out = "";
  for (const frame of frames) {
    const choices = frame["choices"] as Array<Record<string, unknown>> | undefined;
    const delta = choices?.[0]?.["delta"] as Record<string, unknown> | undefined;
    const value = delta?.[key];
    if (typeof value === "string") out += value;
  }
  return out;
}
