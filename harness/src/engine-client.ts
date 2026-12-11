/**
 * UDS client for the bare-metal engine. One NDJSON frame per line in each
 * direction; requests are multiplexed by `req_id`.
 */

import { HttpError } from "./errors";
import {
  MAX_FRAME_BYTES,
  PROTOCOL_VERSION,
  isEngineResponseFrame,
  type DoneFrame,
  type EngineMeta,
  type ErrorFrame,
  type GenerateFrame,
  type TokenFrame,
} from "./protocol";

export interface GenerateParams {
  prompt: string;
  prompt_ids?: number[];
  snapshot_at?: number;
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  stop: string[];
  preserve_thinking: boolean;
}

export interface GenerateHandlers {
  onToken?: (frame: TokenFrame) => void;
  onDone?: (frame: DoneFrame) => void;
  onError?: (frame: ErrorFrame) => void;
}

export interface InferenceEngine {
  readonly meta: EngineMeta | null;
  readonly connected: boolean;
  generate(reqId: string, params: GenerateParams, handlers: GenerateHandlers): void;
  cancel(reqId: string): void;
  close(): void;
  waitForReady?(timeoutMs?: number): Promise<EngineMeta>;
}

export interface EngineClientOptions {
  path: string;
  connectTimeoutMs?: number;
  reconnectDelayMs?: number;
  maxReconnectDelayMs?: number;
  autoReconnect?: boolean;
  onStatus?: (connected: boolean, meta: EngineMeta | null) => void;
  onMeta?: (meta: EngineMeta) => void;
}

interface Waiter {
  resolve: (meta: EngineMeta) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export class EngineClient implements InferenceEngine {
  readonly path: string;
  private readonly connectTimeoutMs: number;
  private readonly reconnectDelayMs: number;
  private readonly maxReconnectDelayMs: number;
  private readonly autoReconnect: boolean;
  private readonly onStatus: ((connected: boolean, meta: EngineMeta | null) => void) | undefined;
  private readonly onMeta: ((meta: EngineMeta) => void) | undefined;

  private socket: Bun.Socket<undefined> | null = null;
  private decoder = new TextDecoder();
  private rx = "";
  private metaValue: EngineMeta | null = null;
  private waiters: Waiter[] = [];
  private inflight = new Map<string, GenerateHandlers>();
  private connecting: Promise<void> | null = null;
  private closedByUser = false;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private attempts = 0;

  constructor(options: EngineClientOptions) {
    this.path = options.path;
    this.connectTimeoutMs = options.connectTimeoutMs ?? 5000;
    this.reconnectDelayMs = options.reconnectDelayMs ?? 250;
    this.maxReconnectDelayMs = options.maxReconnectDelayMs ?? 5000;
    this.autoReconnect = options.autoReconnect ?? true;
    this.onStatus = options.onStatus;
    this.onMeta = options.onMeta;
  }

  get meta(): EngineMeta | null {
    return this.metaValue;
  }

  get connected(): boolean {
    return this.socket !== null;
  }

  /** Opens the socket; resolves once connected, not once `meta` arrives. */
  connect(): Promise<void> {
    if (this.socket !== null) return Promise.resolve();
    if (this.connecting !== null) return this.connecting;
    this.closedByUser = false;
    this.connecting = this.open()
      .catch((err: unknown) => {
        if (!this.closedByUser && this.autoReconnect) this.scheduleReconnect();
        throw err;
      })
      .finally(() => {
        this.connecting = null;
      });
    return this.connecting;
  }

  async waitForReady(timeoutMs = this.connectTimeoutMs): Promise<EngineMeta> {
    if (this.metaValue !== null && this.socket !== null) return this.metaValue;
    if (this.socket === null) void this.connect().catch(() => {});
    return await new Promise<EngineMeta>((resolve, reject) => {
      const waiter: Waiter = {
        resolve,
        reject,
        timer: setTimeout(() => {
          const index = this.waiters.indexOf(waiter);
          if (index >= 0) this.waiters.splice(index, 1);
          reject(
            new HttpError(503, "engine_unavailable", `engine did not send meta within ${timeoutMs} ms`),
          );
        }, timeoutMs),
      };
      this.waiters.push(waiter);
    });
  }

  generate(reqId: string, params: GenerateParams, handlers: GenerateHandlers): void {
    if (this.socket === null) {
      handlers.onError?.({
        op: "err",
        req_id: reqId,
        code: "engine_unavailable",
        message: "engine is not connected",
        fatal: true,
      });
      return;
    }
    const frame: GenerateFrame = {
      op: "generate",
      req_id: reqId,
      prompt: params.prompt,
      ...(params.prompt_ids === undefined ? {} : { prompt_ids: params.prompt_ids }),
      ...(params.snapshot_at === undefined ? {} : { snapshot_at: params.snapshot_at }),
      temperature: params.temperature,
      top_p: params.top_p,
      top_k: params.top_k,
      max_tokens: params.max_tokens,
      stop: params.stop,
      preserve_thinking: params.preserve_thinking,
      protocol: PROTOCOL_VERSION,
    };
    this.inflight.set(reqId, handlers);
    this.write(frame, reqId, handlers);
  }

  cancel(reqId: string): void {
    if (this.socket === null) return;
    if (!this.inflight.has(reqId)) return;
    this.inflight.delete(reqId);
    try {
      this.socket.write(`${JSON.stringify({ op: "cancel", req_id: reqId })}\n`);
    } catch {
      // The socket is already gone; the engine will drop the generation when
      // it notices the connection close.
    }
  }

  close(): void {
    this.closedByUser = true;
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.failInflight("engine_closed", "gateway shut down");
    const socket = this.socket;
    this.socket = null;
    try {
      socket?.end();
    } catch {
      // already closed
    }
    this.rejectWaiters(new HttpError(503, "engine_unavailable", "gateway shut down"));
    this.onStatus?.(false, this.metaValue);
  }

  private async open(): Promise<void> {
    const socket = await new Promise<Bun.Socket<undefined>>((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new HttpError(503, "engine_unavailable", `connect to ${this.path} timed out`));
      }, this.connectTimeoutMs);

      Bun.connect({
        unix: this.path,
        socket: {
          open: (s) => {
            clearTimeout(timer);
            resolve(s);
          },
          data: (_s, data) => {
            this.consume(data);
          },
          close: () => {
            this.handleClose();
          },
          error: (_s, error) => {
            this.handleClose(error);
          },
          connectError: (_s, error) => {
            clearTimeout(timer);
            reject(error);
          },
          binaryType: "uint8array",
        },
      }).catch((err: unknown) => {
        clearTimeout(timer);
        reject(err);
      });
    });

    this.socket = socket;
    if (this.closedByUser) {
      // close() raced with an in-flight connect; do not resurrect the link.
      this.socket = null;
      try {
        socket.end();
      } catch {
        // already closed
      }
      return;
    }
    this.attempts = 0;
    this.onStatus?.(true, this.metaValue);
  }

  private write(frame: GenerateFrame, reqId: string, handlers: GenerateHandlers): void {
    try {
      const line = `${JSON.stringify(frame)}\n`;
      this.socket?.write(line);
    } catch (err) {
      this.inflight.delete(reqId);
      handlers.onError?.({
        op: "err",
        req_id: reqId,
        code: "engine_write_failed",
        message: err instanceof Error ? err.message : String(err),
        fatal: true,
      });
    }
  }

  private consume(data: Uint8Array | Buffer | string): void {
    this.rx += typeof data === "string" ? data : this.decoder.decode(data, { stream: true });
    for (;;) {
      const newline = this.rx.indexOf("\n");
      if (newline < 0) break;
      const line = this.rx.slice(0, newline).replace(/\r$/, "");
      this.rx = this.rx.slice(newline + 1);
      if (line.trim() === "") continue;
      if (line.length > MAX_FRAME_BYTES) {
        this.protocolError(`engine frame exceeded ${MAX_FRAME_BYTES} bytes`);
        continue;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
      } catch (err) {
        this.protocolError(`engine sent invalid NDJSON: ${err instanceof Error ? err.message : err}`);
        continue;
      }
      this.dispatch(parsed);
    }
    if (this.rx.length > MAX_FRAME_BYTES) {
      this.rx = "";
      this.protocolError("engine line buffer overflow");
    }
  }

  private dispatch(value: unknown): void {
    if (!isEngineResponseFrame(value)) {
      this.protocolError("engine sent an unknown frame");
      return;
    }
    switch (value.op) {
      case "meta": {
        this.metaValue = value;
        this.onMeta?.(value);
        for (const waiter of this.waiters.splice(0)) {
          clearTimeout(waiter.timer);
          waiter.resolve(value);
        }
        this.onStatus?.(this.connected, value);
        return;
      }
      case "tok": {
        this.inflight.get(value.req_id)?.onToken?.(value);
        return;
      }
      case "done": {
        const handlers = this.inflight.get(value.req_id);
        this.inflight.delete(value.req_id);
        handlers?.onDone?.(value);
        return;
      }
      case "err": {
        if (value.req_id !== undefined) {
          const handlers = this.inflight.get(value.req_id);
          if (value.fatal !== false) this.inflight.delete(value.req_id);
          handlers?.onError?.(value);
        } else {
          // Connection-level error: fail everything.
          this.failInflight(value.code, value.message);
        }
        return;
      }
    }
  }

  private protocolError(message: string): void {
    this.failInflight("engine_protocol_error", message);
  }

  private failInflight(code: string, message: string): void {
    const pending = [...this.inflight.entries()];
    this.inflight.clear();
    for (const [reqId, handlers] of pending) {
      handlers.onError?.({ op: "err", req_id: reqId, code, message, fatal: true });
    }
  }

  private handleClose(error?: Error): void {
    if (this.socket === null) return;
    this.socket = null;
    this.rx = "";
    this.decoder = new TextDecoder();
    this.failInflight("engine_disconnected", error?.message ?? "engine socket closed");
    this.rejectWaiters(
      new HttpError(503, "engine_unavailable", error?.message ?? "engine socket closed"),
    );
    this.onStatus?.(false, this.metaValue);
    if (!this.closedByUser && this.autoReconnect) this.scheduleReconnect();
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.closedByUser) return;
    const delay = Math.min(
      this.maxReconnectDelayMs,
      this.reconnectDelayMs * 2 ** Math.min(this.attempts, 6),
    );
    this.attempts++;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      void this.connect().catch(() => this.scheduleReconnect());
    }, delay);
    if (typeof this.reconnectTimer === "object" && "unref" in this.reconnectTimer) {
      (this.reconnectTimer as { unref?: () => void }).unref?.();
    }
  }

  private rejectWaiters(error: Error): void {
    for (const waiter of this.waiters.splice(0)) {
      clearTimeout(waiter.timer);
      waiter.reject(error);
    }
  }
}
