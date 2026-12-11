/**
 * Request-scoped telemetry. The gateway owns every token frame, so TTFT,
 * tok/s and phase are derived here rather than instrumented into the engine.
 */

export type SessionPhase = "PREFILL" | "THINK" | "GEN" | "TOOL";

export interface SessionSnapshot {
  req_id: string;
  model: string;
  phase: SessionPhase;
  started_at: number;
  elapsed_ms: number;
  ttft_ms: number | null;
  tokens: number;
  tok_per_s: number;
  kv_used: number | null;
  kv_hit_pct: number | null;
  prompt_tokens: number | null;
  max_tokens: number;
  done: boolean;
  finish_reason: string | null;
  error_code: string | null;
}

export interface TelemetryView {
  ts: number;
  sessions: SessionSnapshot[];
  last: SessionSnapshot | null;
  totals: {
    requests: number;
    completed: number;
    errors: number;
    tokens: number;
  };
  /** Aggregate decode tokens/second, newest last, ~10 Hz over 1 s buckets. */
  spark: number[];
}

interface SessionRecord {
  reqId: string;
  model: string;
  phase: SessionPhase;
  startedAt: number;
  startedAtPerf: number;
  endedAtPerf: number | null;
  firstTokenAtPerf: number | null;
  promptTokens: number | null;
  maxTokens: number;
  tokens: number;
  tokenTimes: number[];
  kvUsed: number | null;
  kvHitPct: number | null;
  done: boolean;
  finishReason: string | null;
  errorCode: string | null;
}

const TOKEN_WINDOW_MS = 2000;
const SPARK_BUCKET_MS = 1000;
const SPARK_LENGTH = 60;
const RECENT_LIMIT = 16;

function nowMs(): number {
  return performance.now();
}

function tokensInWindow(record: SessionRecord, windowMs: number, now: number): number {
  let count = 0;
  for (let i = record.tokenTimes.length - 1; i >= 0; i--) {
    if (now - record.tokenTimes[i]! <= windowMs) count++;
    else break;
  }
  return count;
}

export class TelemetryHub {
  private readonly active = new Map<string, SessionRecord>();
  private readonly recent: SessionSnapshot[] = [];
  private readonly totals = { requests: 0, completed: 0, errors: 0, tokens: 0 };
  private readonly spark: number[] = [];
  private lastSparkAt = 0;

  begin(
    reqId: string,
    options: { model: string; promptTokens?: number | null; maxTokens: number },
  ): void {
    const now = nowMs();
    this.active.set(reqId, {
      reqId,
      model: options.model,
      phase: "PREFILL",
      startedAt: Date.now(),
      startedAtPerf: now,
      endedAtPerf: null,
      firstTokenAtPerf: null,
      promptTokens: options.promptTokens ?? null,
      maxTokens: options.maxTokens,
      tokens: 0,
      tokenTimes: [],
      kvUsed: null,
      kvHitPct: null,
      done: false,
      finishReason: null,
      errorCode: null,
    });
    this.totals.requests++;
  }

  token(
    reqId: string,
    options: {
      n?: number;
      prefillDone?: boolean;
      kvUsed?: number;
      kvHitPct?: number;
      phase?: SessionPhase;
    } = {},
  ): void {
    const record = this.active.get(reqId);
    if (record === undefined) return;
    const now = nowMs();
    const n = options.n !== undefined && options.n > 0 ? options.n : 1;

    // Only a post-prefill frame gives a truthful TTFT. Engines that omit the
    // flag are treated as post-prefill, which is the common case.
    if (options.prefillDone !== false && record.firstTokenAtPerf === null) {
      record.firstTokenAtPerf = now;
    }

    record.tokens += n;
    this.totals.tokens += n;
    for (let i = 0; i < n; i++) record.tokenTimes.push(now);

    const cutoff = now - TOKEN_WINDOW_MS * 2;
    if (record.tokenTimes.length > 256 && record.tokenTimes[0]! < cutoff) {
      record.tokenTimes = record.tokenTimes.filter((time) => time >= cutoff);
    }

    if (options.kvUsed !== undefined) record.kvUsed = options.kvUsed;
    if (options.kvHitPct !== undefined) record.kvHitPct = options.kvHitPct;
    if (options.phase !== undefined) record.phase = options.phase;
  }

  phase(reqId: string, phase: SessionPhase): void {
    const record = this.active.get(reqId);
    if (record !== undefined) record.phase = phase;
  }

  finish(
    reqId: string,
    options: {
      reason?: string;
      tokens?: number;
      promptTokens?: number;
      elapsedMs?: number;
      errorCode?: string;
    } = {},
  ): void {
    const record = this.active.get(reqId);
    if (record === undefined) return;
    record.endedAtPerf = nowMs();
    record.done = true;
    record.finishReason = options.reason ?? null;
    record.errorCode = options.errorCode ?? null;
    if (options.tokens !== undefined && options.tokens > record.tokens) {
      const delta = options.tokens - record.tokens;
      record.tokens = options.tokens;
      this.totals.tokens += delta;
    }
    if (options.promptTokens !== undefined) record.promptTokens = options.promptTokens;
    this.totals.completed++;
    if (record.errorCode !== null) this.totals.errors++;
    this.recent.unshift(this.toSnapshot(record, nowMs()));
    if (this.recent.length > RECENT_LIMIT) this.recent.pop();
    this.active.delete(reqId);
  }

  fail(reqId: string, code: string): void {
    this.finish(reqId, { reason: "error", errorCode: code });
  }

  get activeCount(): number {
    return this.active.size;
  }

  view(): TelemetryView {
    const now = nowMs();
    const sessions = [...this.active.values()]
      .sort((a, b) => a.startedAtPerf - b.startedAtPerf)
      .map((record) => this.toSnapshot(record, now));

    if (now - this.lastSparkAt >= 50) {
      let tokens = 0;
      for (const record of this.active.values()) {
        tokens += tokensInWindow(record, SPARK_BUCKET_MS, now);
      }
      this.spark.push(tokens);
      if (this.spark.length > SPARK_LENGTH) this.spark.shift();
      this.lastSparkAt = now;
    }

    return {
      ts: Date.now(),
      sessions,
      last: sessions[sessions.length - 1] ?? this.recent[0] ?? null,
      totals: { ...this.totals },
      spark: [...this.spark],
    };
  }

  private toSnapshot(record: SessionRecord, now: number): SessionSnapshot {
    const end = record.endedAtPerf ?? now;
    const elapsedMs = end - record.startedAtPerf;
    const ttftMs =
      record.firstTokenAtPerf === null ? null : record.firstTokenAtPerf - record.startedAtPerf;
    const recentTokens = tokensInWindow(record, TOKEN_WINDOW_MS, now);
    return {
      req_id: record.reqId,
      model: record.model,
      phase: record.phase,
      started_at: record.startedAt,
      elapsed_ms: Math.max(0, Math.round(elapsedMs)),
      ttft_ms: ttftMs === null ? null : Math.max(0, Math.round(ttftMs)),
      tokens: record.tokens,
      tok_per_s: Math.round((recentTokens / TOKEN_WINDOW_MS) * 1000 * 10) / 10,
      kv_used: record.kvUsed,
      kv_hit_pct: record.kvHitPct,
      prompt_tokens: record.promptTokens,
      max_tokens: record.maxTokens,
      done: record.done,
      finish_reason: record.finishReason,
      error_code: record.errorCode,
    };
  }
}
