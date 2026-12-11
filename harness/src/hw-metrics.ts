/**
 * Hardware sampling for the HUD. `nvidia-smi` is polled out-of-band and the
 * event loop keeps serving SSE; host CPU comes from /proc/stat deltas.
 */

export interface GpuSnapshot {
  util_pct: number;
  mem_used_mib: number;
  mem_total_mib: number;
  temp_c: number;
  power_w: number;
  clock_mhz: number;
}

export interface HostSnapshot {
  cpu_pct: number;
  mem_used_mib: number;
  mem_total_mib: number;
  load1: number;
}

export interface HwSnapshot {
  ts: number;
  gpu: GpuSnapshot | null;
  host: HostSnapshot | null;
  error: string | null;
}

export interface HwMetricsOptions {
  intervalMs?: number;
  enableGpu?: boolean;
  enableHost?: boolean;
  smiTimeoutMs?: number;
}

const SMI_QUERY = [
  "nvidia-smi",
  "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
  "--format=csv,noheader,nounits",
];

export class HwMetrics {
  private readonly intervalMs: number;
  private readonly enableGpu: boolean;
  private readonly enableHost: boolean;
  private readonly smiTimeoutMs: number;
  private timer: ReturnType<typeof setInterval> | null = null;
  private polling = false;
  private last: HwSnapshot = { ts: Date.now(), gpu: null, host: null, error: null };
  private prevCpu: { total: number; idle: number } | null = null;
  private stopped = false;

  constructor(options: HwMetricsOptions = {}) {
    this.intervalMs = options.intervalMs ?? 500;
    this.enableGpu = options.enableGpu ?? true;
    this.enableHost = options.enableHost ?? true;
    this.smiTimeoutMs = options.smiTimeoutMs ?? 1500;
  }

  get running(): boolean {
    return this.timer !== null;
  }

  start(): void {
    if (this.timer !== null) return;
    this.stopped = false;
    void this.poll();
    this.timer = setInterval(() => void this.poll(), this.intervalMs);
    // Do not keep a test process alive just for the sampler.
    if (typeof this.timer === "object" && this.timer !== null && "unref" in this.timer) {
      (this.timer as { unref?: () => void }).unref?.();
    }
  }

  stop(): void {
    this.stopped = true;
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  snapshot(): HwSnapshot {
    return this.last;
  }

  private async poll(): Promise<void> {
    if (this.polling || this.stopped) return;
    this.polling = true;
    try {
      const [gpu, host] = await Promise.all([
        this.enableGpu ? this.pollGpu() : Promise.resolve(null),
        this.enableHost ? this.pollHost() : Promise.resolve(null),
      ]);
      this.last = {
        ts: Date.now(),
        gpu: gpu ?? this.last.gpu,
        host: host ?? this.last.host,
        error: gpu === null && this.enableGpu ? "nvidia-smi unavailable" : null,
      };
    } finally {
      this.polling = false;
    }
  }

  private async pollGpu(): Promise<GpuSnapshot | null> {
    let proc: ReturnType<typeof Bun.spawn> | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    try {
      proc = Bun.spawn({ cmd: SMI_QUERY, stdout: "pipe", stderr: "pipe" });
      timer = setTimeout(() => proc?.kill(), this.smiTimeoutMs);
      const stdout = await new Response(proc.stdout as ReadableStream<Uint8Array>).text();
      await proc.exited;
      const first = stdout.split(/\r?\n/, 1)[0]?.trim();
      if (first === undefined || first === "") return null;
      const fields = first.split(",").map((field) => Number(field.trim()));
      if (fields.length < 6 || fields.some((value) => Number.isNaN(value))) return null;
      return {
        util_pct: fields[0]!,
        mem_used_mib: fields[1]!,
        mem_total_mib: fields[2]!,
        temp_c: fields[3]!,
        power_w: fields[4]!,
        clock_mhz: fields[5]!,
      };
    } catch {
      return null;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  private async pollHost(): Promise<HostSnapshot | null> {
    try {
      const [stat, meminfo, loadavg] = await Promise.all([
        Bun.file("/proc/stat").text(),
        Bun.file("/proc/meminfo").text(),
        Bun.file("/proc/loadavg").text(),
      ]);
      const cpuLine = stat.split("\n", 1)[0] ?? "";
      const parts = cpuLine.trim().split(/\s+/).slice(1, 9).map(Number);
      if (parts.length < 8 || parts.some((value) => Number.isNaN(value))) return null;
      const [user, nice, system, idle, iowait, irq, softirq, steal] = parts as [
        number,
        number,
        number,
        number,
        number,
        number,
        number,
        number,
      ];
      const total = user + nice + system + idle + iowait + irq + softirq + steal;
      const idleAll = idle + iowait;
      let cpuPct = 0;
      if (this.prevCpu !== null) {
        const totalDelta = total - this.prevCpu.total;
        const idleDelta = idleAll - this.prevCpu.idle;
        if (totalDelta > 0) cpuPct = 100 * (1 - idleDelta / totalDelta);
      }
      this.prevCpu = { total, idle: idleAll };

      const memTotalKb = /^MemTotal:\s+(\d+)\s+kB$/m.exec(meminfo)?.[1];
      const memAvailableKb = /^MemAvailable:\s+(\d+)\s+kB$/m.exec(meminfo)?.[1];
      const totalKb = memTotalKb === undefined ? 0 : Number(memTotalKb);
      const availableKb = memAvailableKb === undefined ? 0 : Number(memAvailableKb);
      const load1 = Number((loadavg.trim().split(/\s+/)[0] ?? "0"));

      return {
        cpu_pct: Math.round(Math.min(100, Math.max(0, cpuPct)) * 10) / 10,
        mem_used_mib: Math.round((totalKb - availableKb) / 1024),
        mem_total_mib: Math.round(totalKb / 1024),
        load1: Number.isNaN(load1) ? 0 : load1,
      };
    } catch {
      return null;
    }
  }
}
