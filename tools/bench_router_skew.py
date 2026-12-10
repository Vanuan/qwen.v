#!/usr/bin/env python3
"""Router-skew and consecutive-token overlap study for Qwen4-35B-A3B (Q3_K).

Drives ONE persistent `--serve` session and uses the engine's built-in routing
telemetry (`ROUTE_RESET` / `ROUTE_DUMP`) to record, per layer, which of the 256
routed experts each token selects. From that we answer three questions:

  1. If we spend spare VRAM on a static hot-expert pin set, how many of the live
     top-8 selections does it cover out of sample (calibration -> held-out)?
  2. How uneven is routing across layers (global-greedy vs uniform-per-layer)?
  3. How much do consecutive tokens overlap (MTP / speculative sizing)?

Nothing here touches the artifact or the kernels; the engine only reads weights.

  tools/bench_router_skew.py --core /home/john/qwen4/qwen4_core.q4e \
      --tokenizer /home/john/qwen4/tokenizer.json \
      --cal build/route_cal.json --eval build/route_eval.json

The tokenizer + chat template path is borrowed from tools/chat.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import chat as ch  # noqa: E402

Q3K_EXPERT_BYTES = 1_351_680
N_LAYERS, N_EXPERTS, TOP_K = 40, 256, 8
# Uniform-routing baseline for the same M-token unions (from the brief).
UNIFORM_EM = {2: 15.75, 3: 23.26, 4: 30.53}
# Quiet-host decode model: cpu_ms(hit) = 39.5*(1-hit) + 24.9.
CPU_MS_BASE, CPU_MS_FLOOR = 39.5, 24.9
BUDGETS = [  # (label, MiB, expert count)
    ("1.00 GiB", 1024, 794),
    ("1.50 GiB", 1536, 1191),
    ("1.58 GiB (64k KV)", 1618, 1255),
    ("1.80 GiB (32k KV)", 1843, 1429),
]

# --- prompt sets -----------------------------------------------------------
# Four domains, two calibration prompts each and one disjoint held-out prompt
# each. "think" toggles the template's reasoning block, so routing is sampled
# on both a bare-answer and a reasoning prompt.
CAL = [
    ("chat", False, "You are a patient, precise assistant. Explain in a friendly way why the sky is blue, then summarise the explanation in one sentence."),
    ("chat", False, "A friend asks whether it is worth learning to sail. Give a balanced answer weighing cost, time, and enjoyment, with a short recommendation."),
    ("code", False, "Write a Python function that merges two sorted lists in O(n+m) time without using sorted(). Then show three unit tests, including an empty-input edge case."),
    ("code", False, "Here is a C function that copies a string:\n\nvoid copy(char *dst, const char *src) { while (*src) *dst++ = *src++; *dst = 0; }\n\nReview it for correctness and undefined behaviour, and propose a safer version."),
    ("math", True, "A train leaves at 14:20 travelling 80 km/h. A second train leaves the same station at 15:05 travelling 110 km/h on the same track. At what time does the second train catch the first? Show every step."),
    ("math", True, "Compute the sum of the first 500 positive integers, then the sum of their squares, and explain the closed-form formulas you used."),
    ("prose", False, "Summarise the causes of the 1970s oil crisis in three short paragraphs suitable for a general audience, naming the key events and countries."),
    ("prose", False, "Write an encyclopedia-style paragraph about how coral reefs form, covering the role of zooxanthellae, calcification, and the timescales involved."),
]
EVAL = [
    ("chat", False, "Describe the difference between weather and climate, and explain one common misconception, in a way a curious twelve-year-old would understand."),
    ("code", False, "Implement a lock-free single-producer single-consumer ring buffer in C11 atomics. Explain the memory orderings you chose and why they are correct."),
    ("math", True, "A cylindrical tank of radius 2 m and height 5 m is filled at 3 litres per second. How long until it is full? Derive the formula from first principles."),
    ("prose", False, "Explain in two paragraphs how the invention of the printing press changed European society, focusing on literacy, religion, and the spread of ideas."),
]


class RouterSession:
    """One long-lived `--serve` process driven line by line."""

    def __init__(self, engine: str, core: str, threads: int | None = None):
        cmd = [engine, "--serve", core]
        if threads:
            cmd.append(str(threads))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self._wait_ready()

    def _wait_ready(self) -> None:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit("serve exited during startup (check MemAvailable guard)")
            if line.startswith("READY"):
                return
            print("  [serve]", line.rstrip("\n"), file=sys.stderr)

    def _send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _ok(self) -> None:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit("serve exited")
            line = line.rstrip("\n")
            if line.startswith("OK"):
                return
            if line.startswith("ERR"):
                raise SystemExit(line)

    def reset(self) -> None:
        self._send("RESET")
        self._ok()

    def route_reset(self) -> None:
        self._send("ROUTE_RESET")
        self._ok()

    def route_dump(self, path: str) -> None:
        self._send(f"ROUTE_DUMP {path}")
        self._ok()

    def gen(self, n: int, ids: list[int], temp: float = 0.0, seed: int = 0,
            stop: bool = False) -> list[int]:
        self._send(f"GEN {n} {temp} {seed} {1 if stop else 0} " + " ".join(map(str, ids)))
        toks: list[int] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit("serve exited mid-generation")
            line = line.rstrip("\n")
            if line.startswith("TOK "):
                toks.append(int(line[4:]))
            elif line.startswith("DONE"):
                return toks
            elif line.startswith("ERR"):
                raise SystemExit(line)

    def close(self) -> None:
        try:
            self._send("QUIT")
            self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def render(tok, template: str | None, prompt: str, think: bool) -> list[int]:
    text = ch.build_prompt(tok, prompt, template, raw=template is None,
                           enable_thinking=think)
    return tok.encode(text).ids


def run_set(session: RouterSession, tok, template: str | None,
            items, n_gen: int, out_path: str) -> dict:
    """Reset the route histogram, run every prompt as a fresh conversation,
    then dump the aggregated JSON."""
    session.route_reset()
    total = 0
    for i, (domain, think, prompt) in enumerate(items):
        ids = render(tok, template, prompt, think)
        # Fresh recurrent state per prompt; RESET also clears only the M-window.
        session.reset()
        got = session.gen(n_gen, ids)
        total += len(ids) + len(got)
        print(f"  [{domain}{'/think' if think else ''}] prompt={len(ids)} gen={len(got)}  "
              f"({total} tokens so far)", file=sys.stderr)
    session.route_dump(out_path)
    data = json.loads(Path(out_path).read_text())
    print(f"  wrote {out_path}: tokens={data['tokens']}", file=sys.stderr)
    return data


# --- analysis --------------------------------------------------------------
def totals(hist):
    return sum(sum(row) for row in hist)


def greedy_pairs(hist):
    """All (layer, expert) sorted by calibration hit count, descending."""
    pairs = [(hist[l][e], l, e) for l in range(N_LAYERS) for e in range(N_EXPERTS)]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    return pairs


def hit_rate(hist, sel, tokens):
    if tokens <= 0:
        return 0.0
    s = sum(hist[l][e] for (l, e) in sel)
    # Each token makes TOP_K selections in every one of the N_LAYERS layers.
    return s / (tokens * TOP_K * N_LAYERS)


def greedy_sel(cal, k):
    return [(l, e) for (_h, l, e) in greedy_pairs(cal)[:k]]


def uniform_sel(cal, k):
    """Spread the budget evenly over layers (floor, then +1 to the layers whose
    next-best expert has the highest calibration count)."""
    per = k // N_LAYERS
    extra = k - per * N_LAYERS
    sel = []
    leftovers = []
    for l in range(N_LAYERS):
        order = sorted(range(N_EXPERTS), key=lambda e: (-cal[l][e], e))
        sel += [(l, e) for e in order[:per]]
        if extra:
            leftovers.append((cal[l][order[per]] if per < N_EXPERTS else 0, l, order[per]))
    leftovers.sort(key=lambda t: (-t[0], t[1]))
    sel += [(l, e) for (_c, l, e) in leftovers[:extra]]
    return sel


def layer_skew(hist, tokens):
    shares = []
    for l in range(N_LAYERS):
        h = sorted(hist[l], reverse=True)
        tot = sum(h) or 1
        shares.append(sum(h[:35]) / tot)
    flat = sum(1 for row in hist for c in row if c == 0)
    order = sorted(range(N_LAYERS), key=lambda l: -shares[l])
    return shares, order, flat


def fmt(x, w=6):
    return f"{x:>{w}.2f}"


def analyse(cal, ev):
    tc, te = cal["tokens"], ev["tokens"]
    ch_, eh = cal["hist"], ev["hist"]

    print("\n=== 1. Static VRAM pinning (held-out hit rate) ===")
    print(f"{'budget':<20} {'experts':>7} {'cal hit':>8} {'eval hit':>9} "
          f"{'decode ms':>10} {'tok/s':>7}   {'uniform eval':>12}")
    for label, mib, k in BUDGETS:
        gs = greedy_sel(ch_, k)
        us = uniform_sel(ch_, k)
        hc = hit_rate(ch_, gs, tc)
        he = hit_rate(eh, gs, te)
        ue = hit_rate(eh, us, te)
        cpu_ms = CPU_MS_BASE * (1 - he) + CPU_MS_FLOOR
        print(f"{label:<20} {k:>7} {hc*100:>7.1f}% {he*100:>8.1f}% "
              f"{cpu_ms:>10.1f} {1000.0/cpu_ms:>7.1f}   {ue*100:>11.1f}%")

    print("\n=== 2. Layer skew (calibration) ===")
    shares, order, flat = layer_skew(ch_, tc)
    srt = sorted(shares)
    med = (srt[N_LAYERS // 2] + srt[(N_LAYERS - 1) // 2]) / 2
    print(f"top-35-expert share across layers: min={min(shares)*100:.1f}%  "
          f"median={med*100:.1f}%  max={max(shares)*100:.1f}%")
    print("most-skewed layers (id: top-35 share): " +
          ", ".join(f"{l}:{shares[l]*100:.1f}%" for l in order[:5]))
    print("flattest    layers (id: top-35 share): " +
          ", ".join(f"{l}:{shares[l]*100:.1f}%" for l in order[-5:]))
    print(f"experts with 0 hits over {tc} tokens: {flat} / {N_LAYERS*N_EXPERTS}")

    print("\n=== 3. Consecutive-token overlap (MTP sizing) ===")
    print(f"{'M':>2} {'measured E(M)':>14} {'uniform':>9} {'total shared':>13} {'pairwise ovl':>13}")
    for m in (2, 3, 4):
        em = sum(ev[f"e{m}"]) / N_LAYERS
        shared = m * TOP_K - em               # distinct experts saved vs m*8
        # Average overlap of an adjacent pair, assuming the shared mass is spread
        # evenly over the (m-1) neighbours of the newest token.
        ovl = shared / (m - 1) / TOP_K * 100.0
        print(f"{m:>2} {em:>14.2f} {UNIFORM_EM[m]:>9.2f} {shared:>13.2f} {ovl:>12.1f}%")

    # Go / no-go at the 32k-KV budget (1.80 GiB).
    k = BUDGETS[-1][2]
    he = hit_rate(eh, greedy_sel(ch_, k), te)
    print("\n=== Go / No-Go ===")
    if he >= 0.20:
        print(f"held-out hit {he*100:.1f}% at 1.80 GiB >= 20%  -> static pinning viable "
              f"(feed build/route_cal.json into the pin list)")
    elif he >= 0.12:
        print(f"held-out hit {he*100:.1f}% at 1.80 GiB is marginal (12-20%) -> "
              f"compare against the 64k-KV option")
    else:
        print(f"held-out hit {he*100:.1f}% at 1.80 GiB < 12%  -> routing is flat; "
              f"spend the VRAM on 64k/128k KV instead")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=str(REPO / "bin" / "qwen4_gp107"))
    ap.add_argument("--core", default="/home/john/qwen4/qwen4_core.q4e")
    ap.add_argument("--tokenizer", default="/home/john/qwen4/tokenizer.json")
    ap.add_argument("--template", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--cal-gen", type=int, default=170,
                    help="decode tokens generated per calibration prompt")
    ap.add_argument("--eval-gen", type=int, default=150,
                    help="decode tokens generated per held-out prompt")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--cal", default=str(REPO / "build" / "route_cal.json"))
    ap.add_argument("--eval", default=str(REPO / "build" / "route_eval.json"))
    ap.add_argument("--analyse-only", action="store_true",
                    help="reuse existing cal/eval JSON instead of running inference")
    a = ap.parse_args()

    if not a.analyse_only:
        tok = ch.load_tokenizer(a.tokenizer)
        template = ch.load_template(a.tokenizer, a.template)
        if template is None:
            print("warning: no chat template; sending prompts verbatim", file=sys.stderr)
        print(f"starting --serve on {a.core}", file=sys.stderr)
        s = RouterSession(a.engine, a.core, a.threads)
        try:
            print("calibration set:", file=sys.stderr)
            run_set(s, tok, template, CAL, a.cal_gen, a.cal)
            print("held-out set:", file=sys.stderr)
            run_set(s, tok, template, EVAL, a.eval_gen, a.eval)
        finally:
            s.close()

    cal = json.loads(Path(a.cal).read_text())
    ev = json.loads(Path(a.eval).read_text())
    print(f"\ncalibration: {cal['tokens']} tokens   held-out: {ev['tokens']} tokens")
    analyse(cal, ev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
