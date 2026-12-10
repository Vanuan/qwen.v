#!/usr/bin/env python3
"""G5.1 Tier-B token-agreement parity against the oracle argmax.

Compares the engine's generated token stream (first line of `--gen` output,
comma-separated) to tests/oracle/argmax.txt produced by tools/oracle_dump.py.
Per-position logit cos is checked separately once a `--logits` engine mode
exists; token agreement is the coarse gate.

  tools/parity.py --engine-tokens build/gen.txt --oracle tests/oracle --min 0.99
"""
import argparse
import sys
from pathlib import Path


def _ints(s: str) -> list[int]:
    out = []
    for tok in s.replace(",", " ").split():
        try:
            out.append(int(tok))
        except ValueError:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-tokens", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--min", type=float, default=0.99)
    a = ap.parse_args()

    oracle = Path(a.oracle)
    # Prefer a greedy continuation written by `oracle_dump.py --gen N`; fall
    # back to per-position argmax (the prompt-token predictions).
    gen = oracle / "gen.txt"
    am = oracle / "argmax.txt"
    src = gen if gen.exists() else am
    if not src.exists():
        print(f"missing {gen} or {am}; run tools/oracle_dump.py first", file=sys.stderr)
        return 2
    ref = _ints(src.read_text())

    lines = Path(a.engine_tokens).read_text().splitlines() if Path(a.engine_tokens).exists() else []
    eng = []
    for line in lines:
        if line and all(c.isdigit() or c == "," for c in line):
            eng = _ints(line)
            break
    n = min(len(ref), len(eng))
    if n == 0:
        print("empty token stream", file=sys.stderr)
        return 2
    agree = sum(1 for i in range(n) if ref[i] == eng[i]) / n
    ok = agree >= a.min
    print(f"G5.1 token agreement {agree:.4f} over {n} ({src.name}) -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
