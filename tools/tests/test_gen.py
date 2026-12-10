"""`--gen n` emits exactly `n` tokens and lands on `pos = len(prompt) + n`.

The steady-state averages skip the first four generated tokens, but those
tokens must still be *emitted*: `cmd_gen` once consumed them as warm-up and fed
them back, which shifted the whole stream — invisible against a flat synthetic
artifact, but fatal for text and for G5.1 parity against an oracle's
continuation. This gates the count, the final position and the first token.

Runs only where a full-scale artifact and a CUDA device are available; the
synthetic `make synthetic-full` artifact is enough because the assertions are
about the stream's length/position, not its values.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

import repack

REPO = repack.REPO


def _artifact() -> Path:
    for cand in (os.environ.get("QWEN4_CORE"),
                 REPO / "build" / "full" / "qwen4_core.q4e"):
        if cand and Path(cand).exists():
            return Path(cand)
    pytest.skip("needs a full-scale artifact (make synthetic-full EXPERT_QUANT=q3k)")


def _run(vbin, core: Path, ids: list[int], n: int) -> tuple[list[int], int, int]:
    r = subprocess.run(
        [str(vbin), "--gen", str(core), ",".join(map(str, ids)), str(n), "0"],
        capture_output=True, text=True, timeout=1800,
    )
    out = r.stdout + r.stderr
    if r.returncode != 0:
        if re.search(r"MemAvailable|insufficient|init failed|load failed|CUDA init", out):
            pytest.skip("cannot load the full-scale artifact here: " + out.strip().splitlines()[-1])
        raise AssertionError(out)
    toks: list[int] = []
    for line in out.splitlines():
        if line and all(c.isdigit() or c == "," for c in line):
            toks = [int(x) for x in line.split(",") if x]
            break
    m_pos = re.search(r"^pos=(\d+)$", out, re.M)
    assert m_pos, out
    m_steady = re.search(r"steady: (\d+) tokens", out)
    steady = int(m_steady.group(1)) if m_steady else 0
    return toks, int(m_pos.group(1)), steady


@pytest.fixture(scope="module")
def core(vbin):
    r = subprocess.run([str(vbin), "--probe"], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        pytest.skip("needs a CUDA device: " + (r.stdout + r.stderr).strip().splitlines()[-1])
    return _artifact()


_CACHE: dict[tuple, tuple[list[int], int, int]] = {}


def _cached(vbin, core: Path, ids: list[int], n: int) -> tuple[list[int], int, int]:
    """One artifact load per distinct (prompt, n): each run maps ~15 GB."""
    key = (str(core), tuple(ids), n)
    if key not in _CACHE:
        _CACHE[key] = _run(vbin, core, list(ids), n)
    return _CACHE[key]


def test_gen_emits_every_requested_token(vbin, core):
    prompt = [11, 22, 33, 44, 55]
    toks, pos, steady = _cached(vbin, core, prompt, 6)
    assert len(toks) == 6, f"asked for 6 tokens, got {len(toks)}"
    assert pos == len(prompt) + 6, f"pos={pos}, want {len(prompt) + 6}"
    # Timing skips the first four generated tokens, but only for the averages.
    assert steady == 2, f"steady window {steady}, want 6 - 4"


def test_gen_short_run_keeps_all_tokens(vbin, core):
    prompt = [11, 22, 33]
    toks, pos, steady = _cached(vbin, core, prompt, 2)
    assert len(toks) == 2
    assert pos == len(prompt) + 2
    assert steady == 2  # fewer than four tokens: nothing is excluded


def test_first_token_matches_single_step(vbin, core):
    """No hidden steps before the first emitted token."""
    prompt = [11, 22, 33, 44, 55]
    one = _cached(vbin, core, prompt, 1)[0]
    six = _cached(vbin, core, prompt, 6)[0]
    assert one and six
    assert six[0] == one[0], f"--gen 6 starts at {six[0]}, --gen 1 at {one[0]}"
