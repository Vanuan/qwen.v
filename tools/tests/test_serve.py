"""`--serve`: a long-lived session must be restartable without a reload.

The risk this gates is state leaking across turns: `RESET` has to zero the GDN
recurrence, conv rings, PLE conv state and `pos`, and reseed the sampler, so the
next `GEN` is bit-identical to a fresh cold boot of the same prompt. `DONE pos`
makes the position arithmetic explicit, which is what catches a partially reset
cursor even when the sampled ids happen to collide.

Runs against the synthetic `make synthetic-full` artifact by default (set
QWEN4_CORE to a real artifact for the strong check); skipped without CUDA.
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


@pytest.fixture(scope="module")
def core(vbin):
    r = subprocess.run([str(vbin), "--probe"], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        pytest.skip("needs a CUDA device: " + (r.stdout + r.stderr).strip().splitlines()[-1])
    return _artifact()


def _serve(vbin, core: Path, script: str) -> str:
    r = subprocess.run([str(vbin), "--serve", str(core)], input=script,
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        out = r.stdout + r.stderr
        if re.search(r"MemAvailable|insufficient|init failed|load failed|CUDA init", out):
            pytest.skip("cannot load the full-scale artifact here: " + out.strip().splitlines()[-1])
        raise AssertionError(out)
    return r.stdout


def _generations(out: str) -> list[tuple[list[int], int, int, int]]:
    """[(tokens, emitted, pos, stop)] for each GEN, in order."""
    gens: list[tuple[list[int], int, int, int]] = []
    cur: list[int] = []
    for line in out.splitlines():
        if line.startswith("TOK "):
            cur.append(int(line[4:]))
        elif line.startswith("DONE"):
            fields = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
            gens.append((cur, int(fields["emitted"]), int(fields["pos"]), int(fields["stop"])))
            cur = []
    return gens


def test_serve_streams_every_token(vbin, core):
    out = _serve(vbin, core, "GEN 5 0 7 0 11 22\nQUIT\n")
    assert out.splitlines()[0].startswith("artifact:")
    gens = _generations(out)
    assert len(gens) == 1
    toks, emitted, pos, stop = gens[0]
    assert emitted == 5 and len(toks) == 5
    assert pos == 2 + 5
    assert stop == 0
    assert "STAT tokens=1 " in out  # 5 generated, 4 are the warm-up window


def test_reset_restores_a_cold_boot(vbin, core):
    gen = "GEN 4 0.9 4242 0 11 22 33"
    cold = _generations(_serve(vbin, core, gen + "\nQUIT\n"))[0]
    session = _generations(_serve(
        vbin, core,
        gen + "\nGEN 4 0.9 999 0 44 55\nRESET\n" + gen + "\nQUIT\n"))
    assert len(session) == 3, session
    assert session[0][0] == cold[0], "first GEN differs from a cold boot"
    assert session[2][0] == cold[0], "post-RESET GEN is not bit-identical"
    assert session[2][1] == cold[1]
    assert session[2][2] == cold[2], "RESET did not restore pos"
    assert session[1][2] > session[0][2], "pos must keep advancing without RESET"
    # The mid-session GEN appended its 2 prompt ids plus 4 generated tokens.
    assert session[1][2] == session[0][2] + 2 + 4


def test_reset_command_acknowledged(vbin, core):
    out = _serve(vbin, core, "RESET\nQUIT\n")
    assert "OK RESET pos=0" in out


def test_route_telemetry(vbin, core, tmp_path):
    """ROUTE_RESET/ROUTE_DUMP: fixed-size routing histogram that stays
    structurally consistent (mass, per-layer balance, window counts)."""
    import json

    dump = tmp_path / "route.json"
    # 2 prompt ids + 4 generated tokens = 6 tokens, one continuous segment.
    out = _serve(vbin, core,
                 f"ROUTE_RESET\nGEN 4 0 7 0 11 22\nROUTE_DUMP {dump}\nQUIT\n")
    assert "OK ROUTE_RESET" in out
    assert "OK ROUTE_DUMP" in out
    d = json.loads(dump.read_text())
    assert d["tokens"] == 6
    assert d["n_layers"] == 40 and d["n_experts"] == 256 and d["top_k"] == 8
    assert len(d["hist"]) == 40 and len(d["hist"][0]) == 256
    # Every token makes one top-8 selection in every layer.
    assert sum(sum(r) for r in d["hist"]) == d["tokens"] * 8 * 40
    assert [sum(r) for r in d["hist"]] == [d["tokens"] * 8] * 40
    # One prompt with no mid-segment RESET -> exactly tokens-1 M=2 windows.
    assert d["m2"] == [d["tokens"] - 1] * 40
    for k in ("e2", "e3", "e4"):
        assert all(8.0 <= v <= 32.0 for v in d[k])


def test_route_reset_is_idempotent_for_generation(vbin, core):
    """Enabling telemetry must not perturb the token stream: a GEN with
    ROUTE_RESET before it matches the same GEN without it."""
    gen = "GEN 3 0 99 0 11 22"
    a = _generations(_serve(vbin, core, "ROUTE_RESET\n" + gen + "\nQUIT\n"))[0]
    b = _generations(_serve(vbin, core, gen + "\nQUIT\n"))[0]
    assert a[0] == b[0]
