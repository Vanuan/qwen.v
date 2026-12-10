"""Step 4 — batched prefill must equal token-by-token decode.

`--prefill` runs a prompt layer-major (batched dense projections, chunked CPU
routed experts, per-token QSA/GDN/HC) then decodes; `--gen` runs the same prompt
token-by-token. Because the batched path reuses the identical kernels (gemm is
bit-identical to gemv) and reduces the chunked MoE in top-k rank order with the
same FMA chain, the two must agree bit-for-bit: identical next-16 greedy tokens
and logits cosine >= 0.9999 (in practice exactly 1.0).

Runs against the synthetic `make synthetic-full` artifact by default (set
QWEN4_CORE for the real weights); skipped without CUDA.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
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


def _run(vbin, core: Path, mode: str, ids: str, n: int, dump: Path):
    env = dict(os.environ)
    env["QWEN4_DUMP_LOGITS"] = str(dump)
    # Force the bit-exact CPU chunked MoE so this stays a strict regression gate;
    # the default GPU gemm_q3k path is measured separately (it is Tier-A, not
    # bit-identical, because of accumulation order + __expf SiLU).
    env["QWEN4_PREFILL_CPU_MOE"] = "1"
    # Keep the decode side on the same (CPU) expert engine too: pinning defaults
    # ON and runs some experts on the GPU, which is Tier-A rather than
    # bit-identical. This gate isolates batched-prefill vs token-major, so both
    # sides must use the same engine.
    env["QWEN4_PIN_EXPERTS"] = "0"
    r = subprocess.run([str(vbin), mode, str(core), ids, str(n), "0"],
                       capture_output=True, text=True, timeout=1800, env=env)
    if r.returncode != 0:
        out = r.stdout + r.stderr
        if re.search(r"MemAvailable|insufficient|init failed|load failed|CUDA init", out):
            pytest.skip("cannot load the artifact here: " + out.strip().splitlines()[-1])
        raise AssertionError(out)
    toks = ""
    for line in r.stdout.splitlines():
        if re.fullmatch(r"[0-9,]+", line):
            toks = line
            break
    return toks, r.stdout


def test_prefill_matches_token_major(vbin, core, tmp_path):
    ids = ",".join(str(12000 + i * 7) for i in range(256))
    gt, gout = _run(vbin, core, "--gen", ids, 16, tmp_path / "lg.f32")
    pt, pout = _run(vbin, core, "--prefill", ids, 16, tmp_path / "lp.f32")

    assert gt and pt, ("missing token line", gout, pout)
    assert gt == pt, f"next-16 greedy tokens differ\n gen={gt}\n pf ={pt}"

    a = np.fromfile(tmp_path / "lg.f32", np.float32)
    b = np.fromfile(tmp_path / "lp.f32", np.float32)
    assert a.size == b.size > 0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        # synthetic artifact (zero weights) -> logits are all zero on both paths
        assert np.array_equal(a, b)
    else:
        cos = float(a @ b) / (na * nb)
        assert cos >= 0.9999, f"prompt logits cos={cos}"

    # Surface the throughput the run reported (visible under pytest -s).
    for line in pout.splitlines():
        if line.startswith("prefill:") or line.startswith("  stages "):
            print(line)
