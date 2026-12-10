"""CPU cold-path GEMV: correctness against the Python codec, and real bandwidth.

These are the numbers that replace the guessed 28 GB/s in the roofline.
"""

import re
import shutil
import subprocess
import os

import numpy as np
import pytest

import q4format
import repack

CC = shutil.which("gcc")
SRC = repack.REPO / "csrc" / "avx2_cold.c"

pytestmark = pytest.mark.skipif(CC is None or not SRC.exists(),
                                reason="gcc or avx2_cold.c missing")


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("avx") / "avx2_cold"
    r = subprocess.run(
        [CC, "-O3", "-mavx2", "-mfma", "-mf16c", "-pthread",
         "-o", str(out), str(SRC), "-lm"],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, r.stderr
    return out


def test_selftest(exe):
    r = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SELFTEST PASS" in r.stdout, r.stdout
    cos = float(re.search(r"cosine_vs_fp32=([0-9.]+)", r.stdout).group(1))
    assert cos > 0.999


def test_decoder_matches_python_encoder(exe, tmp_path):
    """The C decoder must reproduce q4format.dequantize exactly.

    This is the only check that pins the *byte layout* (which nibble belongs
    to which element) across the two implementations.
    """
    rng = np.random.default_rng(5)
    x = rng.standard_normal(256).astype(np.float32)
    q = q4format.quantize(x)
    ref = q4format.dequantize(q)
    (tmp_path / "w.bin").write_bytes(q.tobytes())
    (tmp_path / "r.f32").write_bytes(ref.astype("<f4").tobytes())

    r = subprocess.run([str(exe), "--check", str(tmp_path / "w.bin"), str(tmp_path / "r.f32")],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CHECK PASS" in r.stdout, r.stdout


def test_bench_reports_plausible_throughput(exe):
    # The bench is a real 4-thread DRAM stream, so a busy host (another build
    # saturating every core) measures contention, not the kernel. Keep the
    # best of a few attempts, and only skip when the machine is demonstrably
    # loaded: a genuine throughput regression fails on an idle host too.
    best = None
    for _ in range(3):
        r = subprocess.run([str(exe), "--bench", "--threads", "4"],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        gbs = float(re.search(r"gbs=([0-9.]+)", r.stdout).group(1))
        ms = float(re.search(r"ms_per_token=([0-9.]+)", r.stdout).group(1))
        if best is None or gbs > best[0]:
            best = (gbs, ms, r.stdout)
        if gbs > 5.0 and 5.0 < ms < 500.0:
            return
    gbs, ms, out = best
    load1 = os.getloadavg()[0]
    if gbs <= 5.0 and load1 > 4.0:
        pytest.skip(f"host busy (1-min load {load1:.1f}); AVX2 bench got {gbs:.2f} GB/s")
    assert gbs > 5.0, out          # loose floor; ~15 GB/s measured on a quiet host
    assert 5.0 < ms < 500.0, out
