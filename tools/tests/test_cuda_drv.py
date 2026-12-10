"""Gate G1.1 and the KV boot policy for the V driver.

The `vbin` fixture in conftest builds src/ once in a temp dir (so `$embed_file`
resolves and the repo stays clean); these tests assert link hygiene and the
context ladder against it. No GPU required.

Compile- and link-verified only: `cuInit` returns 100 (no device) in this
sandbox, which the driver reports and survives.
"""

import re
import shutil
import subprocess

import pytest

import repack

REPO = repack.REPO
SRC = REPO / "src"
V = REPO / ".toolchain" / "v" / "v" / "v"
NVCC = shutil.which("nvcc")
READELF = shutil.which("readelf")

# The closed Driver API surface. Any addition must be deliberate.
EXPECTED_SYMBOLS = {
    "cuInit", "cuDeviceGet", "cuDeviceGetAttribute", "cuDevicePrimaryCtxRetain",
    "cuCtxSetCurrent", "cuMemGetInfo_v2", "cuMemAlloc_v2", "cuMemFree_v2",
    "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuMemcpyHtoDAsync_v2",
    "cuMemcpyDtoHAsync_v2", "cuMemHostAlloc", "cuMemFreeHost",
    "cuMemHostGetDevicePointer_v2", "cuModuleLoadData", "cuModuleGetFunction",
    "cuLaunchKernel", "cuStreamCreate", "cuStreamSynchronize", "cuStreamWaitEvent",
    "cuEventCreate", "cuEventRecord", "cuEventSynchronize",
}

pytestmark = pytest.mark.skipif(
    NVCC is None or not V.exists(), reason="needs nvcc and the V toolchain"
)


@pytest.fixture(scope="module")
def driver(vbin):
    return vbin


def test_closed_symbol_surface():
    """Exactly the declared symbols, no more. `cuStreamWaitEvent` is one of them."""
    src = (SRC / "cuda_drv.v").read_text()
    syms = re.findall(r"^fn C\.(cu[A-Za-z0-9_]+)\(", src, re.M)
    assert len(syms) == len(set(syms)), sorted(syms)
    assert set(syms) == EXPECTED_SYMBOLS, sorted(set(syms) ^ EXPECTED_SYMBOLS)
    # the header comment mentions libcudart by name, so test the link flags
    for banned in ("-lcudart", "-lcublas", "-lnvrtc"):
        assert banned not in src, banned


def test_selftest(driver):
    r = subprocess.run([str(driver), "--selftest"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)
    assert "SELFTEST PASS" in r.stdout, r.stdout
    assert "embedded cubin:" in r.stdout and "embedded ptx:" in r.stdout


@pytest.mark.skipif(READELF is None, reason="readelf not installed")
def test_g1_1_link_hygiene(driver):
    r = subprocess.run([READELF, "-d", str(driver)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "libcuda.so.1" in r.stdout, r.stdout
    # the whole point of binding _v2 directly and embedding the cubin
    assert "libcudart" not in r.stdout, r.stdout
    assert "libcublas" not in r.stdout, r.stdout
    assert "RPATH" not in r.stdout and "RUNPATH" not in r.stdout, r.stdout


def test_kv_ladder(driver):
    r = subprocess.run([str(driver), "--plan", "1344", "1450", "1520", "1610", "1800"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    out = r.stdout
    assert "1344.0 -> abort" in out, out
    assert "1450.0 -> ctx 4096 Q4_0" in out, out
    assert "1520.0 -> ctx 8192 Q8_0" in out, out
    assert "1610.0 -> ctx 16384 Q8_0" in out, out
    assert "1800.0 -> ctx 32768 Q8_0" in out, out


def test_ladder_matches_repack(driver):
    """Python and V compute all four tiers independently; they must agree.

    The KV cache and the indexer K-cache both scale with ctx. Rebasing only
    the KV cache leaves the indexer 10 MiB short at 16k and 30 MiB at 32k.
    """
    tiers = repack.ladder()
    r = subprocess.run([str(driver), "--plan", "1450", "1520", "1610", "1800"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    for t in tiers:
        q = "Q4_0" if t["q4"] else "Q8_0"
        assert f"ctx {t['ctx']} {q} fixed {t['fixed_mib']:.1f} MiB" in r.stdout, (t, r.stdout)
    fixed = {t["ctx"]: t["fixed_mib"] for t in tiers}
    assert fixed[4096] == pytest.approx(1381.1, abs=0.05)
    assert fixed[8192] == pytest.approx(1448.6, abs=0.05)
    assert fixed[16384] == pytest.approx(1543.6, abs=0.05)
    assert fixed[32768] == pytest.approx(1733.6, abs=0.05)


def test_fixed_sizes_match_spec(driver):
    """The ladder must be derived from the generated fixed_bytes, not guessed."""
    r = subprocess.run([str(driver), "--plan", "1520"], capture_output=True, text=True, timeout=120)
    assert "fixed 1448.6 MiB" in r.stdout, r.stdout


def test_probe_survives_no_device(driver):
    r = subprocess.run([str(driver), "--probe"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    assert "cuInit:" in r.stdout, r.stdout
