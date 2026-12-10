import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

# test_gguf / test_q3k need the vendored `gguf` package; expose it so a plain
# `python3 -m pytest tools/tests` (make gate0) exercises them instead of
# silently module-skipping.
_DEPS = TOOLS.parent / "build" / "pydeps"
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))

import repack  # noqa: E402

REPO = repack.REPO
SRC = REPO / "src"
CSRC = REPO / "csrc"
V = REPO / ".toolchain" / "v" / "v" / "v"
NVCC = shutil.which("nvcc")


@pytest.fixture(scope="session")
def vbin(tmp_path_factory):
    """Build src/ once, in a temp dir, for every gate that needs the real binary.

    `$embed_file` resolves against the copied directory, so the cubin/PTX are
    regenerated there and the repo stays clean.
    """
    if NVCC is None or not V.exists():
        pytest.skip("needs nvcc and the V toolchain")
    d = tmp_path_factory.mktemp("vbin")
    for f in SRC.glob("*.v"):
        shutil.copy(f, d / f.name)
    for f in SRC.glob("*.h"):
        shutil.copy(f, d / f.name)

    # The routed-expert C object must sit next to the copied sources so the
    # generated `#flag @VMODROOT/avx2_moe.o` resolves to it.
    GCC = shutil.which("gcc")
    assert GCC is not None, "gcc is required for the AVX2 MoE object"
    r = subprocess.run(
        [GCC, "-O3", "-mavx2", "-mfma", "-mf16c", "-pthread", "-std=c11",
         f"-I{CSRC}", "-c", "-o", str(d / "avx2_moe.o"), str(CSRC / "avx2_moe.c")],
        capture_output=True, text=True, timeout=600,
    )
    assert r.returncode == 0, (r.stdout + r.stderr)

    for mode, name in (("--cubin", "qwen4_sm61.cubin"), ("--ptx", "qwen4_sm61.ptx")):
        r = subprocess.run(
            [NVCC, mode, "-O3", "-arch=sm_61", f"-I{CSRC}", "-o", str(d / name),
             str(CSRC / "kernels_all.cu")],
            capture_output=True, text=True, timeout=900,
        )
        assert r.returncode == 0, (r.stdout + r.stderr)

    out = d / "qwen4_gp107"
    r = subprocess.run(
        [str(V), "-prod", "-gc", "none", "-cc", "gcc", "-o", str(out), str(d)],
        capture_output=True, text=True, timeout=900,
    )
    assert r.returncode == 0, (r.stdout + r.stderr)
    return out
