"""Generated constant headers must be correct, deterministic and compilable."""

import shutil
import subprocess

import pytest

import repack

V_BIN = repack.REPO / ".toolchain" / "v" / "v" / "v"
NVCC = shutil.which("nvcc")


def test_emit_consts_contents(tmp_path):
    vp, cp = repack.emit_consts(tmp_path)
    v = vp.read_text()
    c = cp.read_text()

    assert "module main" in v
    for line in (
        "const n_layers = 40",
        "const d_model = 2048",
        "const vocab = 248320",
        "const n_experts = 256",
        "const top_k = 8",
        "const d_ff = 512",
        "const gdn_hv = 32",
        "const gdn_hk = 16",
        "const gdn_head_dim = 128",
        "const gdn_conv_k = 4",
        "const qsa_hq = 16",
        "const qsa_hkv = 2",
        "const qsa_head_dim = 256",
        "const qsa_rope_permille = 250",
        "const indexer_heads = 4",
        "const indexer_budget = 2048",
        "const hc_streams = 4",
        "const hc_lowrank = 256",
        "const max_ctx = 8192",
        "const expert_bytes = 1769472",
        "const expert_stride = 1769472",
        "const gdn_state_bytes = 62914560",
        "const conv_state_bytes = 2949120",
        "const kv_bytes = 89128960",
        "const indexer_k_bytes = 10485760",
        "const engram_rows = 160003584",
        "const engram_bpr = 72",
        "const engram_bytes = i64(11520258048)",
    ):
        assert line in v, line

    assert "#pragma once" in c
    assert "#define QWEN4_N_LAYERS 40u" in c
    assert "#define QWEN4_EXPERT_STRIDE 1769472u" in c
    assert "#define QWEN4_QSA_HEAD_DIM 256u" in c
    assert "static_assert" in c
    assert "#include" not in c


def test_emit_consts_is_deterministic(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    repack.emit_consts(a)
    repack.emit_consts(b)
    assert (a / "src/consts.v").read_bytes() == (b / "src/consts.v").read_bytes()
    assert (a / "csrc/qwen4_dims.cuh").read_bytes() == (
        b / "csrc/qwen4_dims.cuh"
    ).read_bytes()


def _vlit(n: int) -> str:
    # V's int is 32-bit; wider constants are emitted as i64(...)
    return f"i64({n})" if n > 2_147_483_647 else str(n)


def test_consts_match_derived_model(tmp_path):
    d = repack.derive(repack.model("full"))
    vp, _ = repack.emit_consts(tmp_path)
    v = vp.read_text()
    assert f"const dense_bytes = {_vlit(d['dense_len'])}" in v
    assert f"const core_bytes = {_vlit(d['total_bytes'])}" in v
    assert f"const experts_bytes = {_vlit(d['experts_len'])}" in v
    assert f"const fixed_bytes = {_vlit(int(d['fixed_bytes']))}" in v


@pytest.mark.skipif(not V_BIN.exists(), reason="V toolchain not installed")
def test_generated_v_passes_syntax_check(tmp_path):
    vp, _ = repack.emit_consts(tmp_path)
    r = subprocess.run([str(V_BIN), "-check-syntax", str(vp)],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, (r.stdout + r.stderr)


@pytest.mark.skipif(NVCC is None, reason="nvcc not installed")
def test_generated_cuh_compiles_for_sm61(tmp_path):
    _, cp = repack.emit_consts(tmp_path)
    probe = tmp_path / "probe.cu"
    probe.write_text(
        '#include "qwen4_dims.cuh"\n'
        'extern "C" __global__ void probe(int *o) {\n'
        "  *o = (int)QWEN4_N_LAYERS + (int)QWEN4_EXPERT_STRIDE\n"
        "      + (int)QWEN4_QSA_HQ * (int)QWEN4_QSA_HEAD_DIM;\n"
        "}\n"
    )
    r = subprocess.run(
        [NVCC, "-std=c++17", "-c", "-arch=sm_61",
         f"-I{cp.parent}", "-o", str(tmp_path / "probe.o"), str(probe)],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, (r.stdout + r.stderr)
