"""Kernel compile gate: 0 spills, register budget, shared-memory budget.

Compile-verified only. There is no GP107 in this sandbox, so nothing here claims
the kernels are *correct* — that needs a device and the oracle dumps.
"""

import re
import shutil
import subprocess

import pytest

import repack

NVCC = shutil.which("nvcc")
SRC = repack.REPO / "csrc" / "kernels_all.cu"
INC = repack.REPO / "csrc"

KERNELS = (
    "qwen4_gemv_q4_0", "qwen4_hc_down", "qwen4_hc_up",
    "qwen4_hc_reduce", "qwen4_hc_inject", "qwen4_hc_post",
    "qwen4_router_score", "qwen4_router_top8", "qwen4_gdn_step", "qwen4_conv_step",
    "qwen4_gdn_l2norm", "qwen4_gdn_gates",
    "qwen4_qsa_index", "qwen4_qsa_append_kv", "qwen4_qsa_indexer_append",
    "qwen4_head_norm_rope_f32", "qwen4_qsa_attend_q8", "qwen4_qsa_attend_q4",
    "qwen4_qsa_reduce_gate",
    "qwen4_quant_q8_1", "qwen4_rmsnorm_f32", "qwen4_rmsnorm_grouped_f32",
    "qwen4_ple_gate", "qwen4_ple_conv",
    "qwen4_shared_expert_gate", "qwen4_add_residual",
    "qwen4_swiglu_f32", "qwen4_argmax_f32",
    "qwen4_gemm_q4_0_soa", "qwen4_quant_q8k_batch", "qwen4_gemm_q3k",
    "qwen4_swiglu_quant_q8k", "qwen4_gdn_step_batch",
    "qwen4_quant_q8_1_batch", "qwen4_shared_expert_gate_batch",
    "qwen4_quant_q8k_from_pkt",
    "qwen4_zero_f32",
    "qwen4_gemv_gguf_q8_0", "qwen4_gemv_gguf_q4_k", "qwen4_gemv_gguf_q5_k",
    "qwen4_gemv_gguf_q6_k", "qwen4_gemv_gguf_iq4_xs", "qwen4_gemv_gguf_f32",
    "qwen4_gemv_gguf_bf16", "qwen4_qsa_deinterleave_qg",
)

pytestmark = pytest.mark.skipif(NVCC is None, reason="nvcc not installed")


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    d = tmp_path_factory.mktemp("cuda")
    cub = d / "qwen4_sm61.cubin"
    r = subprocess.run(
        [NVCC, "--cubin", "-O3", "-arch=sm_61", f"-I{INC}",
         "-Xptxas", "-O3,-v", "-o", str(cub), str(SRC)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900,
    )
    assert r.returncode == 0, r.stdout
    return cub, r.stdout


def _per_kernel(log: str) -> dict:
    """Split ptxas output into per-kernel blocks.

    A single regex with a lazy `.*?` silently attributes a no-smem kernel's
    numbers to the next kernel's smem line, so parse block by block.
    """
    out = {}
    for blk in re.split(r"(?=Compiling entry function )", log):
        m = re.match(r"Compiling entry function '(\w+)'", blk)
        if not m:
            continue
        regs = re.search(r"Used (\d+) registers", blk)
        smem = re.search(r"Used \d+ registers, (\d+) bytes smem", blk)
        spill = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, "
                          r"(\d+) bytes spill loads", blk)
        out[m.group(1)] = {
            "regs": int(regs.group(1)) if regs else 0,
            "smem": int(smem.group(1)) if smem else 0,
            "stack": int(spill.group(1)) if spill else 0,
            "spill_st": int(spill.group(2)) if spill else 0,
            "spill_ld": int(spill.group(3)) if spill else 0,
        }
    return out


def test_all_kernels_reported(build):
    _, log = build
    info = _per_kernel(log)
    assert set(KERNELS) <= set(info), sorted(set(KERNELS) - set(info))


def test_no_register_spills(build):
    _, log = build
    info = _per_kernel(log)
    bad = {k: v for k, v in info.items() if v["spill_st"] or v["spill_ld"]}
    assert not bad, bad
    # a non-empty stack frame is also disqualifying for a decode-path kernel
    assert all(v["stack"] == 0 for v in info.values()), info


def test_register_budget(build):
    _, log = build
    info = _per_kernel(log)
    # 96 is the general decode-path budget. gdn_step is bound by
    # __launch_bounds__(256, 2), whose hard ceiling is 128 regs; it needs the
    # headroom to stay at 0 spills (3 blocks/SM spills 4 bytes). gdn_step_batch
    # holds 16 v-rows of state across a token chunk in registers (64 regs of
    # float4) so S is read/written once per chunk; it hits the same 128 ceiling
    # at 0 spills.
    big = {"qwen4_gdn_step", "qwen4_gdn_step_batch"}
    over = {k: v["regs"] for k, v in info.items()
            if v["regs"] > (128 if k in big else 96)}
    assert not over, over


def test_shared_memory_budget(build):
    """Every kernel fits 24 KiB/block; the 8:1 GQA tile is k+v = 2 KiB."""
    _, log = build
    info = _per_kernel(log)
    over = {k: v["smem"] for k, v in info.items() if v["smem"] > 24 * 1024}
    assert not over, over
    assert info["qwen4_qsa_attend_q8"]["smem"] == 2048
    assert info["qwen4_qsa_attend_q4"]["smem"] == 2048
    # The Q4 nibble-unpack costs a couple of extra registers over Q8, so the two
    # specialisations are not bit-identical at the ptxas level.  Gate each one
    # against a tight decode-path budget instead of asserting they are equal.
    for k in ("qwen4_qsa_attend_q8", "qwen4_qsa_attend_q4"):
        assert info[k]["regs"] <= 48, (k, info[k]["regs"])


def test_entry_points_exported(build):
    cub, _ = build
    dump = shutil.which("cuobjdump")
    if dump is None:
        pytest.skip("cuobjdump not available")
    r = subprocess.run([dump, "-symbols", str(cub)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    for k in KERNELS:
        assert k in r.stdout, f"{k} missing from cubin symbols"


def test_no_host_launch_stubs(build):
    """--cubin must discard host code, so nothing references cudaLaunchKernel."""
    cub, _ = build
    dump = shutil.which("cuobjdump")
    if dump is None:
        pytest.skip("cuobjdump not available")
    r = subprocess.run([dump, "-symbols", str(cub)],
                       capture_output=True, text=True, timeout=300)
    assert "cudaLaunchKernel" not in r.stdout


def test_ptx_fallback_emits_dp4a(tmp_path):
    ptx = tmp_path / "qwen4_sm61.ptx"
    r = subprocess.run(
        [NVCC, "--ptx", "-O3", "-arch=sm_61", f"-I{INC}", "-o", str(ptx), str(SRC)],
        capture_output=True, text=True, timeout=900,
    )
    assert r.returncode == 0, (r.stdout + r.stderr)
    text = ptx.read_text()
    assert "dp4a.s32.s32" in text
    for k in KERNELS:
        assert k in text, f"{k} missing from PTX"
