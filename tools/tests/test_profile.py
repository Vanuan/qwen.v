"""The profile constants must equal what the real checkpoint actually contains.

This is the test that stops a VRAM boundary from drifting on a typo: it
re-derives every component from the safetensors inventory fetched from
huggingface.co/Qwen/Qwen4-35B-A3B and compares against repack.FULL_PARAMS.
"""

import json
import math

import pytest

import repack

INV = repack.REPO / "docs" / "qwen4_tensor_inventory.json"

pytestmark = pytest.mark.skipif(not INV.exists(), reason="tensor inventory not fetched")


def _params():
    inv = json.loads(INV.read_text())
    return {k: (math.prod(v["shape"]) if v["shape"] else 1) for k, v in inv.items()}


def _sum(params, pred):
    return sum(v for k, v in params.items() if pred(k))


def test_total_matches_hub():
    assert sum(_params().values()) == repack.HUB_TOTAL_PARAMS == 56_823_261_843


def test_engram_decomposes_exactly():
    p = _params()
    shards = [v for k, v in p.items() if "ngram_embedding" in k]
    assert len(shards) == 128
    per = repack.FULL["engram_rows_per_part"]
    assert per == 1_250_028
    assert sum(shards) == 128 * per * 128 == 20_480_458_752
    # the "160,003,584 vs 160,000,768" question: 128 x 1,250,028 is exact
    assert 128 * per == 160_003_584


def test_component_sums_match_profile():
    p = _params()
    mtp = lambda k: k.startswith("mtp.")
    txt = lambda k: not mtp(k) and not k.startswith("model.visual")
    got = {
        "engram": _sum(p, lambda k: "ngram_embedding" in k),
        "embed": _sum(p, lambda k: txt(k) and k.endswith("embed_tokens.weight")),
        "lm_head": _sum(p, lambda k: k == "lm_head.weight"),
        "experts": _sum(p, lambda k: txt(k) and ".experts." in k),
        "shared": _sum(p, lambda k: txt(k) and "shared_expert" in k),
        "routers": _sum(p, lambda k: txt(k) and k.endswith("mlp.gate.weight")),
        "hyper_connection": _sum(p, lambda k: txt(k) and
                                 ("hyper_connection" in k or "hc_norm" in k)),
        "gdn": _sum(p, lambda k: txt(k) and ".linear_attn." in k),
        "qsa": _sum(p, lambda k: txt(k) and (".self_attn." in k or
                                             (".attention." in k and "hyper" not in k))),
        "ple_aux": _sum(p, lambda k: txt(k) and ".ple." in k
                       and "ngram_embedding" not in k),
        "mtp": _sum(p, mtp),
        "vision": _sum(p, lambda k: k.startswith("model.visual")),
    }
    for name, want in repack.FULL_PARAMS.items():
        assert got[name] == want, f"{name}: profile {want:,} vs checkpoint {got[name]:,}"


def test_closure_is_exact():
    c = repack.closure()
    assert c["residual"] == 0
    assert c["total"] == repack.HUB_TOTAL_PARAMS
    assert c["ok"]


def test_geometry_matches_config():
    """Values read from config.json, not from the prose blueprint."""
    m = repack.FULL
    assert m["n_layers"] == 40 and m["n_blocks"] == 10
    assert m["qsa_hq"] == 16            # num_attention_heads (NOT 24)
    assert m["qsa_hkv"] == 2
    assert m["qsa_head_dim"] == 256
    assert m["qsa_rope_permille"] == 250
    assert m["gdn_hv"] == 32 and m["gdn_hk"] == 16 and m["gdn_head_dim"] == 128
    assert m["gdn_conv_k"] == 4
    assert m["hc_streams"] == 4 and m["hc_lowrank"] == 256
    assert m["state_dtype"] == "fp32"   # mamba_ssm_dtype
    assert m["engram_layer"] == 1       # ple_layer_ids = [2], zero-based
