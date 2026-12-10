"""Layout planner and artifact writer/verifier (Gate 0.1)."""

import pytest

import repack

MiB = 1 << 20


def _sparse_ok(d) -> bool:
    """Does this filesystem actually support holes? Probe before trusting it."""
    p = d / "_sparse_probe"
    try:
        with open(p, "wb") as f:
            f.truncate(64 * MiB)
        return p.stat().st_blocks * 512 < MiB
    except OSError:
        return False
    finally:
        p.unlink(missing_ok=True)


def test_full_scale_sizes():
    d = repack.derive(repack.model("full"))
    assert d["expert_params"] == 3_145_728
    assert d["expert_bytes"] == 1_769_472
    assert d["expert_stride"] == 1_769_472          # already a 4 KiB multiple
    assert d["expert_bytes"] % 4096 == 0
    assert d["experts_len"] == 18_119_393_280
    assert d["engram_bytes_per_row"] == 72
    assert d["engram_rows"] == 160_003_584
    assert d["engram_bytes"] == 11_520_258_048
    assert d["dense_len"] == 962_699_264            # 918.1 MiB, mixed Q4/Q8/FP32
    assert d["shared_len"] == 70_828_032
    assert d["lmhead_len"] == 286_064_640
    assert d["embed_len"] == 286_064_640         # untied embed_tokens
    assert d["gdn_state_bytes"] == 62_914_560       # FP32, 30 x 32 x 128 x 128 x 4
    assert d["conv_state_bytes"] == 2_949_120
    assert d["ple_conv_bytes"] == 294_912          # 8192 ch x 9 taps x 4 B
    assert d["kv_bytes"] == 89_128_960              # 10 x 8192 x 1024 x 34/32
    assert d["indexer_k_bytes"] == 10_485_760      # 10 x 2048 groups x 128 x 4 B
    assert d["fixed_bytes"] == 1_518_919_680
    assert d["total_bytes"] == (
        4096 + 962_699_264 + 70_828_032 + 286_064_640 + 286_064_640 + 18_119_393_280
    )


def test_layout_contiguous_and_aligned():
    d = repack.derive(repack.model("full"))
    sec = repack.layout(d)
    prev = repack.ALIGN
    for name in repack.SECTION_NAMES:
        off, ln = sec[name]
        assert off == prev, f"{name} is not contiguous"
        assert off % repack.ALIGN == 0
        assert ln % repack.ALIGN == 0
        prev = off + ln
    assert prev == d["total_bytes"]


def test_budget_never_goes_negative():
    d = repack.derive(repack.model("full"))
    tight = repack.budget(d, 1344)
    assert tight["cache_mib"] < 0 and tight["slots"] == 0
    roomy = repack.budget(d, 1792)
    assert roomy["slots"] > 100, roomy


def test_indexer_cache_scales_with_context():
    """The indexer K-cache keeps one key per group, so it tracks ctx.

    Treating its 8k slice as a fixed 10 MiB constant under-allocates by 10 MiB
    at 16k and 30 MiB at 32k, which runs the KV append out of bounds into
    scratch.  Both KV and the indexer slice must be recomputed per tier.
    """
    m = repack.model("full")
    n_qsa = m["n_blocks"] * m["qsa_per_block"]
    per_ctx = n_qsa * m["indexer_head_dim"] * 4 // m["indexer_ratio"]
    for ctx in (4096, 8192, 16384, 32768):
        assert repack.idx_k_bytes_for(ctx, m) == ctx * per_ctx

    base = repack.fixed_at(8192, False)
    d32 = repack.fixed_at(32768, False) - base
    assert d32 == 3 * (repack.kv_bytes_for(8192, False, m)
                       + repack.idx_k_bytes_for(8192, m))

    # The 4k tier swaps Q8_0 KV for Q4_0; the indexer slice simply shrinks.
    f4 = repack.fixed_at(4096, True)
    assert f4 == (base
                  + repack.kv_bytes_for(4096, True, m)
                  - repack.kv_bytes_for(8192, False, m)
                  + repack.idx_k_bytes_for(4096, m)
                  - repack.idx_k_bytes_for(8192, m))


def test_ple_hash_metadata_matches_engram_rows():
    """The derived n-gram vocab must pad to the checkpoint's 160,003,584 rows."""
    m = repack.model("full")
    mults, offsets, sizes = repack.ple_metadata(m)
    assert len(mults) == 3
    assert len(offsets) == len(sizes) == 16
    assert offsets[0] == 0
    for i in range(15):
        assert offsets[i + 1] == offsets[i] + sizes[i]
    assert all(x % 2 == 1 for x in mults)
    total = sum(sizes)
    pad = (total + 511) // 512 * 512
    assert pad == m["engram_parts"] * m["engram_rows_per_part"]


def test_tiny_artifact_roundtrip(tmp_path):
    man = repack.write_artifact(tmp_path, "tiny")
    assert repack.verify(tmp_path) == []
    assert (tmp_path / "qwen4_core.q4e").stat().st_size == man["core_bytes"]
    assert (tmp_path / "qwen4_engram.bin").stat().st_size == 1024 * 18

    h = repack.read_header(tmp_path / "qwen4_core.q4e")
    assert h["magic"] == repack.HEADER_MAGIC
    assert h["n_layers"] == 4
    assert h["n_experts"] == 8
    assert h["expert_bytes"] == 3456              # 3*64*32 params
    assert h["expert_stride"] == 4096             # padded up
    assert h["engram_bpr"] == 18
    assert h["total_bytes"] == 274_432


def test_every_expert_is_page_aligned(tmp_path):
    repack.write_artifact(tmp_path, "tiny")
    h = repack.read_header(tmp_path / "qwen4_core.q4e")
    n = h["n_layers"] * h["n_experts"]
    for i in range(n):
        off = h["sec_experts_off"] + i * h["expert_stride"]
        assert off % 4096 == 0, f"expert {i} at {off}"
    assert h["sec_experts_off"] + n * h["expert_stride"] <= h["total_bytes"]


def test_header_corruption_is_detected(tmp_path):
    repack.write_artifact(tmp_path, "tiny")
    p = tmp_path / "qwen4_core.q4e"
    raw = bytearray(p.read_bytes())
    raw[20] ^= 0xFF                               # n_layers
    p.write_bytes(bytes(raw))
    problems = repack.verify(tmp_path)
    assert any("crc" in s for s in problems), problems


def test_verify_reports_missing_files(tmp_path):
    problems = repack.verify(tmp_path)
    assert any("qwen4_core.q4e" in s for s in problems)
    assert any("qwen4_engram.bin" in s for s in problems)


def test_sparse_full_scale_engram_matches_declared_size(tmp_path):
    """The headline Gate 0.1 number, produced by an actual file."""
    if not _sparse_ok(tmp_path):
        pytest.skip("filesystem does not support sparse files")
    repack.write_artifact(tmp_path, "full", sparse=True, no_core=True)
    p = tmp_path / "qwen4_engram.bin"
    assert p.stat().st_size == 11_520_258_048
    assert p.stat().st_blocks * 512 < MiB, "artifact was not actually sparse"
    p.unlink()


def test_refuses_large_non_sparse_write(tmp_path):
    with pytest.raises(SystemExit):
        repack.write_artifact(tmp_path, "full", sparse=False)


def test_sparse_full_core_header_is_readable(tmp_path):
    if not _sparse_ok(tmp_path):
        pytest.skip("filesystem does not support sparse files")
    repack.write_artifact(tmp_path, "full", sparse=True)
    h = repack.read_header(tmp_path / "qwen4_core.q4e")
    assert h["flags"] & repack.FLAG_SPARSE
    assert (tmp_path / "qwen4_core.q4e").stat().st_size == 19_725_053_952
    assert repack.verify(tmp_path) == []
    (tmp_path / "qwen4_core.q4e").unlink()
    (tmp_path / "qwen4_engram.bin").unlink()
