"""GPU SoA packing + real-checkpoint repacker (Option 2).

The kernels read a Q4_0 tensor as `[qs: n_out*nb*16 | d: n_out*nb*2]` with a
16-byte `LDG.128` from the nibble stream.  These tests build a tiny synthetic
safetensors checkpoint, run the same packer that will consume the 113 GB Qwen
checkpoint, and compare artifact bytes against independently quantised
references — including the `q_proj` de-interleave and the expert blob order.
"""

import numpy as np
import pytest

import q3kformat as q3
import q4format
import repack
import streader


def _build_tiny_checkpoint(root, seed: int = 42) -> dict[str, np.ndarray]:
    m = repack.model("tiny")
    rng = np.random.default_rng(seed)

    def mat(shape):
        return (rng.standard_normal(shape, dtype=np.float32) * 0.05).astype(np.float32)

    t: dict[str, np.ndarray] = {}
    for l, name, shape, _dt in repack.dense_specs(m):
        t[repack.checkpoint_name(l, name, m)] = mat(shape)
    for l in range(m["n_layers"]):
        for name, (shape, _dt) in repack.shared_specs(m).items():
            t[repack.shared_name(l, name)] = mat(shape)
    e, ff, dm = m["n_experts"], m["d_ff"], m["d_model"]
    for l in range(m["n_layers"]):
        gu, dn = repack.experts_names(l)
        t[gu] = mat((e, 2 * ff, dm))
        t[dn] = mat((e, dm, ff))
    t["lm_head.weight"] = mat((m["vocab"], dm))
    t["model.language_model.embed_tokens.weight"] = mat((m["vocab"], dm))
    for p in range(m["engram_parts"]):
        t[repack.engram_name(m["engram_layer"], p)] = mat(
            (m["engram_rows_per_part"], m["engram_dim"]))
    mults, offsets, sizes = repack.ple_metadata(m)
    base = f"model.language_model.layers.{m['engram_layer']}.ple.ple_embedding."
    t[base + "layer_multipliers"] = np.array(mults, np.int64)
    t[base + "ngram_heads_offsets"] = np.array(offsets, np.int64)
    t[base + "ngram_heads_vocab_sizes"] = np.array(sizes, np.int64)

    root.mkdir(parents=True, exist_ok=True)
    streader.write_safetensors(root / "model.safetensors", t)
    return t


def _read(out, off: int, nbytes: int) -> bytes:
    with open(out / "qwen4_core.q4e", "rb") as f:
        f.seek(off)
        return f.read(nbytes)


def _section(h: dict, name: str) -> int:
    return h[f"sec_{name}_off"]


# --------------------------------------------------------------------------
# SoA transform
# --------------------------------------------------------------------------

def test_soa_is_byte_count_neutral_and_roundtrips():
    rng = np.random.default_rng(7)
    rows = (rng.standard_normal((9, 128), dtype=np.float32) * 0.3).astype(np.float32)
    aos = q4format.quantize(rows.reshape(-1))
    soa = repack.aos_to_soa(aos, 9, 128)

    assert len(soa) == len(aos)
    assert np.array_equal(repack.soa_to_aos(soa, 9, 128), aos)
    assert np.array_equal(repack.pack_q4_soa(rows), soa)
    assert np.array_equal(q4format.dequantize(repack.soa_to_aos(soa, 9, 128)),
                          q4format.dequantize(aos))


def test_soa_nibble_and_scale_streams_match_kernel_indexing():
    """q4_dot32_soa indexes qs[row*nb*16 + b*16] and d[row*nb + b]."""
    rng = np.random.default_rng(11)
    n_out, n_in = 5, 64
    nb = n_in // 32
    rows = (rng.standard_normal((n_out, n_in), dtype=np.float32) * 0.2).astype(np.float32)
    soa = repack.pack_q4_soa(rows)
    nqs = n_out * nb * 16

    for row in range(n_out):
        for b in range(nb):
            qs16 = soa[row * nb * 16 + b * 16: row * nb * 16 + b * 16 + 16]
            d = soa[nqs + (row * nb + b) * 2: nqs + (row * nb + b) * 2 + 2]
            ref = q4format.quantize(
                rows[row, b * 32:(b + 1) * 32].astype(np.float32))
            assert np.array_equal(qs16, ref[2:])
            assert np.array_equal(d, ref[:2])


def test_gpu_q4_offsets_are_ldg128_aligned():
    for scale in ("full", "tiny"):
        m = repack.model(scale)
        assert repack.verify_soa_plan(m) == []
        offs, _ = repack.dense_layout(m)
        for l, name, _shape, dt in repack.dense_specs(m):
            if dt == "q4":
                assert offs[(l, name)] % repack.SOA_ALIGN == 0, (scale, l, name)
        sh = repack.shared_layout(m)
        for name, (_shape, dt) in repack.shared_specs(m).items():
            if dt == "q4":
                assert sh[name] % repack.SOA_ALIGN == 0, (scale, name)


def test_q8_0_encoder_roundtrip():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(128, dtype=np.float32) * 0.4).astype(np.float32)
    q = q4format.quantize_q8(x)
    assert len(q) == 4 * q4format.Q8_BLOCK_BYTES
    back = q4format.dequantize_q8(q)
    max_d = np.abs(x.reshape(-1, 32)).max(axis=1) / 127.0
    assert np.abs(back.reshape(-1, 32) - x.reshape(-1, 32)).max() <= max_d.max() * 1.001


# --------------------------------------------------------------------------
# end-to-end pack
# --------------------------------------------------------------------------

def test_pack_tiny_checkpoint_places_every_tensor(tmp_path):
    m = repack.model("tiny")
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    out = tmp_path / "out"

    man = repack.pack_checkpoint(out, ck, "tiny")
    assert repack.verify(out) == []
    assert man["source"].startswith("checkpoint:")
    assert man["core_bytes"] == repack.derive(m)["total_bytes"]

    h = repack.read_header(out / "qwen4_core.q4e")
    offs, _ = repack.dense_layout(m)

    # q_proj: SoA + de-interleaved [q | gate].
    l = 3
    n_out = m["qsa_hq"] * m["qsa_head_dim"] * 2
    n_in = m["d_model"]
    src = tensors[f"model.language_model.layers.{l}.self_attn.q_proj.weight"]
    want = src[repack.qproj_row_order(m)]
    off = _section(h, "dense") + offs[(l, "qsa_q")]
    got = _read(out, off, len(repack.pack_q4_soa(want)))
    assert got == repack.pack_q4_soa(want).tobytes()

    # A plain dense Q4 tensor is SoA too (hc_attn_down).
    want = tensors[repack.checkpoint_name(0, "hc_attn_down", m)]
    off = _section(h, "dense") + offs[(0, "hc_attn_down")]
    got = _read(out, off, len(repack.pack_q4_soa(want)))
    assert got == repack.pack_q4_soa(want).tobytes()

    # Router stays AoS Q8_0.
    want = tensors["model.language_model.layers.0.mlp.gate.weight"]
    off = _section(h, "dense") + offs[(0, "router")]
    got = _read(out, off, len(q4format.quantize_q8(want.reshape(-1))))
    assert got == q4format.quantize_q8(want.reshape(-1)).tobytes()

    # Shared expert layer 0 gate: SoA.
    sh = repack.shared_layout(m)
    want = tensors[repack.shared_name(0, "gate")]
    off = _section(h, "shared") + sh["gate"]
    assert _read(out, off, len(repack.pack_q4_soa(want))) == repack.pack_q4_soa(want).tobytes()

    # LM head: SoA.  embed_tokens: AoS.
    lm = tensors["lm_head.weight"]
    assert _read(out, _section(h, "lmhead"), len(repack.pack_q4_soa(lm))) == \
        repack.pack_q4_soa(lm).tobytes()
    emb = tensors["model.language_model.embed_tokens.weight"]
    assert _read(out, _section(h, "embed"), len(q4format.quantize(emb.reshape(-1)))) == \
        q4format.quantize(emb.reshape(-1)).tobytes()

    # Expert 0 of layer 0 is [gate | up | down] AoS in one stride.
    ff, dm = m["d_ff"], m["d_model"]
    gu_name, dn_name = repack.experts_names(0)
    gu0 = tensors[gu_name][0]
    dn0 = tensors[dn_name][0]
    base = _section(h, "experts")
    assert _read(out, base, len(q4format.quantize(gu0.reshape(-1)))) == \
        q4format.quantize(gu0.reshape(-1)).tobytes()
    dn_off = base + q4format.q4_bytes(2 * ff * dm)
    assert _read(out, dn_off, len(q4format.quantize(dn0.reshape(-1)))) == \
        q4format.quantize(dn0.reshape(-1)).tobytes()

    # Engram rows are concatenated shard by shard, AoS rows (tiny dim 32 -> 18 B).
    bpr = q4format.q4_bytes(m["engram_dim"])
    eng = tensors[repack.engram_name(m["engram_layer"], 0)][0]
    with open(out / "qwen4_engram.bin", "rb") as f:
        row = f.read(bpr)
    assert row == q4format.quantize(eng.astype(np.float32)).tobytes()


def test_check_checkpoint_reports_shape_mismatch(tmp_path):
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    tensors["lm_head.weight"] = tensors["lm_head.weight"][:, :16]
    streader.write_safetensors(ck / "model.safetensors", tensors)
    problems = repack.check_checkpoint(ck, "tiny")
    assert any("lm_head.weight" in p for p in problems), problems


def test_check_checkpoint_accepts_the_synthetic_checkpoint(tmp_path):
    ck = tmp_path / "ck"
    _build_tiny_checkpoint(ck)
    assert repack.check_checkpoint(ck, "tiny") == []


def test_check_checkpoint_rejects_tied_embeddings(tmp_path):
    ck = tmp_path / "ck"
    _build_tiny_checkpoint(ck)
    (ck / "config.json").write_text('{"tie_word_embeddings": true}')
    problems = repack.check_checkpoint(ck, "tiny")
    assert any("tie_word_embeddings" in p for p in problems), problems


def test_check_checkpoint_reads_rope_theta(tmp_path):
    ck = tmp_path / "ck"
    _build_tiny_checkpoint(ck)
    (ck / "config.json").write_text('{"rope_theta": 5000000.0, "tie_word_embeddings": false}')
    assert repack.check_checkpoint(ck, "tiny") == []
    assert repack.config_info(ck)["rope_theta"] == 5_000_000.0


def test_pack_tiny_q3k_experts(tmp_path):
    """`--expert-quant q3k` shrinks the section and writes Q3_K blocks."""
    m = repack.model("tiny")
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    out = tmp_path / "out"
    man = repack.pack_checkpoint(out, ck, "tiny", expert_quant="q3k")
    assert man["expert_quant"] == "q3k"
    assert repack.verify(out) == []

    h = repack.read_header(out / "qwen4_core.q4e")
    expert_params = m["params"]["experts"] // (m["n_layers"] * m["n_experts"])
    assert h["expert_bytes"] == q3.q3k_bytes(expert_params)
    assert h["expert_stride"] == repack.align_up(h["expert_bytes"])
    assert h["sec_experts_len"] == m["n_layers"] * m["n_experts"] * h["expert_stride"]

    gu_name, dn_name = repack.experts_names(0)
    gu0 = tensors[gu_name][0]
    dn0 = tensors[dn_name][0]
    base = _section(h, "experts")
    want_gu = q3.quantize(gu0.reshape(-1))
    assert _read(out, base, len(want_gu)) == want_gu.tobytes()
    want_dn = q3.quantize(dn0.reshape(-1))
    dn_off = base + len(want_gu)
    assert _read(out, dn_off, len(want_dn)) == want_dn.tobytes()
    assert len(want_gu) + len(want_dn) == h["expert_bytes"]


def test_full_scale_q3k_sizes():
    m = repack.model("full")
    m["expert_quant"] = "q3k"
    d = repack.derive(m)
    assert d["expert_bytes"] == 1_351_680
    assert d["experts_len"] == 13_841_203_200
    assert d["total_bytes"] == 15_446_863_872
    # experts live in host RAM, so the VRAM ladder is unchanged
    assert repack.fixed_at(8192, False) == d["fixed_bytes"]


def test_rope_theta_roundtrips_through_the_header(tmp_path):
    ck = tmp_path / "ck"
    _build_tiny_checkpoint(ck)
    (ck / "config.json").write_text(
        '{"rope_theta": 5000000.0, "tie_word_embeddings": false}')
    out = tmp_path / "out"
    man = repack.pack_checkpoint(out, ck, "tiny")
    assert man["rope_theta"] == 5_000_000.0
    h = repack.read_header(out / "qwen4_core.q4e")
    bits = h["rope_theta_bits"]
    theta = np.frombuffer(np.uint32(bits).tobytes(), dtype="<f4")[0]
    assert float(theta) == np.float32(5_000_000.0)


def test_pack_rejects_missing_tensor(tmp_path):
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    tensors.pop("lm_head.weight")
    streader.write_safetensors(ck / "model.safetensors", tensors)
    with pytest.raises(repack.FormatError, match="missing"):
        repack.pack_checkpoint(tmp_path / "out", ck, "tiny")
    assert not (tmp_path / "out" / "qwen4_core.q4e").exists()


def test_pack_rejects_wrong_ple_metadata(tmp_path):
    m = repack.model("tiny")
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    base = f"model.language_model.layers.{m['engram_layer']}.ple.ple_embedding."
    nheads = len(repack.ple_metadata(m)[1])
    tensors[base + "ngram_heads_offsets"] = np.zeros(nheads, np.int64)
    streader.write_safetensors(ck / "model.safetensors", tensors)
    with pytest.raises(repack.FormatError, match="PLE metadata"):
        repack.pack_checkpoint(tmp_path / "out", ck, "tiny")


def test_materialised_synthetic_artifact_matches_the_packer_layout(tmp_path):
    """write_artifact() must emit the same bytes the real packer would."""
    m = repack.model("tiny")
    syn = tmp_path / "syn"
    man = repack.write_artifact(syn, "tiny", seed=5)
    assert man["soa_sections"] == ["dense", "shared", "lmhead"]
    assert repack.verify(syn) == []

    h = repack.read_header(syn / "qwen4_core.q4e")
    lm_len = q4format.q4_bytes(m["vocab"] * m["d_model"])
    blob = _read(syn, _section(h, "lmhead"), lm_len)
    # Synthetic weights are |N(0, 0.05)|, so a correctly decoded SoA tensor is
    # tiny.  Decoding the same bytes as AoS reinterprets nibble bytes as fp16
    # scales and produces garbage (or inf), which is the failure this catches.
    soa = np.frombuffer(blob, dtype=np.uint8)
    dec = q4format.dequantize(repack.soa_to_aos(soa, m["vocab"], m["d_model"]))
    assert np.isfinite(dec).all()
    assert np.abs(dec).max() < 1.0
