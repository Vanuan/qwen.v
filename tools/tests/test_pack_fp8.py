"""FP8 (`F8_E4M3` + `weight_scale_inv`) reading and packing.

The synthetic checkpoint mirrors the real `Qwen/Qwen4-35B-A3B-FP8` layout:
unfused per-expert `gate/up/down_proj.weight` with 128x128 `weight_scale_inv`,
and an engram embedding stored FP8 with one BF16 `ngram_embedding.weight_scale`.
Packing the FP8 checkpoint must equal packing the dequantized f32 reference
byte for byte.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

import repack
import streader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pack import _build_tiny_checkpoint  # noqa: E402
from test_pack_hf import _write_shards  # noqa: E402

LUT = streader._f8_e4m3_lut()
POS = LUT[:0x7F]  # finite non-negative values; index == byte code


def _encode(x: np.ndarray) -> np.ndarray:
    a = np.abs(np.asarray(x, np.float32))
    idx = np.searchsorted(POS, a)
    idx = np.clip(idx, 1, len(POS) - 1)
    lo, hi = POS[idx - 1], POS[idx]
    code = np.where((hi - a) < (a - lo), idx, idx - 1).astype(np.uint8)
    return code | (np.signbit(a).astype(np.uint8) << 7)


def _quant_block(w: np.ndarray, bh: int = 128, bw: int = 128):
    rows, cols = w.shape
    sr, sc = -(-rows // bh), -(-cols // bw)
    scales = np.ones((sr, sc), np.float32)
    codes = np.zeros((rows, cols), np.uint8)
    for i in range(sr):
        for j in range(sc):
            blk = w[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            amax = float(np.abs(blk).max())
            if amax == 0.0:
                continue
            s = np.float32(amax / 448.0)
            scales[i, j] = s
            codes[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw] = _encode(blk / s)
    return codes, scales


def _deq(codes: np.ndarray, scales: np.ndarray, bh: int = 128, bw: int = 128) -> np.ndarray:
    rows, cols = codes.shape
    col = np.repeat(np.repeat(scales, bh, axis=0), bw, axis=1)[:rows, :cols]
    return LUT[codes] * col


def _build_tiny_fp8(root: Path, seed: int = 7):
    m = repack.model("tiny")
    tensors = _build_tiny_checkpoint(root, seed)
    dtypes: dict[str, str] = {}
    ref = dict(tensors)
    e, ff = m["n_experts"], m["d_ff"]

    for l in range(m["n_layers"]):
        gu, dn = repack.experts_names(l)
        gate_up = tensors.pop(gu)
        down = tensors.pop(dn)
        rgu = np.zeros_like(gate_up)
        rdn = np.zeros_like(down)
        for x in range(e):
            for kind, arr in (("gate", gate_up[x, :ff]), ("up", gate_up[x, ff:]),
                              ("down", down[x])):
                name = repack._expert_names(l, x)[kind]
                codes, scales = _quant_block(arr)
                tensors[name] = codes
                dtypes[name] = "F8_E4M3"
                tensors[name + "_scale_inv"] = scales
                dtypes[name + "_scale_inv"] = "F32"
                dec = _deq(codes, scales)
                if kind == "gate":
                    rgu[x, :ff] = dec
                elif kind == "up":
                    rgu[x, ff:] = dec
                else:
                    rdn[x] = dec
        ref[gu] = rgu
        ref[dn] = rdn

    # One per-tensor BF16 scale for the whole engram, like the real repo.
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    parts = [repack.engram_name(m["engram_layer"], p) for p in range(m["engram_parts"])]
    amax = max(float(np.abs(tensors[p]).max()) for p in parts)
    s = np.float32(amax / 448.0) if amax > 0 else np.float32(1.0)
    # The stored scale is BF16; encode with the value the reader will actually
    # reconstruct (an untruncated float32 scale would skew every row).
    s = np.float32((s.view(np.uint32) >> 16) << 16).view(np.float32)
    for p in parts:
        codes = _encode(tensors[p] / s)
        tensors[p] = codes
        dtypes[p] = "F8_E4M3"
        ref[p] = LUT[codes] * s
    tensors[prefix + ".weight_scale"] = np.array([s], np.float32)
    dtypes[prefix + ".weight_scale"] = "BF16"

    _write_shards(root, tensors, dtypes=dtypes)
    ref_root = root.parent / (root.name + "_ref")
    ref_root.mkdir(exist_ok=True)
    _write_shards(ref_root, ref)
    return tensors, ref


# --------------------------------------------------------------------------
# LUT and reader
# --------------------------------------------------------------------------

def test_f8_lut_matches_the_ocp_formula():
    assert LUT.shape == (256,)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 0x0F and m == 0x07:
            assert np.isnan(LUT[b]), b
        else:
            v = sign * (m * 2.0 ** -9) if e == 0 else sign * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
            assert LUT[b] == np.float32(v), (b, LUT[b], v)
    assert LUT[0x7E] == 448.0 and LUT[0x01] == 2.0 ** -9
    assert LUT[0x38] == 1.0 and LUT[0x3C] == 1.5
    assert np.signbit(LUT[0x80]) and not np.signbit(LUT[0x00])
    assert np.isnan(LUT[0x7F]) and np.isnan(LUT[0xFF])


def test_reader_applies_128x128_blocks(tmp_path):
    rng = np.random.default_rng(3)
    rows, cols = 300, 300
    scales = (rng.random((3, 3)).astype(np.float32) * 0.01 + 0.001)
    codes = rng.integers(0, 127, (rows, cols), dtype=np.uint8)
    p = tmp_path / "t.safetensors"
    streader.write_safetensors(p, {"w": codes, "w_scale_inv": scales},
                               dtypes={"w": "F8_E4M3"})
    want = LUT[codes] * np.repeat(np.repeat(scales, 128, 0), 128, 1)[:rows, :cols]
    with streader.SafetensorsReader(p) as r:
        assert np.array_equal(r.read_rows("w", 0, rows), want)
        assert np.array_equal(r.read_rows("w", 127, 3), want[127:130])


def test_reader_handles_per_tensor_bf16_engram_scale(tmp_path):
    base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    codes = np.random.default_rng(4).integers(0, 100, (10, 128), dtype=np.uint8)
    p = tmp_path / "t.safetensors"
    streader.write_safetensors(
        p, {base + ".shard_0.weight": codes, base + ".weight_scale": np.array([0.005126953125], np.float32)},
        dtypes={base + ".shard_0.weight": "F8_E4M3", base + ".weight_scale": "BF16"})
    with streader.SafetensorsReader(p) as r:
        got = r.read_rows(base + ".shard_0.weight", 0, 10)
        assert np.array_equal(got, LUT[codes] * np.float32(0.005126953125))


# --------------------------------------------------------------------------
# packing
# --------------------------------------------------------------------------

def test_check_checkpoint_accepts_the_fp8_layout(tmp_path):
    fp8 = tmp_path / "fp8"
    fp8.mkdir()
    _build_tiny_fp8(fp8)
    assert repack.check_checkpoint(fp8, "tiny") == []
    layout = repack.detect_expert_layout(
        __import__("json").loads((fp8 / "model.safetensors.index.json").read_text())["weight_map"])
    assert layout == "unfused"


@pytest.mark.parametrize("expert_quant", ["q4", "q3k"])
def test_pack_fp8_equals_packing_the_dequantized_reference(tmp_path, expert_quant):
    fp8 = tmp_path / "fp8"
    fp8.mkdir()
    _build_tiny_fp8(fp8)
    ref_ckpt = tmp_path / "fp8_ref"

    ref = tmp_path / "ref_out"
    repack.pack_checkpoint(ref, ref_ckpt, "tiny", expert_quant=expert_quant)
    out = tmp_path / "fp8_out"
    man = repack.pack_hf(str(fp8), out, "tiny", expert_quant=expert_quant,
                         shard_limit=None)
    assert repack.verify(out) == []
    assert man["expert_quant"] == expert_quant
    assert (out / "qwen4_core.q4e").read_bytes() == (ref / "qwen4_core.q4e").read_bytes()
    assert (out / "qwen4_engram.bin").read_bytes() == (ref / "qwen4_engram.bin").read_bytes()


def test_inspect_hf_reports_fp8_layout(tmp_path):
    fp8 = tmp_path / "fp8"
    fp8.mkdir()
    _build_tiny_fp8(fp8)
    r = repack.inspect_hf(str(fp8), tmp_path / "cache", "tiny")
    assert r["layout"] == "unfused"
    assert r["block_size"] == (128, 128)
    assert r["fp8_tensors"] > 0
    assert r["ple"]["tensor_dtype"] == "F8_E4M3"
    assert r["ple"]["scale_dtype"] == "BF16"
    assert r["ple"]["scale_shape"] == [1]
    assert not r["missing_scales"]
