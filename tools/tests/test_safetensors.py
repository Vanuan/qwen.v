"""safetensors reader: the only checkpoint format the repacker touches."""

import json
import struct

import numpy as np
import pytest

from streader import SafetensorsError, SafetensorsReader, write_safetensors


def test_roundtrip_f32_f16(tmp_path):
    p = tmp_path / "t.safetensors"
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.arange(6, dtype=np.float16)
    write_safetensors(p, {"a": a, "b": b})
    with SafetensorsReader(p) as r:
        assert r.names == ["a", "b"]
        assert r.info("a")["shape"] == (3, 4)
        assert np.array_equal(r.tensor("a"), a)
        assert np.array_equal(r.tensor("b"), b)


def test_bf16_widening(tmp_path):
    p = tmp_path / "bf.safetensors"
    # all exactly representable in BF16's 8-bit mantissa
    vals = np.array([1.0, -2.0, 0.5, 0.0, 1024.0], np.float32)
    bf = (vals.view(np.uint32) >> 16).astype("<u2")
    hdr = {"w": {"dtype": "BF16", "shape": [5], "data_offsets": [0, 10]}}
    blob = json.dumps(hdr, separators=(",", ":")).encode()
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(bf.tobytes())
    with SafetensorsReader(p) as r:
        assert r.info("w")["dtype"] == "BF16"
        assert np.array_equal(r.tensor("w"), vals)


def test_bf16_truncates_rather_than_promoting(tmp_path):
    """Whatever bits are on disk is what you get: no silent float32 round trip."""
    p = tmp_path / "bf2.safetensors"
    # 1234.5 needs 11 mantissa bits, so truncation to BF16 must be visible
    bf = (np.array([1234.5], np.float32).view(np.uint32) >> 16).astype("<u2")
    hdr = {"w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
    blob = json.dumps(hdr, separators=(",", ":")).encode()
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(bf.tobytes())
    with SafetensorsReader(p) as r:
        got = r.tensor("w")[0]
    assert got == np.float32(1232.0)
    assert got != np.float32(1234.5)


def test_missing_tensor(tmp_path):
    p = tmp_path / "t.safetensors"
    write_safetensors(p, {"a": np.zeros(4, np.float32)})
    with SafetensorsReader(p) as r:
        with pytest.raises(SafetensorsError):
            r.tensor("nope")


def test_rejects_short_file(tmp_path):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(b"\x01\x02")
    with pytest.raises(SafetensorsError):
        SafetensorsReader(p)


def test_rejects_bad_offset_span(tmp_path):
    p = tmp_path / "bad.safetensors"
    hdr = {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 4]}}
    blob = json.dumps(hdr).encode()
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(b"\0" * 16)
    with SafetensorsReader(p) as r:
        with pytest.raises(SafetensorsError):
            r.info("a")
