"""Q3_K codec: bit-identical to ggml's decoder, and a usable encoder.

The important gate is `test_gguf_decoder_matches`: it feeds random *raw* blocks
(not our encoder's output) to both our decoder and `gguf.quants.dequantize`,
so a layout misunderstanding cannot hide behind a self-consistent reference.
`gguf` is optional; install it with `pip install --target build/pydeps gguf`.
"""

import sys

import numpy as np
import pytest

import q3kformat as q3

REPO = __import__("repack").REPO
for _p in (REPO / "build" / "pydeps",):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:  # pragma: no cover - optional dep
    from gguf.constants import GGMLQuantizationType as GGMLType
    from gguf.quants import dequantize as gguf_dequantize
    HAVE_GGUF = True
except Exception:  # noqa: BLE001
    HAVE_GGUF = False


def _random_blocks(rng, nb):
    raw = rng.integers(0, 256, size=nb * 110, dtype=np.uint8).reshape(nb, 110)
    # fp16 0.5 so the decoded magnitudes stay readable
    raw[:, 108] = 0x00
    raw[:, 109] = 0x38
    return raw.reshape(-1)


@pytest.mark.skipif(not HAVE_GGUF, reason="gguf not installed (pip install --target build/pydeps gguf)")
def test_gguf_decoder_matches():
    rng = np.random.default_rng(0)
    for _ in range(8):
        raw = _random_blocks(rng, 4)
        ours = q3.dequantize(raw)
        theirs = gguf_dequantize(np.ascontiguousarray(raw), GGMLType.Q3_K).astype(np.float32)
        assert np.array_equal(ours, theirs)


def test_scales_pack_roundtrip():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 64, size=(6, 16), dtype=np.uint8)
    packed = q3.pack_scales(s)
    assert packed.shape == (6, 12)
    assert np.array_equal(q3.unpack_scales(packed) + 32, s.astype(np.int16))


def test_encoder_roundtrip_and_sizes():
    rng = np.random.default_rng(2)
    x = (rng.standard_normal(256 * 6) * 0.2).astype(np.float32)
    blob = q3.quantize(x)
    assert len(blob) == q3.q3k_bytes(x.size) == 6 * 110
    dec = q3.dequantize(blob)
    cos = float(dec @ x / (np.linalg.norm(dec) * np.linalg.norm(x)))
    assert cos > 0.95
    # worst-case error is one sub-block step: the sub-block's |max| / 4
    bound = np.abs(x.reshape(-1, 16)).max(axis=1) / 4.0
    assert np.abs(dec - x).max() <= bound.max() * 1.1

    if HAVE_GGUF:
        theirs = gguf_dequantize(blob, GGMLType.Q3_K).astype(np.float32)
        assert np.array_equal(dec, theirs)


def test_q3k_bytes_rejects_partial_blocks():
    assert q3.q3k_bytes(2048 * 512 * 3) == 1_351_680
    with pytest.raises(ValueError):
        q3.q3k_bytes(100)
