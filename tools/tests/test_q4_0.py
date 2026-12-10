"""Q4_0 codec: geometry, packing order, error bound, idempotence."""

import numpy as np
import pytest

import q4format as q4


def test_block_geometry():
    assert q4.BLOCK == 32
    assert q4.BLOCK_BYTES == 18


def test_expert_bytes_match_spec():
    # 3 * 2048 * 512 params, exactly 432 pages of 4 KiB
    n = 3 * 2048 * 512
    assert n == 3_145_728
    assert q4.q4_bytes(n) == 1_769_472
    assert q4.q4_bytes(n) % 4096 == 0


def test_engram_row_is_72_bytes():
    assert q4.q4_bytes(128) == 72


def test_q8_block_is_34_bytes():
    assert q4.q8_bytes(32) == 34


def test_rejects_partial_block():
    with pytest.raises(ValueError):
        q4.q4_bytes(33)
    with pytest.raises(ValueError):
        q4.quantize(np.zeros(31, np.float32))


def test_scale_and_nibble_order():
    # element 0 set -> block scale -0.125, code 0 in the low nibble of qs[0]
    x = np.zeros(64, np.float32)
    x[0] = 1.0
    q = q4.quantize(x)
    assert np.frombuffer(q[:2].tobytes(), dtype="<f2")[0] == np.float16(-0.125)
    assert q[2] & 0x0F == 0
    assert q[3] & 0x0F == 8          # untouched elements decode to zero
    assert q[17] & 0x0F == 8         # second block untouched

    # element 16 lives in the *high* nibble of qs[0]
    x2 = np.zeros(64, np.float32)
    x2[16] = 1.0
    q2 = q4.quantize(x2)
    assert (q2[2] >> 4) == 0
    assert (q2[2] & 0x0F) == 8


def test_zero_block_roundtrips():
    q = q4.quantize(np.zeros(64, np.float32))
    assert np.all(q4.dequantize(q) == 0.0)


def test_all_sixteen_codes_are_exact():
    d = np.float32(-0.125)
    vals = np.array([d * k for k in range(-8, 8)], np.float32)
    x = np.tile(vals, 2)             # exactly 32 elements, max |x| == 1.0
    dq = q4.dequantize(q4.quantize(x))
    assert np.allclose(dq, x, atol=1e-7)


def test_error_within_bound():
    rng = np.random.default_rng(1)
    for n in (32, 256, 2048):
        x = rng.standard_normal(n).astype(np.float32)
        dq = q4.dequantize(q4.quantize(x))
        err = float(np.abs(x - dq).max())
        assert err <= q4.max_abs_error_bound(x) * 1.0001 + 1e-6


def test_cosine_quality():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2048).astype(np.float32)
    dq = q4.dequantize(q4.quantize(x))
    cos = float(x @ dq / (np.linalg.norm(x) * np.linalg.norm(dq)))
    assert cos >= 0.995, cos


def test_idempotent():
    """Re-quantising decoded output must reproduce the same bytes.

    This is the invariant that makes the format safe to ship: a fixed-point
    codec that drifts on re-encode cannot be loaded twice.
    """
    rng = np.random.default_rng(2)
    for n in (32, 2048):
        x = rng.standard_normal(n).astype(np.float32)
        q = q4.quantize(x)
        q2 = q4.quantize(q4.dequantize(q))
        assert np.array_equal(q, q2)


def test_deterministic():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(512).astype(np.float32)
    assert np.array_equal(q4.quantize(x), q4.quantize(x))
