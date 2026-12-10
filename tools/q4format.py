"""Canonical Q4_0 codec: 18-byte blocks, byte-compatible with ggml's block_q4_0.

Layout per 32 weights:
    offset 0  : float16 scale `d` (little endian)
    offset 2  : uint8 qs[16]

Packing (identical to ggml): element j lives in the low nibble of qs[j],
element j+16 in the high nibble. Dequantised value is (nibble - 8) * d.

Encoder note: the scale is rounded to float16 *before* the codes are
computed, so encode(dequant(encode(x))) == encode(x) exactly. That is the
only deliberate deviation from ggml's encoder (which quantises with the
float32 scale); the *decoder* is bit-identical, so existing Q4_0 shards
read correctly.
"""

from __future__ import annotations

import numpy as np

BLOCK = 32
BLOCK_BYTES = 18

__all__ = [
    "BLOCK",
    "BLOCK_BYTES",
    "q4_bytes",
    "q8_bytes",
    "quantize",
    "dequantize",
    "quantize_q8",
    "dequantize_q8",
    "max_abs_error_bound",
]


def q4_bytes(nparams: int) -> int:
    """Bytes needed to store `nparams` weights as Q4_0."""
    if nparams % BLOCK:
        raise ValueError(f"Q4_0 needs a multiple of {BLOCK} params, got {nparams}")
    return nparams // BLOCK * BLOCK_BYTES


def q8_bytes(nparams: int) -> int:
    """Bytes needed to store `nparams` weights as Q8_0 (34-byte blocks)."""
    if nparams % BLOCK:
        raise ValueError(f"Q8_0 needs a multiple of {BLOCK} params, got {nparams}")
    return nparams // BLOCK * 34


def quantize(x: np.ndarray) -> np.ndarray:
    """Quantise a 1-D float array to raw Q4_0 bytes."""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if x.size % BLOCK:
        raise ValueError(f"input size {x.size} is not a multiple of {BLOCK}")
    n = x.size // BLOCK
    xb = x.reshape(n, BLOCK)

    # signed element with the largest magnitude, per block (ggml semantics)
    idx = np.abs(xb).argmax(axis=1)
    mx = xb[np.arange(n), idx]
    d16 = (mx / np.float32(-8.0)).astype(np.float16)
    d = d16.astype(np.float32)

    safe = np.where(d != 0.0, d, np.float32(1.0))
    idv = np.where(d != 0.0, np.float32(1.0) / safe, np.float32(0.0))

    codes = np.trunc(xb * idv[:, None] + np.float32(8.5)).astype(np.int32)
    np.clip(codes, 0, 15, out=codes)

    out = np.empty((n, BLOCK_BYTES), dtype=np.uint8)
    bits = d16.view(np.uint16).astype(np.uint16)
    out[:, 0] = (bits & 0xFF).astype(np.uint8)
    out[:, 1] = (bits >> 8).astype(np.uint8)
    out[:, 2:] = (codes[:, :16] | (codes[:, 16:] << 4)).astype(np.uint8)
    return out.reshape(-1)


def dequantize(q: np.ndarray) -> np.ndarray:
    """Decode raw Q4_0 bytes back to float32."""
    q = np.ascontiguousarray(q, dtype=np.uint8).reshape(-1)
    if q.size % BLOCK_BYTES:
        raise ValueError(f"byte count {q.size} is not a multiple of {BLOCK_BYTES}")
    n = q.size // BLOCK_BYTES
    b = q.reshape(n, BLOCK_BYTES)

    bits = b[:, 0].astype(np.uint16) | (b[:, 1].astype(np.uint16) << 8)
    d = bits.view(np.float16).astype(np.float32)

    qs = b[:, 2:]
    lo = (qs & 0x0F).astype(np.int8) - np.int8(8)
    hi = (qs >> 4).astype(np.int8) - np.int8(8)

    out = np.empty((n, BLOCK), dtype=np.float32)
    out[:, :16] = lo.astype(np.float32) * d[:, None]
    out[:, 16:] = hi.astype(np.float32) * d[:, None]
    return out.reshape(-1)


Q8_BLOCK_BYTES = 34


def quantize_q8(x: np.ndarray) -> np.ndarray:
    """Quantise a 1-D float array to raw Q8_0 bytes (ggml block_q8_0).

    The router is the only Q8_0 *weight* tensor.  As with :func:`quantize` the
    scale is rounded to float16 before the codes are derived, so
    ``encode(dequant(encode(x))) == encode(x)`` exactly.
    """
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if x.size % BLOCK:
        raise ValueError(f"input size {x.size} is not a multiple of {BLOCK}")
    n = x.size // BLOCK
    xb = x.reshape(n, BLOCK)

    mx = np.abs(xb).max(axis=1).astype(np.float32)
    d16 = (mx / np.float32(127.0)).astype(np.float16)
    d = d16.astype(np.float32)
    safe = np.where(d != 0.0, d, np.float32(1.0))
    inv = np.where(d != 0.0, np.float32(1.0) / safe, np.float32(0.0))

    codes = np.rint(xb * inv[:, None]).astype(np.int32)
    np.clip(codes, -128, 127, out=codes)

    out = np.empty((n, Q8_BLOCK_BYTES), dtype=np.uint8)
    bits = d16.view(np.uint16).astype(np.uint16)
    out[:, 0] = (bits & 0xFF).astype(np.uint8)
    out[:, 1] = (bits >> 8).astype(np.uint8)
    out[:, 2:] = codes.astype(np.int8).view(np.uint8)
    return out.reshape(-1)


def dequantize_q8(q: np.ndarray) -> np.ndarray:
    """Decode raw Q8_0 bytes back to float32."""
    q = np.ascontiguousarray(q, dtype=np.uint8).reshape(-1)
    if q.size % Q8_BLOCK_BYTES:
        raise ValueError(f"byte count {q.size} is not a multiple of {Q8_BLOCK_BYTES}")
    n = q.size // Q8_BLOCK_BYTES
    b = q.reshape(n, Q8_BLOCK_BYTES)
    bits = b[:, 0].astype(np.uint16) | (b[:, 1].astype(np.uint16) << 8)
    d = bits.view(np.float16).astype(np.float32)
    codes = b[:, 2:].view(np.int8).astype(np.float32)
    return (codes * d[:, None]).reshape(-1)


def max_abs_error_bound(x: np.ndarray) -> float:
    """Worst-case reconstruction error for `x`, i.e. max |d| over its blocks.

    Q4_0 covers [-8, 7] * d, which is asymmetric: the side opposite the
    block's largest-magnitude element loses one step, so the true bound is
    |d|, not |d|/2.
    """
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    n = x.size // BLOCK
    if not n:
        return 0.0
    xb = x.reshape(n, BLOCK)
    idx = np.abs(xb).argmax(axis=1)
    mx = xb[np.arange(n), idx]
    d = (mx / np.float32(-8.0)).astype(np.float16).astype(np.float32)
    return float(np.abs(d).max())
