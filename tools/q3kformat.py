"""Q3_K codec: 110-byte super-blocks of 256 weights, ggml-compatible.

Layout per super-block (``QK_K = 256``)::

    offset  0 : uint8 hmask[32]   high bit of each 3-bit quant (256 bits)
    offset 32 : uint8 qs[64]      low 2 bits, 4 weights per byte (bit-sliced)
    offset 96 : uint8 scales[12]  16 x 6-bit sub-block scales (offset +32)
    offset 108: float16 d         super-block scale

A weight is ``(u - 4) * d * (scale - 32)`` with ``u = low2 | (hbit << 2)`` in
``[0, 7]``.  The decoder is byte-for-byte the ``ggml`` dequantiser (validated
against ``gguf.quants.dequantize(..., GGMLQuantizationType.Q3_K)``); the
encoder is our own but produces the same block format, so any decoder agrees.

Used by the packer (`--expert-quant q3k`) and mirrored by the AVX2 kernel.
"""

from __future__ import annotations

import numpy as np

QK_K = 256
BLOCK_BYTES = 110
SUB = 16  # weights per sub-block
N_SUB = QK_K // SUB  # 16

__all__ = [
    "QK_K",
    "BLOCK_BYTES",
    "q3k_bytes",
    "quantize",
    "dequantize",
    "unpack_scales",
    "pack_scales",
]


def q3k_bytes(nparams: int) -> int:
    """Bytes needed to store `nparams` weights as Q3_K."""
    if nparams % QK_K:
        raise ValueError(f"Q3_K needs a multiple of {QK_K} params, got {nparams}")
    return nparams // QK_K * BLOCK_BYTES


# --------------------------------------------------------------------------
# 6-bit scale packing (inverse of the ggml unpack)
# --------------------------------------------------------------------------

def unpack_scales(raw: np.ndarray) -> np.ndarray:
    """`(..., 12)` packed scales -> `(..., 16)` int16 in [-32, 31]."""
    r = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 12)
    lo0 = (r[:, 0:4] & 0x0F).astype(np.int16)
    lo1 = (r[:, 4:8] & 0x0F).astype(np.int16)
    hi0 = ((r[:, 0:4] >> 4) & 0x0F).astype(np.int16)
    hi1 = ((r[:, 4:8] >> 4) & 0x0F).astype(np.int16)
    t = r[:, 8:12]
    h00 = ((t >> 0) & 0x03).astype(np.int16) << 4
    h01 = ((t >> 2) & 0x03).astype(np.int16) << 4
    h10 = ((t >> 4) & 0x03).astype(np.int16) << 4
    h11 = ((t >> 6) & 0x03).astype(np.int16) << 4

    out = np.empty((r.shape[0], 16), dtype=np.int16)
    out[:, 0:4] = lo0 | h00
    out[:, 4:8] = lo1 | h01
    out[:, 8:12] = hi0 | h10
    out[:, 12:16] = hi1 | h11
    return out - np.int16(32)


def pack_scales(scales: np.ndarray) -> np.ndarray:
    """`(..., 16)` 6-bit values in [0, 63] -> `(..., 12)` packed bytes."""
    s = np.ascontiguousarray(scales, dtype=np.uint8).reshape(-1, 16)
    r = np.zeros((s.shape[0], 12), dtype=np.uint8)
    r[:, 0:4] = (s[:, 0:4] & 0x0F) | ((s[:, 8:12] & 0x0F) << 4)
    r[:, 4:8] = (s[:, 4:8] & 0x0F) | ((s[:, 12:16] & 0x0F) << 4)
    hi = (((s[:, 0:4] >> 4) & 0x03)
          | (((s[:, 4:8] >> 4) & 0x03) << 2)
          | (((s[:, 8:12] >> 4) & 0x03) << 4)
          | (((s[:, 12:16] >> 4) & 0x03) << 6))
    r[:, 8:12] = hi
    return r


# --------------------------------------------------------------------------
# decoder (mirrors ggml dequantize_row_q3_K)
# --------------------------------------------------------------------------

def dequantize(blocks: np.ndarray) -> np.ndarray:
    """Raw Q3_K bytes -> float32, ``nb * 256`` values."""
    b = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    nb = b.shape[0]
    hm = b[:, 0:32]
    qs = b[:, 32:96]
    sc = b[:, 96:108]
    d16 = b[:, 108].astype(np.uint16) | (b[:, 109].astype(np.uint16) << 8)
    d = d16.view(np.float16).astype(np.float32)

    scales = unpack_scales(sc).astype(np.float32)
    dl = (d[:, None] * scales)  # (nb, 16) float32, same order as ggml

    out = np.empty((nb, QK_K), dtype=np.float32)
    for c in range(8):
        g = c >> 2
        j = c & 3
        shift = 2 * j
        for lane in range(2):
            s = 2 * c + lane
            low2 = (qs[:, g * 32 + lane * 16: g * 32 + lane * 16 + 16] >> shift) & 0x03
            hbit = (hm[:, lane * 16: lane * 16 + 16] >> c) & 0x01
            u = (low2 | (hbit << 2)).astype(np.float32)
            out[:, c * 32 + lane * 16: c * 32 + lane * 16 + 16] = (
                (u - np.float32(4.0)) * dl[:, s: s + 1])
    return out.reshape(-1)


# --------------------------------------------------------------------------
# encoder
# --------------------------------------------------------------------------

def quantize(x: np.ndarray) -> np.ndarray:
    """Quantise a 1-D float array (multiple of 256) to raw Q3_K bytes.

    Per 16-weight sub-block we pick ``dl = max|x| / 4`` and fold the block-wide
    maximum into the fp16 super-scale with an integer 6-bit multiplier
    ``m = round(dl / d_all)`` in [0, 31] (so the stored 6-bit value is
    ``32 + m``).  ``m = 0`` encodes an all-zero sub-block.
    """
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if x.size % QK_K:
        raise ValueError(f"input size {x.size} is not a multiple of {QK_K}")
    nb = x.size // QK_K
    subs = x.reshape(nb, N_SUB, SUB)

    max_abs = np.abs(subs).max(axis=2).astype(np.float32)  # (nb, 16)
    dl = max_abs / np.float32(4.0)

    dmax = dl.max(axis=1)
    d_all = np.where(dmax > 0, dmax / np.float32(31.0), np.float32(0.0)).astype(np.float32)
    d16 = d_all.astype(np.float16)
    d_store = d16.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(d_store[:, None] > 0,
                     np.rint(dl / d_store[:, None]), np.float32(0.0))
    m = np.clip(m, 0, 31).astype(np.float32)
    dl2 = (d_store[:, None] * m).astype(np.float32)

    nz = dl2 > 0
    q = np.zeros_like(subs, dtype=np.float32)
    np.divide(subs, np.where(nz, dl2, np.float32(1.0))[:, :, None], out=q)
    q = np.clip(np.rint(q), -4, 3)
    u = (q + np.float32(4.0)).astype(np.uint8)  # 0..7
    low2 = u & 0x03
    high = (u >> 2) & 0x01

    qs = np.zeros((nb, 64), dtype=np.uint8)
    hm = np.zeros((nb, 32), dtype=np.uint8)
    for s in range(N_SUB):
        g = s >> 3
        lane = s & 1
        shift = 2 * ((s >> 1) & 3)
        bit = s >> 1
        lo_sl = qs[:, g * 32 + lane * 16: g * 32 + lane * 16 + 16]
        lo_sl |= (low2[:, s, :] << shift)
        hm[:, lane * 16: lane * 16 + 16] |= (high[:, s, :] << bit)

    scales6 = (np.rint(m).astype(np.uint8) + np.uint8(32))  # (nb,16), 32..63
    sc = pack_scales(scales6)

    out = np.empty((nb, BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:32] = hm
    out[:, 32:96] = qs
    out[:, 96:108] = sc
    bits = d16.view(np.uint16)
    out[:, 108] = (bits & 0xFF).astype(np.uint8)
    out[:, 109] = (bits >> 8).astype(np.uint8)
    return out.reshape(-1)
