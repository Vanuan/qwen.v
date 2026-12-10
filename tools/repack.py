#!/usr/bin/env python3
"""Offline repacker for Qwen4-35B-A3B on GP107.

Emits the runtime artifacts plus the compile-time constant headers:

    qwen4_core.q4e       256-byte header + 4 KiB-aligned sections
                         (dense spine, shared experts, LM head, routed experts)
    qwen4_engram.bin     headerless row array, rows * bytes_per_row bytes
    src/consts.v         generated V constants      (no runtime parsing)
    csrc/qwen4_dims.cuh  generated CUDA constants

Modes (mutually exclusive):

    --check-params       Gate 0.0, parameter closure against the Hub total
    --emit-consts        write src/consts.v and csrc/qwen4_dims.cuh
    --synthetic          build a test artifact at tiny or full scale
    --check-checkpoint   header-only preflight of a HF safetensors checkpoint
    --pack               pack a HF safetensors checkpoint into the two artifacts
    --verify             structurally validate an artifact directory

Layout: the GPU-resident `dense`, `shared` and `lmhead` Q4_0 tensors are written
SoA `[qs | d]` (16-byte aligned, for `q4_dot32_soa`'s `LDG.128`); the routed
`experts` and `embed_tokens` stay AoS `block_q4_0`.  `q_proj` is de-interleaved
from `[head][q|gate]` to `[q | gate]`, and a fused expert tensor is packed as
`[gate | up | down]`.

All full-scale numbers come from `docs/qwen4_tensor_inventory.json`, built
from the 33 safetensors headers of huggingface.co/Qwen/Qwen4-35B-A3B.
`tools/tests/test_profile.py` re-derives them from that file, so a typo in
FULL_PARAMS fails the gate rather than silently moving a VRAM boundary.
"""

from __future__ import annotations

import argparse
import binascii
import collections
import json
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q3kformat  # noqa: E402
import q4format  # noqa: E402
import streader  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ALIGN = 4096
# GPU Q4_0 tensors are stored split into nibbles and scales, and the GEMV
# issues a 16-byte LDG.128 from the nibble stream, so every such tensor must
# start on a 16-byte boundary inside its section.
SOA_ALIGN = 16
HEADER_MAGIC = b"QWEN4COR"
HEADER_VERSION = 3
HEADER_BYTES = 256
SECTION_NAMES = ("dense", "shared", "lmhead", "embed", "experts")
# Sections whose Q4_0 tensors are SoA `[qs | d]` for the GPU kernels. The
# routed experts and embed_tokens stay AoS `block_q4_0` for the AVX2 pool and
# the host embedding dequant.
SOA_SECTIONS = ("dense", "shared", "lmhead")
MiB = 1 << 20

FLAG_SYNTHETIC = 1 << 0
FLAG_SPARSE = 1 << 1

_FIELDS: tuple[tuple[str, str], ...] = (
    ("magic", "8s"), ("version", "I"), ("header_bytes", "I"), ("flags", "I"),
    ("n_layers", "I"), ("d_model", "I"), ("vocab", "I"), ("n_experts", "I"),
    ("top_k", "I"), ("d_ff", "I"), ("expert_bytes", "I"), ("expert_stride", "I"),
    ("rope_theta_bits", "I"), ("engram_rows", "Q"), ("engram_dim", "I"), ("engram_bpr", "I"),
    ("sec_dense_off", "Q"), ("sec_dense_len", "Q"),
    ("sec_shared_off", "Q"), ("sec_shared_len", "Q"),
    ("sec_lmhead_off", "Q"), ("sec_lmhead_len", "Q"),
    ("sec_embed_off", "Q"), ("sec_embed_len", "Q"),
    ("sec_experts_off", "Q"), ("sec_experts_len", "Q"),
    ("total_bytes", "Q"), ("crc32", "I"),
)
HEADER_FMT = "<" + "".join(f for _, f in _FIELDS)
HEADER_STRUCT = struct.Struct(HEADER_FMT)
FIELD_NAMES = tuple(n for n, _ in _FIELDS)
assert HEADER_STRUCT.size <= HEADER_BYTES


class FormatError(ValueError):
    pass


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def _up32(n: int) -> int:
    return (n + 31) // 32 * 32


# --------------------------------------------------------------------------
# profiles
# --------------------------------------------------------------------------

# Verified from the 33 safetensors headers of Qwen/Qwen4-35B-A3B (56,823,261,843
# params total). Text-only model + the two stripped towers are reported
# separately so the closure can be checked exactly.
FULL_PARAMS = {
    "engram": 20_480_458_752,      # 128 shards x [1_250_028, 128]
    "embed": 508_559_360,
    "lm_head": 508_559_360,
    "experts": 32_212_254_720,     # 40 x 256 x 3_145_728
    "shared": 125_911_040,
    "routers": 20_971_520,
    "hyper_connection": 343_023_616,   # 40 layers x 2 blocks x 4_235_264
    "gdn": 1_011_553_920,          # 30 x 33_718_464
    "qsa": 285_744_640,            # 10 x 28_574_464
    "ple_aux": 21_028_899,         # key_proj / conv1d / norms, no table
    "mtp": 858_624_768,
    "vision": 446_571_248,
}
HUB_TOTAL_PARAMS = 56_823_261_843

FULL = dict(
    n_layers=40, n_blocks=10, gdn_per_block=3, qsa_per_block=1,
    d_model=2048, vocab=248320, n_experts=256, top_k=8, d_ff=512,
    gdn_hv=32, gdn_hk=16, gdn_head_dim=128, gdn_conv_k=4,
    qsa_hq=16, qsa_hkv=2, qsa_head_dim=256, qsa_rope_permille=250,
    indexer_heads=4, indexer_head_dim=128, indexer_ratio=4, indexer_budget=2048,
    hc_streams=4, hc_lowrank=256,
    ple_layers=1, ple_conv_k=4, ple_conv_dilation=3, ngram_heads=16,
    ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=10_000_000,
    ple_layer_index=0, seed=1234,
    dense_plan=True,
    max_ctx=8192, state_dtype="fp32", scratch_bytes=32 * MiB,
    engram_dim=128, engram_parts=128, engram_rows_per_part=1_250_028,
    engram_layer=1,
    qc=dict(dense="q4", hc="q4", router="q8", shared="q4", lm="q4", embed="q4", kv="q8"),
    expert_quant="q4",
    params=FULL_PARAMS,
)

_TINY_PARAMS = {
    "engram": 1024 * 32, "embed": 256 * 64, "lm_head": 256 * 64,
    "experts": 4 * 8 * 3 * 64 * 32, "shared": 4 * 3 * 64 * 32,
    "routers": 4 * 8 * 64, "hyper_connection": 2 * 2 * (256 * 8),
    "gdn": 3 * 25_216, "qsa": 14_848, "ple_aux": 2_048,
    "mtp": 0, "vision": 0,
}

TINY_V22 = dict(
    n_layers=4, n_blocks=1, gdn_per_block=3, qsa_per_block=1,
    d_model=64, vocab=256, n_experts=8, top_k=2, d_ff=32,
    gdn_hv=4, gdn_hk=2, gdn_head_dim=16, gdn_conv_k=4,
    qsa_hq=2, qsa_hkv=1, qsa_head_dim=16, qsa_rope_permille=250,
    indexer_heads=1, indexer_head_dim=16, indexer_ratio=4, indexer_budget=16,
    hc_streams=4, hc_lowrank=8,
    ple_layers=1, ple_conv_k=4, ple_conv_dilation=3, ngram_heads=4,
    ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000,
    ple_layer_index=0, seed=1234,
    dense_plan=True,
    max_ctx=128, state_dtype="fp32", scratch_bytes=64 * 1024,
    engram_dim=32, engram_parts=1, engram_rows_per_part=1024,
    engram_layer=1,
    qc=dict(dense="q4", hc="q4", router="q8", shared="q4", lm="q4", embed="q4", kv="q8"),
    expert_quant="q4",
    params=_TINY_PARAMS,
)

SCALES = {"full": FULL, "tiny": TINY_V22}


def model(scale: str = "full") -> dict:
    try:
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in SCALES[scale].items()}
    except KeyError:
        raise SystemExit(f"unknown scale {scale!r}; choose from {sorted(SCALES)}")


# --------------------------------------------------------------------------
# PLE n-gram hash metadata (derived exactly as Qwen4MoeTextNGramEmbedding)
# --------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    d = 3
    while d * d <= value:
        if value % d == 0:
            return False
        d += 2
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def ple_metadata(m: dict) -> tuple[list[int], list[int], list[int]]:
    """(layer_multipliers, head_offsets, head_vocab_sizes) for the PLE layer.

    Same equations as the checkpoint's buffers: splitmix64 multipliers and a
    distinct prime vocabulary per hashed head. The padded vocab sum must equal
    the checkpoint's engram row count.
    """
    ngram_size = m["ngram_size"]
    heads = (ngram_size - 1) * m["heads_per_ngram"]
    base = m["ngram_vocab_size_base"]
    idx = m["ple_layer_index"]
    seed = m["seed"]
    unigram = m["vocab"]

    multiplier_max = ((1 << 63) - 1) // max(unigram, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * idx
    mults = [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(ngram_size)
    ]

    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for h in range(heads):
        size = _find_nth_prime_after(base - 1, idx * heads + h + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return mults, offsets, sizes


def _qbytes(nparams: int, kind: str) -> int:
    if kind == "q8":
        return q4format.q8_bytes(_up32(nparams))
    if kind == "q3k":
        return _up32(nparams) // 256 * 110 if nparams % 256 == 0 else (_up32(nparams) + 255) // 256 * 110
    if kind == "q4":
        return q4format.q4_bytes(_up32(nparams))
    raise ValueError(f"unknown quant {kind!r}")


def _tensor_bytes(n: int, dtype: str) -> int:
    if dtype == "q4":
        return q4format.q4_bytes(n)
    if dtype == "q8":
        return q4format.q8_bytes(n)
    if dtype == "q3k":
        return q3kformat.q3k_bytes(n)
    if dtype == "f32":
        return n * 4
    raise ValueError(dtype)


# --------------------------------------------------------------------------
# Q4_0 SoA transform for the GPU-resident sections
# --------------------------------------------------------------------------

def aos_to_soa(q: np.ndarray, n_out: int, n_in: int) -> np.ndarray:
    """Reorder one AoS `block_q4_0` tensor into `[qs | d]`.

    AoS blocks are `[fp16 d | 16 nibble bytes]` per 32 weights; the GPU wants
    all nibbles first (`qs[row*nb*16 + b*16]`, 16-byte aligned) followed by all
    scales (`d[row*nb + b]`).  The byte count is unchanged, so section sizes and
    the VRAM ladder are untouched.
    """
    q = np.ascontiguousarray(q, dtype=np.uint8).reshape(-1)
    if n_in % q4format.BLOCK or n_out * n_in // q4format.BLOCK * q4format.BLOCK_BYTES != q.size:
        raise ValueError(f"Q4_0 tensor {n_out}x{n_in} does not match {q.size} bytes")
    nb = n_in // q4format.BLOCK
    blocks = q.reshape(n_out, nb, q4format.BLOCK_BYTES)
    out = np.empty(q.size, dtype=np.uint8)
    nqs = n_out * nb * 16
    out[:nqs] = blocks[:, :, 2:].reshape(-1)
    out[nqs:] = blocks[:, :, :2].reshape(-1)
    return out


def soa_to_aos(s: np.ndarray, n_out: int, n_in: int) -> np.ndarray:
    """Inverse of :func:`aos_to_soa` (used by tests and the verifier)."""
    s = np.ascontiguousarray(s, dtype=np.uint8).reshape(-1)
    nb = n_in // q4format.BLOCK
    if n_out * nb * q4format.BLOCK_BYTES != s.size:
        raise ValueError(f"SoA tensor {n_out}x{n_in} does not match {s.size} bytes")
    nqs = n_out * nb * 16
    out = np.empty(s.size, dtype=np.uint8)
    blocks = out.reshape(n_out, nb, q4format.BLOCK_BYTES)
    blocks[:, :, 2:] = s[:nqs].reshape(n_out, nb, 16)
    blocks[:, :, :2] = s[nqs:].reshape(n_out, nb, 2)
    return out


def pack_q4_soa_split(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode a `(n_out, n_in)` float row slice as separate qs and d streams.

    Splitting them lets the packer stream a 1 GB LM head row-chunk into the
    SoA tensor without materialising the whole split in memory.
    """
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    if rows.ndim != 2:
        raise ValueError("pack_q4_soa_split expects a 2-D row slice")
    n_out, n_in = rows.shape
    nb = n_in // q4format.BLOCK
    if n_in % q4format.BLOCK or n_out == 0:
        raise ValueError(f"Q4_0 row width {n_in} is not a whole block")
    aos = q4format.quantize(rows.reshape(-1)).reshape(n_out, nb, q4format.BLOCK_BYTES)
    qs = np.ascontiguousarray(aos[:, :, 2:]).reshape(-1)
    ds = np.ascontiguousarray(aos[:, :, :2]).reshape(-1)
    return qs, ds


def pack_q4_soa(rows: np.ndarray) -> np.ndarray:
    """Encode a whole `(n_out, n_in)` matrix as one SoA Q4_0 tensor."""
    qs, ds = pack_q4_soa_split(rows)
    return np.concatenate((qs, ds))


_DENSE_FIELDS = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "gdn_qkv", "gdn_z", "gdn_b", "gdn_a", "gdn_conv", "gdn_out",
    "gdn_norm", "gdn_dt", "gdn_alog",
    "qsa_q", "qsa_k", "qsa_v", "qsa_q_norm", "qsa_k_norm", "qsa_o",
    "qsa_idx_qk", "qsa_idx_qn", "qsa_idx_kn",
    "hc_mlp_norm", "hc_mlp_down", "hc_mlp_up", "hc_mlp_inject",
    "ple_key", "ple_value", "ple_conv", "ple_norm_key", "ple_norm_query",
    "ple_norm_conv", "router",
)


def dense_specs(m: dict) -> list[tuple[int, str, tuple[int, ...], str]]:
    """(layer, field, shape, dtype) in the exact on-disk dense order.

    Weights are Q4_0 (router Q8_0), but norms, dt_bias/A_log and conv kernels
    are FP32: they are consumed as `float*` by rmsnorm/gates/conv kernels, and
    quantising them would be a math bug, not a size win.

    Shapes are the *checkpoint* shapes (`[out, in]`), which is also what the
    packer needs to read rows and what the GPU kernel sees after de-interleaving
    `q_proj` (`[head][q|gate]` -> `[q | gate]`).
    """
    d = m["d_model"]
    hc = m["hc_streams"]
    hcn = hc * d
    lr = m["hc_lowrank"]
    kd = m["gdn_hk"] * m["gdn_head_dim"]
    vd = m["gdn_hv"] * m["gdn_head_dim"]
    qkv = 2 * kd + vd
    hd = m["gdn_head_dim"]
    hv = m["gdn_hv"]
    ck = m["gdn_conv_k"]
    qh = m["qsa_hq"]
    qkvh = m["qsa_hkv"]
    ahd = m["qsa_head_dim"]
    ih = m["indexer_heads"]
    ihd = m["indexer_head_dim"]
    block = m["gdn_per_block"] + m["qsa_per_block"]
    ple_k = m["ple_conv_k"]

    out: list[tuple[int, str, tuple[int, ...], str]] = []
    for l in range(m["n_layers"]):
        is_qsa = (l % block) >= m["gdn_per_block"]
        out += [
            (l, "hc_attn_norm", (hcn,), "f32"),
            (l, "hc_attn_down", (lr, hcn), "q4"),
            (l, "hc_attn_up", (hcn, lr), "q4"),
            (l, "hc_attn_inject", (hc, hcn), "q4"),
        ]
        if is_qsa:
            out += [
                (l, "qsa_q", (qh * ahd * 2, d), "q4"),
                (l, "qsa_k", (qkvh * ahd, d), "q4"),
                (l, "qsa_v", (qkvh * ahd, d), "q4"),
                (l, "qsa_q_norm", (ahd,), "f32"),
                (l, "qsa_k_norm", (ahd,), "f32"),
                (l, "qsa_o", (d, qh * ahd), "q4"),
                (l, "qsa_idx_qk", ((ih + 1) * ihd, d), "q4"),
                (l, "qsa_idx_qn", (ihd,), "f32"),
                (l, "qsa_idx_kn", (ihd,), "f32"),
            ]
        else:
            out += [
                (l, "gdn_qkv", (qkv, d), "q4"),
                (l, "gdn_z", (vd, d), "q4"),
                (l, "gdn_b", (hv, d), "q4"),
                (l, "gdn_a", (hv, d), "q4"),
                (l, "gdn_conv", (qkv, 1, ck), "f32"),
                (l, "gdn_out", (d, vd), "q4"),
                (l, "gdn_norm", (hd,), "f32"),
                (l, "gdn_dt", (hv,), "f32"),
                (l, "gdn_alog", (hv,), "f32"),
            ]
        out += [
            (l, "hc_mlp_norm", (hcn,), "f32"),
            (l, "hc_mlp_down", (lr, hcn), "q4"),
            (l, "hc_mlp_up", (hcn, lr), "q4"),
            (l, "hc_mlp_inject", (hc, hcn), "q4"),
        ]
        if l == m["engram_layer"]:
            out += [
                (l, "ple_key", (hcn, d), "q4"),
                (l, "ple_value", (d, d), "q4"),
                (l, "ple_conv", (hcn, 1, ple_k), "f32"),
                (l, "ple_norm_key", (hcn,), "f32"),
                (l, "ple_norm_query", (hcn,), "f32"),
                (l, "ple_norm_conv", (hcn,), "f32"),
            ]
        out.append((l, "router", (m["n_experts"], d), "q8"))
    out += [
        (-1, "final_hc_norm", (hcn,), "f32"),
        (-1, "final_hc_down", (lr, hcn), "q4"),
        (-1, "final_hc_up", (hcn, lr), "q4"),
    ]
    return out


def _dense_fields(m: dict) -> list[tuple[int, str, int, str]]:
    """(layer, field, params, dtype) — the flat view `render_layout` uses."""
    return [(l, name, int(np.prod(shape, dtype=np.int64)), dt)
            for l, name, shape, dt in dense_specs(m)]


def shared_specs(m: dict) -> dict[str, tuple[tuple[int, ...], str]]:
    """Per-layer shared-expert tensors in on-disk order (GPU SoA Q4_0)."""
    d = m["d_model"]
    f = m["d_ff"]
    return {
        "gate": ((f, d), "q4"),
        "up": ((f, d), "q4"),
        "down": ((d, f), "q4"),
        "gate_scale": ((1, d), "q4"),
    }


def dense_layout(m: dict) -> tuple[dict[tuple[int, str], int], int]:
    cur = 0
    offsets: dict[tuple[int, str], int] = {}
    for layer, name, nparams, dtype in _dense_fields(m):
        # Q4_0 nibble streams are read with a 16-byte LDG.128; FP32/Q8_0 are
        # only ever accessed as scalars/bytes.
        align = SOA_ALIGN if dtype == "q4" else 4
        cur = align_up(cur, align)
        offsets[(layer, name)] = cur
        cur += _tensor_bytes(nparams, dtype)
    return offsets, align_up(cur, ALIGN)


def shared_layout(m: dict) -> dict[str, int]:
    """Per-layer shared-expert offsets (contiguous, no padding)."""
    out: dict[str, int] = {}
    cur = 0
    for name, (shape, dtype) in shared_specs(m).items():
        out[name] = cur
        cur += _tensor_bytes(int(np.prod(shape, dtype=np.int64)), dtype)
    out["stride"] = cur
    return out


def derive(m: dict) -> dict:
    """All byte counts, derived from the shape and the verified params."""
    p = m["params"]
    qc = m["qc"]
    L, E, D = m["n_layers"], m["n_experts"], m["d_model"]
    n_gdn = m["n_blocks"] * m["gdn_per_block"]
    n_qsa = m["n_blocks"] * m["qsa_per_block"]
    if n_gdn + n_qsa != L:
        raise ValueError("blocks * (gdn + qsa) must equal n_layers")

    expert_params = p["experts"] // (L * E)
    expert_q4_bytes = q4format.q4_bytes(expert_params)
    expert_q3k_bytes = q3kformat.q3k_bytes(expert_params)
    eq = m.get("expert_quant", "q4")
    if eq == "q3k":
        expert_bytes = expert_q3k_bytes
    elif eq == "q4":
        expert_bytes = expert_q4_bytes
    else:
        raise ValueError(f"unknown expert quant {eq!r}")
    expert_stride = align_up(expert_bytes)

    dense_len = align_up(
        _qbytes(p["gdn"] + p["qsa"] + p["ple_aux"], qc["dense"])
        + _qbytes(p["hyper_connection"], qc["hc"])
        + _qbytes(p["routers"], qc["router"])
    )
    if m.get("dense_plan"):
        dense_len = dense_layout(m)[1]
    shared_len = align_up(shared_layout(m)["stride"] * m["n_layers"])
    lmhead_len = align_up(_qbytes(p["lm_head"], qc["lm"]))
    embed_len = align_up(_qbytes(p["embed"], qc["embed"]))  # untied embed_tokens
    experts_len = L * E * expert_stride
    experts_q3k_len = L * E * align_up(expert_q3k_bytes)

    hd_g = m["gdn_head_dim"]
    item = 4 if m["state_dtype"] == "fp32" else 2
    gdn_state_bytes = n_gdn * m["gdn_hv"] * hd_g * hd_g * item
    conv_channels = 2 * (m["gdn_hk"] * hd_g) + m["gdn_hv"] * hd_g
    conv_state_bytes = n_gdn * conv_channels * (m["gdn_conv_k"] - 1) * item

    # PLE/PLE short conv: depthwise k=ple_conv_k, dilation=ngram_size, so the
    # rolling state is (k-1)*dilation = 9 values per channel over all
    # hc_count*hidden_size channels. One entry per PLE layer.
    ple_state_len = (m["ple_conv_k"] - 1) * m["ple_conv_dilation"]
    ple_conv_bytes = m["ple_layers"] * (m["hc_streams"] * m["d_model"]) * ple_state_len * item

    bpb = q4format.BLOCK_BYTES / q4format.BLOCK if qc["kv"] == "q4" else 34 / 32
    kv_bytes = int(n_qsa * m["max_ctx"] * 2 * (m["qsa_hkv"] * m["qsa_head_dim"]) * bpb)

    # The indexer keeps one 128-dim key per *group* (compress_ratio tokens),
    # post mean-pool / RMSNorm / RoPE. It is separate from the KV cache.
    n_groups = (m["max_ctx"] + m["indexer_ratio"] - 1) // m["indexer_ratio"]
    indexer_k_bytes = n_qsa * n_groups * m["indexer_head_dim"] * 4

    engram_rows = m["engram_parts"] * m["engram_rows_per_part"]
    engram_bpr = q4format.q4_bytes(m["engram_dim"])
    engram_bytes = engram_rows * engram_bpr

    d = dict(
        m,
        n_gdn=n_gdn, n_qsa=n_qsa,
        expert_params=expert_params, expert_bytes=expert_bytes,
        expert_q4_bytes=expert_q4_bytes, expert_q3k_bytes=expert_q3k_bytes,
        expert_stride=expert_stride,
        expert_quant=eq,
        dense_params=p["gdn"] + p["qsa"] + p["ple_aux"] + p["hyper_connection"] + p["routers"],
        dense_len=dense_len, shared_len=shared_len, lmhead_len=lmhead_len,
        embed_len=embed_len,
        experts_len=experts_len, experts_q3k_len=experts_q3k_len,
        gdn_state_bytes=gdn_state_bytes, conv_state_bytes=conv_state_bytes,
        ple_conv_bytes=ple_conv_bytes,
        kv_bytes=kv_bytes, indexer_k_bytes=indexer_k_bytes, scratch_bytes=m["scratch_bytes"],
        engram_rows=engram_rows, engram_bytes_per_row=engram_bpr,
        engram_bytes=engram_bytes,
    )
    d["fixed_bytes"] = (dense_len + shared_len + lmhead_len + gdn_state_bytes
                        + conv_state_bytes + ple_conv_bytes + kv_bytes + indexer_k_bytes
                        + m["scratch_bytes"])
    d["total_bytes"] = ALIGN + dense_len + shared_len + lmhead_len + embed_len + experts_len
    d["total_q3k_bytes"] = ALIGN + dense_len + shared_len + lmhead_len + embed_len + experts_q3k_len
    return d


def layout(d: dict) -> dict[str, tuple[int, int]]:
    off = ALIGN
    sec: dict[str, tuple[int, int]] = {}
    for name in SECTION_NAMES:
        ln = d[f"{name}_len"]
        sec[name] = (off, ln)
        off += ln
    if off != d["total_bytes"]:
        raise AssertionError(f"layout drift: {off} != {d['total_bytes']}")
    return sec


# --------------------------------------------------------------------------
# header
# --------------------------------------------------------------------------

def _pack_header(h: dict) -> bytes:
    body = {k: h[k] for k in FIELD_NAMES if k != "crc32"}
    body["crc32"] = 0
    raw = HEADER_STRUCT.pack(*[body[k] for k in FIELD_NAMES])
    body["crc32"] = binascii.crc32(raw) & 0xFFFFFFFF
    raw = HEADER_STRUCT.pack(*[body[k] for k in FIELD_NAMES])
    return raw + b"\0" * (HEADER_BYTES - len(raw))


def read_header(path: str | Path) -> dict:
    with open(path, "rb") as f:
        raw = f.read(HEADER_BYTES)
    if len(raw) < HEADER_STRUCT.size:
        raise FormatError(f"{path}: shorter than the fixed header")
    h = dict(zip(FIELD_NAMES, HEADER_STRUCT.unpack(raw[: HEADER_STRUCT.size])))
    if h["magic"] != HEADER_MAGIC:
        raise FormatError(f"{path}: bad magic {h['magic']!r}")
    if h["version"] != HEADER_VERSION:
        raise FormatError(f"{path}: unsupported version {h['version']}")
    if h["header_bytes"] != HEADER_BYTES:
        raise FormatError(f"{path}: header_bytes {h['header_bytes']} != {HEADER_BYTES}")
    chk = dict(h, crc32=0)
    want = binascii.crc32(HEADER_STRUCT.pack(*[chk[k] for k in FIELD_NAMES])) & 0xFFFFFFFF
    if want != h["crc32"]:
        raise FormatError(f"{path}: header crc mismatch (stored {h['crc32']}, got {want})")
    return h


# --------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# tensor placement
# --------------------------------------------------------------------------

def _rows_cols(shape: tuple[int, ...]) -> tuple[int, int]:
    if not shape:
        raise ValueError("scalar tensor in a weight plan")
    if len(shape) == 1:
        return shape[0], 1
    return shape[0], int(np.prod(shape[1:], dtype=np.int64))


def place_matrix(f, off: int, n_rows: int, n_cols: int, dtype: str, soa: bool,
                 rows_fn, chunk: int = 8192) -> None:
    """Stream `rows_fn(r0, n) -> (n, n_cols) float32` into one tensor.

    Q4_0 tensors in a GPU section (`soa=True`) are split into a nibble stream
    and a scale stream; the two are written independently so a 1 GB LM head can
    be packed in row chunks.  Everything else is AoS (`block_q4_0`, `block_q8_0`)
    or raw FP32.
    """
    if n_rows <= 0 or n_cols <= 0:
        return
    if dtype == "q4":
        if n_cols % q4format.BLOCK:
            # The tiny profile has a low-rank width (lr=8) that is not a whole
            # Q4_0 block.  Nothing consumes such a tensor on the GPU; pack it as
            # one flat block sequence so size/placement tests still work.
            total = n_rows * n_cols
            if total % q4format.BLOCK:
                raise ValueError(f"Q4_0 width {n_cols} is not a whole block")
            if n_rows > chunk:
                raise ValueError("flat Q4_0 fallback only supports whole-tensor packing")
            blocks = q4format.quantize(np.asarray(rows_fn(0, n_rows), np.float32).reshape(-1))
            if soa:
                blocks = aos_to_soa(blocks, total // q4format.BLOCK, q4format.BLOCK)
            f.seek(off)
            f.write(blocks.tobytes())
            return
        nb = n_cols // q4format.BLOCK
        nqs = n_rows * nb * 16
        for r0 in range(0, n_rows, chunk):
            n = min(chunk, n_rows - r0)
            rows = np.ascontiguousarray(rows_fn(r0, n), dtype=np.float32)
            if rows.shape != (n, n_cols):
                raise ValueError(f"row fn returned {rows.shape}, want {(n, n_cols)}")
            if soa:
                qs, ds = pack_q4_soa_split(rows)
                f.seek(off + r0 * nb * 16)
                f.write(qs.tobytes())
                f.seek(off + nqs + r0 * nb * 2)
                f.write(ds.tobytes())
            else:
                f.seek(off + r0 * nb * q4format.BLOCK_BYTES)
                f.write(q4format.quantize(rows.reshape(-1)).tobytes())
        return
    if dtype == "q3k":
        if n_cols % q3kformat.QK_K:
            total = n_rows * n_cols
            if total % q3kformat.QK_K:
                raise ValueError(f"Q3_K width {n_cols} is not a whole super-block")
            if n_rows > chunk:
                raise ValueError("flat Q3_K fallback only supports whole-tensor packing")
            blocks = q3kformat.quantize(np.asarray(rows_fn(0, n_rows), np.float32).reshape(-1))
            f.seek(off)
            f.write(blocks.tobytes())
            return
        nb = n_cols // q3kformat.QK_K
        for r0 in range(0, n_rows, chunk):
            n = min(chunk, n_rows - r0)
            rows = np.ascontiguousarray(rows_fn(r0, n), dtype=np.float32)
            if rows.shape != (n, n_cols):
                raise ValueError(f"row fn returned {rows.shape}, want {(n, n_cols)}")
            f.seek(off + r0 * nb * q3kformat.BLOCK_BYTES)
            f.write(q3kformat.quantize(rows.reshape(-1)).tobytes())
        return
    if dtype == "q8":
        nb = n_cols // q4format.BLOCK
        for r0 in range(0, n_rows, chunk):
            n = min(chunk, n_rows - r0)
            rows = np.ascontiguousarray(rows_fn(r0, n), dtype=np.float32)
            f.seek(off + r0 * nb * q4format.Q8_BLOCK_BYTES)
            f.write(q4format.quantize_q8(rows.reshape(-1)).tobytes())
        return
    if dtype == "f32":
        for r0 in range(0, n_rows, chunk):
            n = min(chunk, n_rows - r0)
            rows = np.ascontiguousarray(rows_fn(r0, n), dtype=np.float32)
            f.seek(off + r0 * n_cols * 4)
            f.write(rows.reshape(-1).astype("<f4").tobytes())
        return
    raise ValueError(f"unknown tensor dtype {dtype!r}")


def _synth_rows_fn(rng, n_cols: int):
    def rows(r0: int, n: int) -> np.ndarray:
        return (rng.standard_normal((n, n_cols), dtype=np.float32)
                * np.float32(0.05)).astype(np.float32)
    return rows


class _Progress:
    """Byte-progress with an ETA, for the multi-hour real checkpoint pack."""

    def __init__(self, total: int, label: str, every: float = 5.0):
        self.total = max(1, total)
        self.label = label
        self.every = every
        self.done = 0
        self.t0 = time.monotonic()
        self.last = self.t0

    def add(self, n: int) -> None:
        self.done += n
        now = time.monotonic()
        if now - self.last < self.every:
            return
        self.last = now
        dt = max(1e-9, now - self.t0)
        rate = self.done / dt
        pct = 100.0 * self.done / self.total
        eta = (self.total - self.done) / rate if rate > 0 else 0.0
        print(f"  {self.label}: {pct:5.1f}%  {self.done / 2**30:6.2f}/{self.total / 2**30:6.2f} GiB"
              f"  {rate / 2**20:7.1f} MiB/s  ETA {eta:6.0f}s", flush=True)

    def finish(self) -> None:
        dt = max(1e-9, time.monotonic() - self.t0)
        print(f"  {self.label}: done, {self.done / 2**30:.2f} GiB in {dt:.1f}s"
              f" ({self.done / dt / 2**20:.1f} MiB/s)", flush=True)


def _place(f, off: int, n_rows: int, n_cols: int, dtype: str, soa: bool,
           rows_fn, prog: "_Progress | None" = None, chunk: int = 8192) -> None:
    place_matrix(f, off, n_rows, n_cols, dtype, soa, rows_fn, chunk=chunk)
    if prog is not None:
        prog.add(_tensor_bytes(n_rows * n_cols, dtype))


def _build_header(m: dict, d: dict, sec: dict[str, tuple[int, int]], flags: int,
                  rope_theta: float = 0.0) -> dict:
    theta_bits = struct.unpack("<I", struct.pack("<f", float(rope_theta)))[0]
    h = {
        "magic": HEADER_MAGIC, "version": HEADER_VERSION,
        "header_bytes": HEADER_BYTES, "flags": flags,
        "n_layers": m["n_layers"], "d_model": m["d_model"], "vocab": m["vocab"],
        "n_experts": m["n_experts"], "top_k": m["top_k"], "d_ff": m["d_ff"],
        "expert_bytes": d["expert_bytes"], "expert_stride": d["expert_stride"],
        "rope_theta_bits": theta_bits,
        "engram_rows": d["engram_rows"], "engram_dim": m["engram_dim"],
        "engram_bpr": d["engram_bytes_per_row"],
        "total_bytes": d["total_bytes"], "crc32": 0,
    }
    for name in SECTION_NAMES:
        h[f"sec_{name}_off"], h[f"sec_{name}_len"] = sec[name]
    return h


def _manifest(m: dict, d: dict, sec: dict[str, tuple[int, int]], scale: str,
              *, sparse: bool, no_core: bool, source: str,
              rope_theta: float = 0.0) -> dict:
    return {
        "scale": scale, "sparse": sparse, "source": source,
        "expert_quant": d["expert_quant"],
        "rope_theta": rope_theta if rope_theta > 0.0 else None,
        "soa_sections": list(SOA_SECTIONS),
        "dims": {k: v for k, v in m.items() if k != "params"},
        "params": m["params"],
        "derived": {k: v for k, v in d.items() if k not in m},
        "sections": {k: {"offset": o, "bytes": n} for k, (o, n) in sec.items()},
        "engram": {"parts": m["engram_parts"], "rows_per_part": m["engram_rows_per_part"],
                   "rows": d["engram_rows"], "bytes_per_row": d["engram_bytes_per_row"],
                   "bytes": d["engram_bytes"]},
        "core_bytes": None if no_core else d["total_bytes"],
    }


def write_artifact(outdir: str | Path, scale: str = "tiny", *, sparse: bool = False,
                   no_core: bool = False, seed: int = 0, force: bool = False,
                   expert_quant: str = "q4", rope_theta: float = 0.0) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    m = model(scale)
    m["expert_quant"] = expert_quant
    d = derive(m)
    sec = layout(d)
    flags = FLAG_SYNTHETIC | (FLAG_SPARSE if sparse else 0)

    heavy = d["experts_len"] + d["engram_bytes"] + d["embed_len"]
    if not sparse and heavy > 64 << 20 and not force:
        raise SystemExit(
            f"refusing to materialise {heavy >> 20} MiB of synthetic data without "
            "--sparse (or --force)"
        )

    rng = np.random.default_rng(seed)

    if not no_core:
        h = _build_header(m, d, sec, flags, rope_theta)
        with open(outdir / "qwen4_core.q4e", "wb") as f:
            f.truncate(d["total_bytes"])
            f.seek(0)
            f.write(_pack_header(h))
            if not sparse:
                _fill_synthetic_core(f, m, d, sec, rng)

    with open(outdir / "qwen4_engram.bin", "wb") as f:
        f.truncate(d["engram_bytes"])
        if not sparse:
            f.seek(0)
            place_matrix(f, 0, d["engram_rows"], m["engram_dim"], "q4", False,
                         _synth_rows_fn(rng, m["engram_dim"]), chunk=65536)

    manifest = _manifest(m, d, sec, scale, sparse=sparse, no_core=no_core,
                         source="synthetic", rope_theta=rope_theta)
    (outdir / "repack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _fill_synthetic_core(f, m: dict, d: dict, sec: dict[str, tuple[int, int]], rng) -> None:
    """Write valid quantised bytes in exactly the layout the real packer uses.

    Sparse artifacts stay holes (all-zero Q4_0 blocks are valid).  Materialised
    artifacts are what proves the placement: SoA for the GPU sections, AoS for
    experts/embed, FP32 for norms.
    """
    offs, _ = dense_layout(m)
    for l, name, shape, dt in dense_specs(m):
        r, c = _rows_cols(shape)
        place_matrix(f, sec["dense"][0] + offs[(l, name)], r, c, dt, dt == "q4",
                     _synth_rows_fn(rng, c))

    sh = shared_layout(m)
    for l in range(m["n_layers"]):
        base = sec["shared"][0] + l * sh["stride"]
        for name, (shape, dt) in shared_specs(m).items():
            r, c = _rows_cols(shape)
            place_matrix(f, base + sh[name], r, c, dt, dt == "q4",
                         _synth_rows_fn(rng, c))

    place_matrix(f, sec["lmhead"][0], m["vocab"], m["d_model"], "q4", True,
                 _synth_rows_fn(rng, m["d_model"]))
    place_matrix(f, sec["embed"][0], m["vocab"], m["d_model"], "q4", False,
                 _synth_rows_fn(rng, m["d_model"]))

    gu_rows = 2 * m["d_ff"]
    dn_rows = m["d_model"]
    eq = d["expert_quant"]
    gu_dtype = "q3k" if eq == "q3k" else "q4"
    dn_off = d["expert_bytes"] * 2 // 3
    for l in range(m["n_layers"]):
        for e in range(m["n_experts"]):
            base = sec["experts"][0] + (l * m["n_experts"] + e) * d["expert_stride"]
            place_matrix(f, base, gu_rows, m["d_model"], gu_dtype, False,
                         _synth_rows_fn(rng, m["d_model"]))
            place_matrix(f, base + dn_off, dn_rows, m["d_ff"], gu_dtype, False,
                         _synth_rows_fn(rng, m["d_ff"]))


# --------------------------------------------------------------------------
# real checkpoint packer
# --------------------------------------------------------------------------

_HC_ATTN = {
    "hc_attn_norm": "attn_hyper_connection.hc_norm.weight",
    "hc_attn_down": "attn_hyper_connection.input_mix_weight_down.weight",
    "hc_attn_up": "attn_hyper_connection.input_mix_weight_up.weight",
    "hc_attn_inject": "attn_hyper_connection.block_inject_weight.weight",
}
_HC_MLP = {
    "hc_mlp_norm": "mlp_hyper_connection.hc_norm.weight",
    "hc_mlp_down": "mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_mlp_up": "mlp_hyper_connection.input_mix_weight_up.weight",
    "hc_mlp_inject": "mlp_hyper_connection.block_inject_weight.weight",
}
_GDN = {
    "gdn_qkv": "linear_attn.in_proj_qkv.weight",
    "gdn_z": "linear_attn.in_proj_z.weight",
    "gdn_b": "linear_attn.in_proj_b.weight",
    "gdn_a": "linear_attn.in_proj_a.weight",
    "gdn_conv": "linear_attn.conv1d.weight",
    "gdn_out": "linear_attn.out_proj.weight",
    "gdn_norm": "linear_attn.norm.weight",
    "gdn_dt": "linear_attn.dt_bias",
    "gdn_alog": "linear_attn.A_log",
}
_QSA = {
    "qsa_q": "self_attn.q_proj.weight",
    "qsa_k": "self_attn.k_proj.weight",
    "qsa_v": "self_attn.v_proj.weight",
    "qsa_q_norm": "self_attn.q_norm.weight",
    "qsa_k_norm": "self_attn.k_norm.weight",
    "qsa_o": "self_attn.o_proj.weight",
    "qsa_idx_qk": "self_attn.indexer.index_qk_proj.weight",
    "qsa_idx_qn": "self_attn.indexer.q_layernorm.weight",
    "qsa_idx_kn": "self_attn.indexer.k_layernorm.weight",
}
_PLE = {
    "ple_key": "ple.key_proj.weight",
    "ple_value": "ple.value_proj.weight",
    "ple_conv": "ple.conv1d.weight",
    "ple_norm_key": "ple.norm_key.weight",
    "ple_norm_query": "ple.norm_query.weight",
    "ple_norm_conv": "ple.norm_conv.weight",
}
_FINAL = {
    "final_hc_norm": "hc_norm.weight",
    "final_hc_down": "input_mix_weight_down.weight",
    "final_hc_up": "input_mix_weight_up.weight",
}
_SHARED_SUFFIX = {
    "gate": "shared_expert.gate_proj.weight",
    "up": "shared_expert.up_proj.weight",
    "down": "shared_expert.down_proj.weight",
    "gate_scale": "shared_expert_gate.weight",
}


def checkpoint_name(layer: int, field: str, m: dict) -> str:
    """Map a dense-spine field to its tensor name in the HF checkpoint."""
    if field in _FINAL:
        if layer != -1:
            raise KeyError(f"{field} is a final-HC tensor, not layer {layer}")
        return "model.language_model.hyper_connection_mixer." + _FINAL[field]
    base = f"model.language_model.layers.{layer}."
    for table in (_HC_ATTN, _HC_MLP, _GDN, _QSA, _PLE):
        if field in table:
            return base + table[field]
    if field == "router":
        return base + "mlp.gate.weight"
    raise KeyError(f"no checkpoint name for dense field {field!r}")


def shared_name(layer: int, name: str) -> str:
    return f"model.language_model.layers.{layer}.mlp." + _SHARED_SUFFIX[name]


def experts_names(layer: int) -> tuple[str, str]:
    p = f"model.language_model.layers.{layer}.mlp.experts."
    return p + "gate_up_proj", p + "down_proj"


def engram_name(layer: int, part: int) -> str:
    return (f"model.language_model.layers.{layer}.ple.ple_embedding."
            f"ngram_embedding.shard_{part}.weight")


def qproj_row_order(m: dict) -> np.ndarray:
    """Source rows of `q_proj` in the de-interleaved `[q | gate]` order.

    The checkpoint stores `[head][q | gate]` (2 * head_dim rows per head); the
    kernels want all 16 q heads, then all 16 gate heads, so this permutation is
    applied *before* quantisation by the packer.
    """
    qh, ahd = m["qsa_hq"], m["qsa_head_dim"]
    idx = np.empty(qh * 2 * ahd, dtype=np.int64)
    k = 0
    for h in range(qh):
        idx[k:k + ahd] = np.arange(h * 2 * ahd, h * 2 * ahd + ahd)
        k += ahd
    for h in range(qh):
        idx[k:k + ahd] = np.arange(h * 2 * ahd + ahd, h * 2 * ahd + 2 * ahd)
        k += ahd
    return idx


def _open_checkpoint(path: str | Path):
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files or not files[0].exists():
        raise FormatError(f"no *.safetensors under {path}")
    bs = weight_block_size(path)
    readers: dict[str, streader.SafetensorsReader] = {}
    handles: list[streader.SafetensorsReader] = []
    try:
        for fp in files:
            r = streader.SafetensorsReader(fp, weight_block_size=bs)
            handles.append(r)
            for name in r.names:
                readers[name] = r
    except BaseException:
        for r in handles:
            r.close()
        raise
    return readers, handles


def detect_expert_layout(names) -> str:
    """`fused` (BF16: gate_up_proj [E, 2*ff, d]) or `unfused` (FP8: per-expert)."""
    names = set(names)
    fused = any(n.endswith(".mlp.experts.gate_up_proj") for n in names)
    unfused = any(".mlp.experts." in n and
                  (n.endswith(".gate_proj.weight") or n.endswith(".up_proj.weight"))
                  for n in names)
    if fused and unfused:
        raise FormatError("checkpoint mixes fused and unfused expert layouts")
    return "unfused" if unfused else "fused"


def _expert_names(layer: int, e: int) -> dict[str, str]:
    p = f"model.language_model.layers.{layer}.mlp.experts.{e}."
    return {"gate": p + "gate_proj.weight", "up": p + "up_proj.weight",
            "down": p + "down_proj.weight"}


def _global_scale_name(name: str, names) -> str | None:
    names = set(names)
    for suf in ("_scale_inv", "_scale"):
        if name + suf in names:
            return name + suf
    marker = ".ngram_embedding.shard_"
    if marker in name:
        base = name.split(marker)[0] + ".ngram_embedding.weight"
        for suf in ("_scale_inv", "_scale"):
            if base + suf in names:
                return base + suf
    return None


def _is_artifact_tensor_name(n: str) -> bool:
    if n.endswith(".mlp.experts.gate_up_proj") or n.endswith(".mlp.experts.down_proj"):
        return True
    if re.search(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$", n):
        return True
    if ".ngram_embedding.shard_" in n and n.endswith(".weight"):
        return True
    return False


def expected_tensor_shapes(m: dict, layout: str = "fused") -> dict[str, tuple[int, ...]]:
    """Every tensor the artifact needs, with its checkpoint shape."""
    out: dict[str, tuple[int, ...]] = {}
    for l, name, shape, _dt in dense_specs(m):
        out[checkpoint_name(l, name, m)] = shape
    e, ff, dm = m["n_experts"], m["d_ff"], m["d_model"]
    for l in range(m["n_layers"]):
        for name, (shape, _dt) in shared_specs(m).items():
            out[shared_name(l, name)] = shape
        if layout == "fused":
            gu, dn = experts_names(l)
            out[gu] = (e, 2 * ff, dm)
            out[dn] = (e, dm, ff)
        else:
            for x in range(e):
                names = _expert_names(l, x)
                out[names["gate"]] = (ff, dm)
                out[names["up"]] = (ff, dm)
                out[names["down"]] = (dm, ff)
    out["lm_head.weight"] = (m["vocab"], dm)
    out["model.language_model.embed_tokens.weight"] = (m["vocab"], dm)
    for p in range(m["engram_parts"]):
        out[engram_name(m["engram_layer"], p)] = (m["engram_rows_per_part"], m["engram_dim"])
    base = f"model.language_model.layers.{m['engram_layer']}.ple.ple_embedding."
    out[base + "layer_multipliers"] = (m["ngram_size"],)
    out[base + "ngram_heads_offsets"] = ((m["ngram_size"] - 1) * m["heads_per_ngram"],)
    out[base + "ngram_heads_vocab_sizes"] = ((m["ngram_size"] - 1) * m["heads_per_ngram"],)
    return out


def config_info(checkpoint: str | Path) -> dict:
    """Read the checkpoint's config.json, if present, without trusting it blindly."""
    p = Path(checkpoint)
    p = p if p.is_dir() else p.parent
    cfg = p / "config.json"
    if not cfg.exists():
        return {}
    try:
        c = json.loads(cfg.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    text = c.get("text_config", c) if isinstance(c.get("text_config"), dict) else c
    out = {}
    for k in ("tie_word_embeddings", "hidden_size", "num_hidden_layers",
              "vocab_size", "rms_norm_eps"):
        if k in text:
            out[k] = text[k]
    # Qwen4 nests rope settings under text_config.rope_parameters.
    rope = text.get("rope_parameters")
    theta = text.get("rope_theta")
    if theta is None and isinstance(rope, dict):
        theta = rope.get("rope_theta")
    if theta is not None:
        out["rope_theta"] = theta
    return out


def weight_block_size(checkpoint: str | Path) -> tuple[int, int]:
    """FP8 block size from config.json `quantization_config.weight_block_size`."""
    p = Path(checkpoint)
    p = p if p.is_dir() else p.parent
    cfg = p / "config.json"
    if cfg.exists():
        try:
            c = json.loads(cfg.read_text())
            text = c.get("text_config", c) if isinstance(c.get("text_config"), dict) else c
            qc = c.get("quantization_config") or text.get("quantization_config") or {}
            bs = qc.get("weight_block_size")
            if isinstance(bs, (list, tuple)) and len(bs) == 2:
                return int(bs[0]), int(bs[1])
        except (OSError, json.JSONDecodeError):
            pass
    return (128, 128)


def _config_guard(checkpoint, m: dict) -> None:
    info = config_info(checkpoint)
    if not info:
        return
    if info.get("tie_word_embeddings") is True:
        raise FormatError(
            "config.json sets tie_word_embeddings=true; this artifact needs an untied embed_tokens"
        )
    for key, want in (("hidden_size", m["d_model"]),
                      ("num_hidden_layers", m["n_layers"]),
                      ("vocab_size", m["vocab"])):
        if key in info and int(info[key]) != want:
            raise FormatError(f"config.json {key}={info[key]} != generated {want}")


def _check_checkpoint(readers, m: dict, checkpoint=None) -> None:
    layout = detect_expert_layout(readers.keys())
    expected = expected_tensor_shapes(m, layout)
    if checkpoint is not None:
        _config_guard(checkpoint, m)
    missing = sorted(name for name in expected if name not in readers)
    if missing:
        raise FormatError(
            f"checkpoint is missing {len(missing)} tensor(s), e.g. {missing[:4]}"
        )
    wrong = []
    for name, shape in expected.items():
        got = tuple(readers[name].info(name)["shape"])
        if got != shape:
            wrong.append(f"{name}: {got} != {shape}")
    if wrong:
        raise FormatError("checkpoint shape mismatch: " + "; ".join(wrong[:4]))
    # The PLE hash metadata must agree with what --emit-consts bakes into
    # src/consts.v, or the layer-1 gather indexes the wrong rows.
    base = (f"model.language_model.layers.{m['engram_layer']}.ple.ple_embedding.")
    want = dict(zip(("layer_multipliers", "ngram_heads_offsets",
                     "ngram_heads_vocab_sizes"), ple_metadata(m)))
    for suffix, expected_vals in want.items():
        name = base + suffix
        got = [int(x) for x in readers[name].tensor(name).reshape(-1)]
        if got != list(expected_vals):
            raise FormatError(
                f"PLE metadata mismatch for {suffix}: checkpoint {got[:4]}... "
                f"vs derived {list(expected_vals)[:4]}..."
            )


def check_checkpoint(checkpoint: str | Path, scale: str = "full") -> list[str]:
    """Header-only preflight: every required tensor present, correctly shaped.

    Reads only safetensors headers, so this is safe to run against the 113 GB
    checkpoint before spending an hour writing the artifact.
    """
    m = model(scale)
    try:
        readers, handles = _open_checkpoint(checkpoint)
    except (FormatError, streader.SafetensorsError) as e:
        return [str(e)]
    try:
        _check_checkpoint(readers, m, checkpoint)
    except FormatError as e:
        return [str(e)]
    finally:
        for r in handles:
            r.close()
    return []


HF_BASE = "https://huggingface.co"
HF_INDEX = "model.safetensors.index.json"


def _hf_url(repo: str, filename: str) -> str:
    return f"{HF_BASE}/{repo}/resolve/main/{filename}"


def _hf_request(url: str, start: int | None = None, end: int | None = None):
    req = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    return req


def _http_bytes(url: str, start: int | None = None, end: int | None = None) -> bytes:
    with urllib.request.urlopen(_hf_request(url, start, end), timeout=180) as r:
        if start is not None and getattr(r, "status", 206) != 206:
            raise FormatError(
                f"{url}: server ignored the Range request (status {r.status}); "
                "cannot validate headers without downloading the shard"
            )
        return r.read()


def _download(url: str, dest: Path) -> None:
    """Download to `dest.part`, then rename so an interruption leaves no shard."""
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(_hf_request(url), timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(8 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def _safetensors_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise FormatError(f"{path}: shorter than 8 bytes")
        n = struct.unpack("<Q", raw)[0]
        if n == 0 or n > 100 * 1024 * 1024:
            raise FormatError(f"{path}: implausible header length {n}")
        blob = f.read(n)
    if len(blob) != n:
        raise FormatError(f"{path}: truncated header")
    return json.loads(blob), 8 + n


def _remote_safetensors_header(url: str) -> tuple[dict, int]:
    n = struct.unpack("<Q", _http_bytes(url, 0, 7))[0]
    if n == 0 or n > 100 * 1024 * 1024:
        raise FormatError(f"{url}: implausible header length {n}")
    blob = _http_bytes(url, 8, 8 + n - 1)
    return json.loads(blob), 8 + n


def _decode_typed(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    npdt = {"F32": "<f4", "F16": "<f2", "I32": "<i4", "I64": "<i8",
            "U8": "u1", "I8": "i1"}[dtype]
    return np.frombuffer(raw, dtype=npdt).reshape(shape).copy()


def _read_header_tensor(repo: str, filename: str, header: dict, data_start: int,
                        name: str, local_dir: Path | None) -> np.ndarray:
    e = header[name]
    b0, b1 = e["data_offsets"]
    if local_dir is not None:
        with open(local_dir / filename, "rb") as f:
            f.seek(data_start + b0)
            raw = f.read(b1 - b0)
    else:
        raw = _http_bytes(_hf_url(repo, filename), data_start + b0, data_start + b1 - 1)
    if len(raw) != b1 - b0:
        raise FormatError(f"short read for {name}")
    return _decode_typed(raw, e["dtype"], tuple(e["shape"]))


def _check_hf_headers(m: dict, headers: dict[str, tuple[dict, int]],
                      weight_map: dict[str, str]) -> str:
    """Names and shapes must match the generated consts before any download."""
    layout = detect_expert_layout(weight_map)
    expected = expected_tensor_shapes(m, layout)
    missing = sorted(name for name in expected if name not in weight_map)
    if missing:
        raise FormatError(
            f"checkpoint is missing {len(missing)} tensor(s), e.g. {missing[:4]}"
        )
    wrong = []
    for name, shape in expected.items():
        fn = weight_map[name]
        got = tuple(headers[fn][0][name]["shape"])
        if got != shape:
            wrong.append(f"{name}: {got} != {shape}")
    if wrong:
        raise FormatError("checkpoint shape mismatch: " + "; ".join(wrong[:4]))
    return layout


def _pack_hf_shard(f_core, f_eng, reader, names: list[str], m: dict, d: dict,
                   sec: dict, plan: dict, prog_core, prog_eng, chunk: int, *,
                   fn: str, weight_map: dict[str, str], headers: dict,
                   repo: str, local_dir: Path | None) -> None:
    """Pack every artifact tensor that lives in one safetensors shard."""
    e = m["n_experts"]
    per = 2 * m["d_ff"]
    dtype = "q3k" if d["expert_quant"] == "q3k" else "q4"
    gu_half = _tensor_bytes(m["d_ff"] * m["d_model"], dtype)
    dn_off = 2 * gu_half

    # FP8 weights may have their scale tensor in a different shard (the PLE
    # embedding's single scale lives in shard 1 while shards 2..11 hold rows).
    for name in names:
        if reader.dtype_of(name) != streader.F8_E4M3:
            continue
        sc = _global_scale_name(name, weight_map)
        if sc is None:
            raise FormatError(f"FP8 tensor {name!r} has no *_scale_inv/_scale tensor")
        if sc not in reader.header:
            owner = weight_map[sc]
            hdr, ds = headers[owner]
            reader.set_scale_override(
                sc, _read_header_tensor(repo, owner, hdr, ds, sc, local_dir))

    for name in names:
        if name in plan:
            kind, layer, field = plan[name]
            if kind == "dense":
                offs, _ = dense_layout(m)
                r, c, dt, soa = _spec_of_dense(m, layer, field)
                off = sec["dense"][0] + offs[(layer, field)]
                if field == "qsa_q":
                    mat = reader.read_rows(name, 0, r)[qproj_row_order(m)]
                    fnr = lambda r0, n, mat=mat: mat[r0:r0 + n]
                else:
                    fnr = lambda r0, n: reader.read_rows(name, r0, n)
                _place(f_core, off, r, c, dt, soa, fnr, prog=prog_core, chunk=chunk)
            elif kind == "shared":
                sh = shared_layout(m)
                r, c, dt, soa = _spec_of_shared(m, field)
                off = sec["shared"][0] + layer * sh["stride"] + sh[field]
                _place(f_core, off, r, c, dt, soa,
                       lambda r0, n: reader.read_rows(name, r0, n), prog=prog_core, chunk=chunk)
            elif kind == "lmhead":
                _place(f_core, sec["lmhead"][0], m["vocab"], m["d_model"], "q4", True,
                       lambda r0, n: reader.read_rows(name, r0, n), prog=prog_core, chunk=chunk)
            elif kind == "embed":
                _place(f_core, sec["embed"][0], m["vocab"], m["d_model"], "q4", False,
                       lambda r0, n: reader.read_rows(name, r0, n), prog=prog_core, chunk=chunk)
            continue
        if name.endswith(".mlp.experts.gate_up_proj"):
            layer = int(name.split(".layers.")[1].split(".")[0])
            for x in range(e):
                base = sec["experts"][0] + (layer * e + x) * d["expert_stride"]
                _place(f_core, base, per, m["d_model"], dtype, False,
                       lambda r0, n, x=x: reader.read_rows(name, x * per + r0, n, m["d_model"]),
                       prog=prog_core, chunk=chunk)
            continue
        if name.endswith(".mlp.experts.down_proj"):
            layer = int(name.split(".layers.")[1].split(".")[0])
            for x in range(e):
                base = sec["experts"][0] + (layer * e + x) * d["expert_stride"] + dn_off
                _place(f_core, base, m["d_model"], m["d_ff"], dtype, False,
                       lambda r0, n, x=x: reader.read_rows(name, x * m["d_model"] + r0, n, m["d_ff"]),
                       prog=prog_core, chunk=chunk)
            continue
        m2 = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
                      r"(gate|up|down)_proj\.weight$", name)
        if m2:
            layer, x, kind = int(m2.group(1)), int(m2.group(2)), m2.group(3)
            base = sec["experts"][0] + (layer * e + x) * d["expert_stride"]
            if kind == "down":
                off, nr, nc = dn_off, m["d_model"], m["d_ff"]
            else:
                off = 0 if kind == "gate" else gu_half
                nr, nc = m["d_ff"], m["d_model"]
            _place(f_core, base + off, nr, nc, dtype, False,
                   lambda r0, n, name=name: reader.read_rows(name, r0, n),
                   prog=prog_core, chunk=chunk)
            continue
        if "ngram_embedding.shard_" in name and name.endswith(".weight"):
            p = int(name.split("shard_")[1].split(".")[0])
            rows = m["engram_rows_per_part"]
            bpr = d["engram_bytes_per_row"]
            _place(f_eng, p * rows * bpr, rows, m["engram_dim"], "q4", False,
                   lambda r0, n: reader.read_rows(name, r0, n), prog=prog_eng, chunk=chunk)


def _spec_of_dense(m: dict, layer: int, field: str) -> tuple[int, int, str, bool]:
    for l, name, shape, dt in dense_specs(m):
        if l == layer and name == field:
            r, c = _rows_cols(shape)
            return r, c, dt, dt == "q4"
    raise FormatError(f"no dense spec for {field} layer {layer}")


def _spec_of_shared(m: dict, field: str) -> tuple[int, int, str, bool]:
    shape, dt = shared_specs(m)[field]
    r, c = _rows_cols(shape)
    return r, c, dt, dt == "q4"


def _hf_plan(m: dict) -> dict[str, tuple[str, int, str]]:
    plan: dict[str, tuple[str, int, str]] = {}
    for l, name, _shape, _dt in dense_specs(m):
        plan[checkpoint_name(l, name, m)] = ("dense", l, name)
    for l in range(m["n_layers"]):
        for name in shared_specs(m):
            plan[shared_name(l, name)] = ("shared", l, name)
    plan["lm_head.weight"] = ("lmhead", -1, "")
    plan["model.language_model.embed_tokens.weight"] = ("embed", -1, "")
    return plan


def pack_hf(repo: str, outdir: str | Path, scale: str = "full", *,
            expert_quant: str = "q4", chunk_rows: int = 8192,
            keep_shards: bool = False, shard_limit: int | None = None) -> dict:
    """Pack straight from a HF repo (or a local shard directory) one shard at a time.

    Downloads config.json + the index + each safetensors header first and
    validates names/shapes (and the PLE metadata values, via ranged reads)
    before touching the multi-GB artifacts.  Shards are fetched one at a time,
    packed, then deleted; `.pack_progress.json` makes an interrupted run resume
    at the shard it stopped on.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    local = Path(repo)
    local_dir = local if local.is_dir() else None
    src_dir = outdir / "_hf_src"
    src_dir.mkdir(exist_ok=True)
    shard_dir = outdir / "_shards"
    shard_dir.mkdir(exist_ok=True)

    m = model(scale)
    m["expert_quant"] = expert_quant
    d = derive(m)
    sec = layout(d)

    # ---- config.json (optional) ----
    if local_dir is not None:
        if (local_dir / "config.json").exists():
            shutil.copyfile(local_dir / "config.json", src_dir / "config.json")
    else:
        try:
            _download(_hf_url(repo, "config.json"), src_dir / "config.json")
        except Exception:  # 404 or offline: theta falls back to the header default
            pass
    rope_theta = float(config_info(src_dir).get("rope_theta", 0.0) or 0.0)

    # ---- index -> weight_map ----
    if local_dir is not None:
        idx = local_dir / HF_INDEX
        if idx.exists():
            weight_map = json.loads(idx.read_text())["weight_map"]
        else:
            hdr, _ = _safetensors_header(local_dir / "model.safetensors")
            weight_map = {n: "model.safetensors" for n in hdr}
    else:
        try:
            _download(_hf_url(repo, HF_INDEX), src_dir / HF_INDEX)
            weight_map = json.loads((src_dir / HF_INDEX).read_text())["weight_map"]
        except Exception:
            hdr, _ = _remote_safetensors_header(_hf_url(repo, "model.safetensors"))
            weight_map = {n: "model.safetensors" for n in hdr}
    files = sorted(set(weight_map.values()))

    # ---- headers: names/shapes before any big download ----
    headers: dict[str, tuple[dict, int]] = {}
    for fn in files:
        if local_dir is not None:
            headers[fn] = _safetensors_header(local_dir / fn)
        else:
            headers[fn] = _remote_safetensors_header(_hf_url(repo, fn))
    expert_layout = _check_hf_headers(m, headers, weight_map)

    plan = _hf_plan(m)
    by_shard: dict[str, list[str]] = {}
    for name, fn in weight_map.items():
        if name in plan or _is_artifact_tensor_name(name):
            by_shard.setdefault(fn, []).append(name)
    needed = set(by_shard)
    skippable = [fn for fn in files if fn not in needed]

    # ---- PLE metadata values (tiny ranged reads) ----
    base = f"model.language_model.layers.{m['engram_layer']}.ple.ple_embedding."
    want = dict(zip(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"),
                    ple_metadata(m)))
    for suffix, expected in want.items():
        name = base + suffix
        fn = weight_map[name]
        got = [int(x) for x in _read_header_tensor(repo, fn, headers[fn][0], headers[fn][1],
                                                   name, local_dir).reshape(-1)]
        if got != list(expected):
            raise FormatError(f"PLE metadata mismatch for {suffix}")

    # ---- disk guard (artifacts + the largest shard + slack) ----
    if local_dir is None:
        shard_guess = max(1 << 30, d["total_bytes"] // max(1, len(files)) + (1 << 30))
        need = d["total_bytes"] + d["engram_bytes"] + shard_guess + (2 << 30)
        free = shutil.disk_usage(outdir).free
        if free < need:
            raise FormatError(
                f"need {need / 2**30:.1f} GiB free under {outdir}, have {free / 2**30:.1f} GiB"
            )

    # ---- artifacts + resume state ----
    core = outdir / "qwen4_core.q4e"
    eng = outdir / "qwen4_engram.bin"
    state_path = outdir / ".pack_progress.json"
    state = {"repo": str(repo), "scale": scale, "expert_quant": expert_quant, "done": []}
    resume_ok = False
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text())
        except json.JSONDecodeError:
            prev = {}
        if (prev.get("repo") == str(repo) and prev.get("scale") == scale
                and prev.get("expert_quant") == expert_quant):
            state = prev
            resume_ok = True
            print(f"resuming: {len(state['done'])}/{len(files)} shards already packed")
    done = set(state["done"])
    skipped_now = [fn for fn in skippable if fn not in done]
    if skipped_now:
        done.update(skipped_now)
        state["done"] = sorted(done)
        tmp = state_path.with_name(state_path.name + ".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(state_path)
        print(f"skipping {len(skipped_now)} shard(s) with no needed tensors "
              f"(vision/MTP/scale-only)", flush=True)
    # An artifact without a matching progress file may belong to another repo or
    # quant; never trust its contents.
    fresh = (not resume_ok or not core.exists()
             or core.stat().st_size != d["total_bytes"])
    f_core = open(core, "r+b" if not fresh else "wb")
    f_eng = open(eng, "r+b" if not fresh else "wb")
    try:
        if fresh:
            f_core.truncate(d["total_bytes"])
            f_eng.truncate(d["engram_bytes"])
        f_core.seek(0)
        f_core.write(_pack_header(_build_header(m, d, sec, 0, rope_theta)))

        print(f"packing {repo} -> {outdir}: {len(files)} shards ({len(by_shard)} needed), "
              f"experts {expert_layout}, core {d['total_bytes'] / 2**30:.2f} GiB, "
              f"engram {d['engram_bytes'] / 2**30:.2f} GiB", flush=True)
        prog_core = _Progress(d["total_bytes"] - HEADER_BYTES, "core")
        prog_eng = _Progress(d["engram_bytes"], "engram")
        bs = weight_block_size(src_dir)

        for i, fn in enumerate(files):
            if fn in done:
                continue
            path = (local_dir / fn) if local_dir is not None else (shard_dir / fn)
            if local_dir is None and not path.exists():
                print(f"  [{i + 1}/{len(files)}] fetching {fn}", flush=True)
                _download(_hf_url(repo, fn), path)
            reader = streader.SafetensorsReader(path, weight_block_size=bs)
            try:
                _pack_hf_shard(f_core, f_eng, reader, by_shard.get(fn, []), m, d, sec,
                               plan, prog_core, prog_eng, chunk_rows, fn=fn,
                               weight_map=weight_map, headers=headers, repo=repo,
                               local_dir=local_dir)
            finally:
                reader.close()
            f_core.flush()
            f_eng.flush()
            os.fsync(f_core.fileno())
            os.fsync(f_eng.fileno())
            if local_dir is None and not keep_shards:
                path.unlink(missing_ok=True)
            done.add(fn)
            state["done"] = sorted(done)
            tmp = state_path.with_name(state_path.name + ".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(state_path)
            if shard_limit is not None and len(done) >= shard_limit:
                print(f"  stopped after {len(done)} shard(s) (test hook)", flush=True)
                prog_core.finish()
                prog_eng.finish()
                return {"partial": True, "done": len(done)}
    finally:
        f_core.close()
        f_eng.close()

    # Final header (rope_theta/CRC) once every shard is in place.
    with open(core, "r+b") as f:
        f.seek(0)
        f.write(_pack_header(_build_header(m, d, sec, 0, rope_theta)))
        f.flush()
        os.fsync(f.fileno())

    prog_core.finish()
    prog_eng.finish()
    problems = verify(outdir)
    if problems:
        raise FormatError("packed artifact failed verification: " + "; ".join(problems))
    manifest = _manifest(m, d, sec, scale, sparse=False, no_core=False,
                         source=f"hf:{repo}", rope_theta=rope_theta)
    (outdir / "repack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def inspect_hf(repo: str, cache_dir: str | Path = "build/hf_meta",
               scale: str = "full") -> dict:
    """Metadata-only report: layout, dtypes, scales and skippable shards.

    Downloads config.json, the index and each shard's header (ranged), never a
    weight shard.  This is the preflight to run before the 60 GB pack.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    local = Path(repo)
    local_dir = local if local.is_dir() else None

    if local_dir is not None and (local_dir / "config.json").exists():
        shutil.copyfile(local_dir / "config.json", cache / "config.json")
    elif local_dir is None:
        try:
            _download(_hf_url(repo, "config.json"), cache / "config.json")
        except Exception:
            pass

    if local_dir is not None:
        idx = local_dir / HF_INDEX
        weight_map = json.loads(idx.read_text())["weight_map"]
    else:
        try:
            _download(_hf_url(repo, HF_INDEX), cache / HF_INDEX)
            weight_map = json.loads((cache / HF_INDEX).read_text())["weight_map"]
        except Exception:
            hdr, _ = _remote_safetensors_header(_hf_url(repo, "model.safetensors"))
            weight_map = {n: "model.safetensors" for n in hdr}
    files = sorted(set(weight_map.values()))

    headers: dict[str, tuple[dict, int]] = {}
    for fn in files:
        headers[fn] = (_safetensors_header(local_dir / fn) if local_dir is not None
                       else _remote_safetensors_header(_hf_url(repo, fn)))

    m = model(scale)
    layout = _check_hf_headers(m, headers, weight_map)
    expected = expected_tensor_shapes(m, layout)
    names = set(weight_map)

    dt_hist: collections.Counter = collections.Counter()
    fp8: list[str] = []
    missing_scales: list[str] = []
    cross_shard_scales: list[tuple[str, str]] = []
    for n in expected:
        fn = weight_map[n]
        dt = headers[fn][0][n]["dtype"]
        dt_hist[dt] += 1
        if dt == streader.F8_E4M3:
            fp8.append(n)
            sc = _global_scale_name(n, names)
            if sc is None:
                missing_scales.append(n)
            elif weight_map[sc] != fn:
                cross_shard_scales.append((n, weight_map[sc]))

    needed = {weight_map[n] for n in expected}
    skippable = [fn for fn in files if fn not in needed]

    ple = next(n for n in expected if n.endswith("ngram_embedding.shard_0.weight"))
    ple_scale_name = _global_scale_name(ple, names)
    ple_info = {"tensor_dtype": headers[weight_map[ple]][0][ple]["dtype"]}
    if ple_scale_name:
        sfn = weight_map[ple_scale_name]
        e = headers[sfn][0][ple_scale_name]
        ple_info.update(scale_name=ple_scale_name, scale_dtype=e["dtype"],
                        scale_shape=e["shape"], scale_shard=sfn)

    return {
        "repo": str(repo), "files": files, "n_tensors": len(weight_map),
        "layout": layout, "block_size": weight_block_size(cache),
        "rope_theta": config_info(cache).get("rope_theta"),
        "dtype_hist": dict(dt_hist), "fp8_tensors": len(fp8),
        "missing_scales": missing_scales, "cross_shard_scales": cross_shard_scales,
        "needed_shards": len(needed), "skippable_shards": skippable,
        "ple": ple_info,
    }


def print_hf_report(r: dict) -> None:
    print(f"repo {r['repo']}: {len(r['files'])} shards, {r['n_tensors']} tensors")
    print(f"  experts layout : {r['layout']}")
    print(f"  block size     : {r['block_size'][0]}x{r['block_size'][1]}")
    print(f"  rope_theta     : {r['rope_theta']}")
    print(f"  artifact dtypes: {r['dtype_hist']}  (FP8 tensors: {r['fp8_tensors']})")
    print(f"  PLE engram     : {r['ple']}")
    print(f"  shards needed  : {r['needed_shards']}/{len(r['files'])}")
    print(f"  skippable      : {len(r['skippable_shards'])} {r['skippable_shards'][:6]}")
    if r["missing_scales"]:
        print(f"  MISSING SCALES : {len(r['missing_scales'])} e.g. {r['missing_scales'][:3]}")
    if r["cross_shard_scales"]:
        print(f"  cross-shard scales: {len(r['cross_shard_scales'])} "
              f"e.g. {r['cross_shard_scales'][:3]}")


def _rows_reader(readers):
    def rows(name: str, start: int, count: int, cols: int | None = None) -> np.ndarray:
        try:
            r = readers[name]
        except KeyError:
            raise FormatError(f"checkpoint is missing {name}") from None
        return r.read_rows(name, start, count, cols)
    return rows


def _pack_dense(f, m: dict, sec: dict, readers, chunk: int, prog=None) -> None:
    offs, _ = dense_layout(m)
    rows = _rows_reader(readers)
    for l, name, shape, dt in dense_specs(m):
        r, c = _rows_cols(shape)
        src = checkpoint_name(l, name, m)
        if name == "qsa_q":
            mat = rows(src, 0, r)[qproj_row_order(m)]
            fn = lambda r0, n, mat=mat: mat[r0:r0 + n]
        else:
            fn = lambda r0, n, src=src: rows(src, r0, n)
        _place(f, sec["dense"][0] + offs[(l, name)], r, c, dt, dt == "q4",
               fn, prog=prog, chunk=chunk)


def _pack_shared(f, m: dict, sec: dict, readers, chunk: int, prog=None) -> None:
    sh = shared_layout(m)
    rows = _rows_reader(readers)
    for l in range(m["n_layers"]):
        base = sec["shared"][0] + l * sh["stride"]
        for name, (shape, dt) in shared_specs(m).items():
            r, c = _rows_cols(shape)
            src = shared_name(l, name)
            _place(f, base + sh[name], r, c, dt, dt == "q4",
                   lambda r0, n, src=src: rows(src, r0, n), prog=prog, chunk=chunk)


def _pack_lmhead_embed(f, m: dict, sec: dict, readers, chunk: int, prog=None) -> None:
    rows = _rows_reader(readers)
    lm = "lm_head.weight"
    _place(f, sec["lmhead"][0], m["vocab"], m["d_model"], "q4", True,
           lambda r0, n: rows(lm, r0, n), prog=prog, chunk=chunk)
    emb = "model.language_model.embed_tokens.weight"
    _place(f, sec["embed"][0], m["vocab"], m["d_model"], "q4", False,
           lambda r0, n: rows(emb, r0, n), prog=prog, chunk=chunk)


def _pack_experts(f, m: dict, d: dict, sec: dict, readers, chunk: int, prog=None) -> None:
    rows = _rows_reader(readers)
    per = 2 * m["d_ff"]
    eq = d["expert_quant"]
    dtype = "q3k" if eq == "q3k" else "q4"
    gu_half = _tensor_bytes(m["d_ff"] * m["d_model"], dtype)
    dn_off = 2 * gu_half
    layout = detect_expert_layout(readers.keys())
    for l in range(m["n_layers"]):
        for e in range(m["n_experts"]):
            base = sec["experts"][0] + (l * m["n_experts"] + e) * d["expert_stride"]
            if layout == "fused":
                gu, dn = experts_names(l)
                _place(f, base, per, m["d_model"], dtype, False,
                       lambda r0, n, e=e, gu=gu: rows(gu, e * per + r0, n, m["d_model"]),
                       prog=prog, chunk=chunk)
                _place(f, base + dn_off, m["d_model"], m["d_ff"], dtype, False,
                       lambda r0, n, e=e, dn=dn: rows(dn, e * m["d_model"] + r0, n, m["d_ff"]),
                       prog=prog, chunk=chunk)
            else:
                names = _expert_names(l, e)
                for kind, off, nr, nc in (("gate", 0, m["d_ff"], m["d_model"]),
                                          ("up", gu_half, m["d_ff"], m["d_model"]),
                                          ("down", dn_off, m["d_model"], m["d_ff"])):
                    name = names[kind]
                    _place(f, base + off, nr, nc, dtype, False,
                           lambda r0, n, name=name: rows(name, r0, n), prog=prog, chunk=chunk)


def _pack_engram(f, m: dict, d: dict, readers, chunk: int, prog=None) -> None:
    rows = _rows_reader(readers)
    dim = m["engram_dim"]
    per = m["engram_rows_per_part"]
    bpr = d["engram_bytes_per_row"]
    for p in range(m["engram_parts"]):
        name = engram_name(m["engram_layer"], p)
        _place(f, p * per * bpr, per, dim, "q4", False,
               lambda r0, n, name=name: rows(name, r0, n), prog=prog, chunk=chunk)


def pack_checkpoint(outdir: str | Path, checkpoint: str | Path, scale: str = "full",
                    *, chunk_rows: int = 8192, expert_quant: str = "q4") -> dict:
    """Pack a HF safetensors checkpoint into `qwen4_core.q4e` + `qwen4_engram.bin`.

    Only this path ever quantises real weights.  GPU sections (`dense`,
    `shared`, `lmhead`) are written SoA, the routed experts and `embed_tokens`
    stay AoS, and `q_proj` is de-interleaved to `[q | gate]`.  `expert_quant`
    selects Q4_0 (default) or Q3_K for the routed-expert section.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    m = model(scale)
    m["expert_quant"] = expert_quant
    d = derive(m)
    sec = layout(d)
    rope_theta = float(config_info(checkpoint).get("rope_theta", 0.0) or 0.0)
    readers, handles = _open_checkpoint(checkpoint)
    core = outdir / "qwen4_core.q4e"
    eng = outdir / "qwen4_engram.bin"
    n_tensors = len(expected_tensor_shapes(m))
    print(f"packing {n_tensors} tensors ({d['expert_quant']} experts) -> {outdir}", flush=True)
    if rope_theta > 0.0:
        print(f"  rope_theta {rope_theta} (from config.json)", flush=True)
    prog_core = _Progress(d["total_bytes"] - HEADER_BYTES, "core")
    prog_eng = _Progress(d["engram_bytes"], "engram")
    try:
        _check_checkpoint(readers, m, checkpoint)
        try:
            with open(core, "wb") as f:
                f.truncate(d["total_bytes"])
                f.seek(0)
                f.write(_pack_header(_build_header(m, d, sec, 0, rope_theta)))
                _pack_dense(f, m, sec, readers, chunk_rows, prog_core)
                _pack_shared(f, m, sec, readers, chunk_rows, prog_core)
                _pack_lmhead_embed(f, m, sec, readers, chunk_rows, prog_core)
                _pack_experts(f, m, d, sec, readers, chunk_rows, prog_core)
            with open(eng, "wb") as f:
                f.truncate(d["engram_bytes"])
                _pack_engram(f, m, d, readers, chunk_rows, prog_eng)
        except BaseException:
            core.unlink(missing_ok=True)
            eng.unlink(missing_ok=True)
            raise
    finally:
        for r in handles:
            r.close()
    prog_core.finish()
    prog_eng.finish()

    problems = verify(outdir)
    if problems:
        raise FormatError("packed artifact failed verification: " + "; ".join(problems))
    manifest = _manifest(m, d, sec, scale, sparse=False, no_core=False,
                         source=f"checkpoint:{Path(checkpoint)}", rope_theta=rope_theta)
    (outdir / "repack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------

def verify_soa_plan(m: dict) -> list[str]:
    """Every GPU Q4_0 tensor must be usable by a 16-byte LDG.128.

    The kernels compute `qs + row*nb*16 + b*16`, so a tensor whose intra-section
    offset is not 16-byte aligned would fault on `sm_61`.  This is also the
    invariant that makes the SoA transform byte-count neutral.
    """
    problems: list[str] = []
    offs, _ = dense_layout(m)
    for l, name, shape, dt in dense_specs(m):
        if dt == "q4" and offs[(l, name)] % SOA_ALIGN:
            problems.append(f"dense[{l}].{name} offset {offs[(l, name)]} not {SOA_ALIGN}-aligned")
    sh = shared_layout(m)
    for name, (shape, dt) in shared_specs(m).items():
        if dt == "q4" and sh[name] % SOA_ALIGN:
            problems.append(f"shared.{name} offset {sh[name]} not {SOA_ALIGN}-aligned")
    return problems


def _model_for_header(h: dict) -> dict | None:
    for name in SCALES:
        m = model(name)
        if (m["n_layers"], m["d_model"], m["vocab"]) == (h["n_layers"], h["d_model"], h["vocab"]):
            return m
    return None


def verify(outdir: str | Path) -> list[str]:
    outdir = Path(outdir)
    problems: list[str] = []
    core = outdir / "qwen4_core.q4e"
    h: dict | None = None

    if not core.exists():
        problems.append(f"missing {core.name}")
    else:
        try:
            h = read_header(core)
        except FormatError as e:
            problems.append(str(e))
        if h is not None:
            size = core.stat().st_size
            if size != h["total_bytes"]:
                problems.append(f"core size {size} != total_bytes {h['total_bytes']}")
            if h["expert_stride"] % ALIGN:
                problems.append(f"expert_stride {h['expert_stride']} not {ALIGN}-aligned")
            if h["expert_bytes"] > h["expert_stride"]:
                problems.append("expert payload larger than stride")
            prev_end = ALIGN
            for name in SECTION_NAMES:
                off, ln = h[f"sec_{name}_off"], h[f"sec_{name}_len"]
                if off % ALIGN:
                    problems.append(f"{name}: offset {off} not {ALIGN}-aligned")
                if ln % ALIGN:
                    problems.append(f"{name}: length {ln} not {ALIGN}-aligned")
                if off < prev_end:
                    problems.append(f"{name}: overlaps previous section")
                if off + ln > h["total_bytes"]:
                    problems.append(f"{name}: extends past end of file")
                prev_end = off + ln
            want_experts = h["n_layers"] * h["n_experts"] * h["expert_stride"]
            if h["sec_experts_len"] != want_experts:
                problems.append(f"experts section {h['sec_experts_len']} != {want_experts}")
            if h["engram_dim"] % q4format.BLOCK:
                problems.append("engram_dim is not a whole number of Q4_0 blocks")
            elif h["engram_bpr"] != q4format.q4_bytes(h["engram_dim"]):
                problems.append(f"engram bpr {h['engram_bpr']} != {q4format.q4_bytes(h['engram_dim'])}")

            m = _model_for_header(h)
            if m is not None:
                problems += verify_soa_plan(m)
                dd = derive(m)
                if h["expert_bytes"] not in (dd["expert_q4_bytes"], dd["expert_q3k_bytes"]):
                    problems.append(f"expert_bytes {h['expert_bytes']} is neither Q4_0 nor Q3_K")
                if h["expert_stride"] != align_up(h["expert_bytes"]):
                    problems.append(
                        f"expert_stride {h['expert_stride']} != align_up({h['expert_bytes']})"
                    )
                _, dense_total = dense_layout(m)
                if h["sec_dense_len"] != dense_total:
                    problems.append(
                        f"dense section {h['sec_dense_len']} != planned {dense_total}"
                    )
                stride = shared_layout(m)["stride"]
                want_shared = align_up(stride * m["n_layers"])
                if h["sec_shared_len"] != want_shared:
                    problems.append(
                        f"shared section {h['sec_shared_len']} != {stride} * {m['n_layers']} (aligned)"
                    )

    eng = outdir / "qwen4_engram.bin"
    if not eng.exists():
        problems.append(f"missing {eng.name}")
    elif h is None:
        if eng.stat().st_size == 0:
            problems.append(f"{eng.name} is empty")
    else:
        want = h["engram_rows"] * h["engram_bpr"]
        if eng.stat().st_size != want:
            problems.append(f"engram size {eng.stat().st_size} != rows*bpr {want}")
    return problems


# --------------------------------------------------------------------------
# Gate 0.0
# --------------------------------------------------------------------------

def closure(declared_total: float = HUB_TOTAL_PARAMS, scale: str = "full") -> dict:
    p = model(scale)["params"]
    text = sum(v for k, v in p.items() if k not in ("mtp", "vision"))
    stripped = p.get("mtp", 0) + p.get("vision", 0)
    total = text + stripped
    d = derive(model(scale))
    return dict(text=text, stripped=stripped, total=total,
                declared=declared_total, residual=declared_total - total,
                dense_mib=d["dense_len"] / MiB,
                fixed_mib=d["fixed_bytes"] / MiB,
                ok=abs(declared_total - total) <= 1)


def print_closure(c: dict) -> None:
    print(f"{'component':<22}{'params':>18}")
    print("-" * 40)
    for label, n in (("text model", c["text"]), ("vision + MTP (stripped)", c["stripped"]),
                     ("sum", c["total"]), ("Hub total", int(c["declared"]))):
        print(f"{label:<22}{n:>18,}")
    print("-" * 40)
    print(f"residual {c['residual']:+.0f}")
    print(f"dense spine  {c['dense_mib']:.1f} MiB")
    print(f"fixed VRAM   {c['fixed_mib']:.1f} MiB  (before any expert cache)")
    print("GATE 0.0: " + ("PASS" if c["ok"] else "FAIL"))


def budget(d: dict, free_mib: int) -> dict:
    slab = free_mib - 64
    cache = slab - d["fixed_bytes"] / MiB
    return dict(slab_mib=slab, cache_mib=cache,
                slots=int(max(0.0, cache) / (d["expert_stride"] / MiB)))


def idx_k_bytes_for(ctx: int, m: dict) -> int:
    """Indexer K-cache at an arbitrary context: one 128-dim key per group."""
    n_groups = (ctx + m["indexer_ratio"] - 1) // m["indexer_ratio"]
    return (m["n_blocks"] * m["qsa_per_block"]) * n_groups * m["indexer_head_dim"] * 4


def kv_bytes_for(ctx: int, q4: bool, m: dict) -> int:
    layers = m["n_blocks"] * m["qsa_per_block"]
    per_tok = 2 * m["qsa_hkv"] * m["qsa_head_dim"]
    bpb = 18 / 32 if q4 else 34 / 32
    return int(layers * ctx * per_tok * bpb)


def fixed_at(ctx: int, q4: bool, scale: str = "full") -> int:
    """Fixed VRAM at a given context. Both KV and the indexer cache scale with
    ctx; the generated fixed_bytes only holds the reference (max_ctx) slice."""
    m = model(scale)
    d = derive(m)
    return (int(d["fixed_bytes"]) - d["kv_bytes"] - d["indexer_k_bytes"]
            + kv_bytes_for(ctx, q4, m) + idx_k_bytes_for(ctx, m))


# Highest context first; Q4_0 KV only at the 4k tier.
LADDER = ((32768, False), (16384, False), (8192, False), (4096, True))


def ladder(scale: str = "full") -> list[dict]:
    out = []
    for ctx, q4 in LADDER:
        f = fixed_at(ctx, q4, scale)
        out.append(dict(ctx=ctx, q4=q4, fixed_mib=f / MiB, need_mib=f / MiB + 64.0))
    return out


# --------------------------------------------------------------------------
# constant headers
# --------------------------------------------------------------------------

def render_layout(m: dict) -> str:
    """Emit intra-section byte offsets as flat int arrays.

    V 0.5.3 treats an array of struct literals as *code*, so a
    `pub const dense_layer = [DenseOffsets{...}, ...]` triggers
    "all definitions must occur before code in script mode" and breaks every
    following const.  A plain int-array const is a definition, so we index it
    as `dense_qsa_q[l]` (cast to u64 at the use site) instead.
    """
    offs, total = dense_layout(m)
    sh = shared_layout(m)
    n = m["n_layers"]
    lines = [
        "// GENERATED by tools/repack.py --emit-consts. Do not edit.",
        "// Intra-section byte offsets for the full-scale dense spine.",
        "// Flat int arrays (one per tensor field); index with [layer].",
        "module main",
        "",
    ]
    for f in _DENSE_FIELDS:
        vals = ", ".join(str(offs.get((l, f), 0)) for l in range(n))
        lines.append(f"pub const dense_{f} = [{vals}]")
    lines.append("")
    lines.append(f"pub const final_hc_norm = {offs[(-1, 'final_hc_norm')]}")
    lines.append(f"pub const final_hc_down = {offs[(-1, 'final_hc_down')]}")
    lines.append(f"pub const final_hc_up = {offs[(-1, 'final_hc_up')]}")
    lines.append("")
    lines.append(f"pub const shared_layer_bytes = {sh['stride']}")
    for name in ("gate", "up", "down", "gate_scale"):
        lines.append(f"pub const shared_{name}_off = {sh[name]}")
    lines.append(f"pub const dense_plan_bytes = {total}")
    return "\n".join(lines) + "\n"


def emit_consts(out_dir: str | Path | None = None, scale: str = "full") -> tuple[Path, Path]:
    base = Path(out_dir) if out_dir else REPO
    m = model(scale)
    d = derive(m)

    pairs = [
        ("qwen4_version", "QWEN4_VERSION", HEADER_VERSION),
        ("n_layers", "QWEN4_N_LAYERS", m["n_layers"]),
        ("n_blocks", "QWEN4_N_BLOCKS", m["n_blocks"]),
        ("gdn_per_block", "QWEN4_GDN_PER_BLOCK", m["gdn_per_block"]),
        ("qsa_per_block", "QWEN4_QSA_PER_BLOCK", m["qsa_per_block"]),
        ("d_model", "QWEN4_D_MODEL", m["d_model"]),
        ("vocab", "QWEN4_VOCAB", m["vocab"]),
        ("n_experts", "QWEN4_N_EXPERTS", m["n_experts"]),
        ("top_k", "QWEN4_TOP_K", m["top_k"]),
        ("d_ff", "QWEN4_D_FF", m["d_ff"]),
        ("gdn_hv", "QWEN4_GDN_HV", m["gdn_hv"]),
        ("gdn_hk", "QWEN4_GDN_HK", m["gdn_hk"]),
        ("gdn_head_dim", "QWEN4_GDN_HEAD_DIM", m["gdn_head_dim"]),
        ("gdn_conv_k", "QWEN4_GDN_CONV_K", m["gdn_conv_k"]),
        ("qsa_hq", "QWEN4_QSA_HQ", m["qsa_hq"]),
        ("qsa_hkv", "QWEN4_QSA_HKV", m["qsa_hkv"]),
        ("qsa_head_dim", "QWEN4_QSA_HEAD_DIM", m["qsa_head_dim"]),
        ("qsa_rope_permille", "QWEN4_QSA_ROPE_PERMILLE", m["qsa_rope_permille"]),
        ("indexer_heads", "QWEN4_INDEXER_HEADS", m["indexer_heads"]),
        ("indexer_head_dim", "QWEN4_INDEXER_HEAD_DIM", m["indexer_head_dim"]),
        ("indexer_ratio", "QWEN4_INDEXER_RATIO", m["indexer_ratio"]),
        ("indexer_budget", "QWEN4_INDEXER_BUDGET", m["indexer_budget"]),
        ("hc_streams", "QWEN4_HC_STREAMS", m["hc_streams"]),
        ("hc_lowrank", "QWEN4_HC_LOWRANK", m["hc_lowrank"]),
        ("max_ctx", "QWEN4_MAX_CTX", m["max_ctx"]),
        ("expert_params", "QWEN4_EXPERT_PARAMS", d["expert_params"]),
        ("expert_bytes", "QWEN4_EXPERT_BYTES", d["expert_bytes"]),
        ("expert_stride", "QWEN4_EXPERT_STRIDE", d["expert_stride"]),
        ("dense_bytes", "QWEN4_DENSE_BYTES", d["dense_len"]),
        ("shared_bytes", "QWEN4_SHARED_BYTES", d["shared_len"]),
        ("lmhead_bytes", "QWEN4_LMHEAD_BYTES", d["lmhead_len"]),
        ("embed_bytes", "QWEN4_EMBED_BYTES", d["embed_len"]),
        ("experts_bytes", "QWEN4_EXPERTS_BYTES", d["experts_len"]),
        ("gdn_state_bytes", "QWEN4_GDN_STATE_BYTES", d["gdn_state_bytes"]),
        ("conv_state_bytes", "QWEN4_CONV_STATE_BYTES", d["conv_state_bytes"]),
        ("ple_conv_bytes", "QWEN4_PLE_CONV_BYTES", d["ple_conv_bytes"]),
        ("engram_layer", "QWEN4_ENGRAM_LAYER", m["engram_layer"]),
        ("ngram_heads", "QWEN4_NGRAM_HEADS", m["ngram_heads"]),
        ("kv_bytes", "QWEN4_KV_BYTES", d["kv_bytes"]),
        ("indexer_k_bytes", "QWEN4_INDEXER_K_BYTES", d["indexer_k_bytes"]),
        ("fixed_bytes", "QWEN4_FIXED_BYTES", int(d["fixed_bytes"])),
        ("scratch_bytes", "QWEN4_SCRATCH_BYTES", int(d["scratch_bytes"])),
        ("engram_parts", "QWEN4_ENGRAM_PARTS", m["engram_parts"]),
        ("engram_rows_per_part", "QWEN4_ENGRAM_ROWS_PER_PART", m["engram_rows_per_part"]),
        ("engram_dim", "QWEN4_ENGRAM_DIM", m["engram_dim"]),
        ("engram_rows", "QWEN4_ENGRAM_ROWS", d["engram_rows"]),
        ("engram_bpr", "QWEN4_ENGRAM_BPR", d["engram_bytes_per_row"]),
        ("engram_bytes", "QWEN4_ENGRAM_BYTES", d["engram_bytes"]),
        ("core_bytes", "QWEN4_CORE_BYTES", d["total_bytes"]),
        ("file_align", "QWEN4_FILE_ALIGN", ALIGN),
    ]

    v = ["// GENERATED by tools/repack.py --emit-consts. Do not edit.",
         "// Provenance: docs/qwen4_tensor_inventory.json (Qwen/Qwen4-35B-A3B).",
         "module main", ""]

    def vlit(n: int) -> str:
        # V's `int` is 32-bit; anything wider needs an explicit i64.
        return f"i64({n})" if n > 2_147_483_647 else str(n)

    v += [f"const {a} = {vlit(c)}" for a, _, c in pairs]
    # Q3_K expert sizes are V-only: csrc/avx2_moe.h already derives its own
    # QWEN4_EXPERT_Q3_K_BYTES macro from QWEN4_EXPERT_PARAMS.
    v += [f"const {a} = {vlit(c)}" for a, c in (
        ("expert_q3k_bytes", d["expert_q3k_bytes"]),
        ("experts_q3k_bytes", d["experts_q3k_len"]),
        ("core_q3k_bytes", d["total_q3k_bytes"]),
    )]

    mults, offsets, sizes = ple_metadata(m)
    v += [
        "",
        "// PLE n-gram hashing (Qwen4MoeTextNGramEmbedding); padded vocab = engram rows.",
        "const ple_layer_multipliers = [" + ", ".join(f"i64({x})" for x in mults) + "]",
        "const ngram_head_offsets = [" + ", ".join(f"i64({x})" for x in offsets) + "]",
        "const ngram_head_vocab_sizes = [" + ", ".join(f"i64({x})" for x in sizes) + "]",
    ]

    c = ["// GENERATED by tools/repack.py --emit-consts. Do not edit.",
         "// Provenance: docs/qwen4_tensor_inventory.json (Qwen/Qwen4-35B-A3B).",
         "#pragma once", ""]
    c += [f"#define {b} {n}u" for _, b, n in pairs]
    c += [
        "",
        "static const int64_t QWEN4_PLE_MULTIPLIERS[%d] = { %s };"
        % (len(mults), ", ".join(f"{x}LL" for x in mults)),
        "static const int64_t QWEN4_NGRAM_OFFSETS[%d] = { %s };"
        % (len(offsets), ", ".join(f"{x}LL" for x in offsets)),
        "static const int64_t QWEN4_NGRAM_VOCAB_SIZES[%d] = { %s };"
        % (len(sizes), ", ".join(f"{x}LL" for x in sizes)),
    ]
    c += ["", "#ifdef __cplusplus",
          'static_assert(QWEN4_EXPERT_STRIDE % QWEN4_FILE_ALIGN == 0u, "expert stride must be 4 KiB aligned");',
          'static_assert(QWEN4_ENGRAM_DIM % 32u == 0u, "engram row must be whole Q4_0 blocks");',
          'static_assert(QWEN4_EXPERT_BYTES <= QWEN4_EXPERT_STRIDE, "expert payload must fit its stride");',
          'static_assert(QWEN4_QSA_HQ * QWEN4_QSA_HEAD_DIM % 32u == 0u, "q width must be whole blocks");',
          "#endif", ""]

    vp, cp = base / "src" / "consts.v", base / "csrc" / "qwen4_dims.cuh"
    vp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    vp.write_text("\n".join(v))
    cp.write_text("\n".join(c))
    lp = base / "src" / "layout.v"
    if m.get("dense_plan"):
        lp.write_text(render_layout(m))
    return vp, cp


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-params", action="store_true", help="Gate 0.0")
    g.add_argument("--emit-consts", action="store_true")
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--pack", metavar="CKPT", help="pack a HF safetensors checkpoint dir/file")
    g.add_argument("--pack-hf", metavar="REPO",
                   help="shard-by-shard pack from a HF repo id or local shard dir")
    g.add_argument("--check-hf", metavar="REPO",
                   help="metadata-only report: layout, dtypes, scales, skippable shards")
    g.add_argument("--check-checkpoint", metavar="CKPT",
                   help="header-only preflight of a HF safetensors checkpoint")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--budget", action="store_true", help="VRAM plan for a given free MiB")
    g.add_argument("--ladder", action="store_true", help="fixed VRAM per context tier")
    ap.add_argument("--scale", default=None, choices=sorted(SCALES))
    ap.add_argument("--out", default=None)
    ap.add_argument("--free-mib", type=int, default=None, help="with --budget")
    ap.add_argument("--sparse", action="store_true")
    ap.add_argument("--no-core", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk-rows", type=int, default=8192)
    ap.add_argument("--expert-quant", default="q4", choices=("q4", "q3k"))
    ap.add_argument("--keep-shards", action="store_true",
                    help="with --pack-hf: keep downloaded shards")
    ap.add_argument("--cache", default="build/hf_meta", help="metadata cache for --check-hf")
    ap.add_argument("--rope-theta", type=float, default=0.0,
                    help="synthetic artifacts only; --pack reads config.json")
    ap.add_argument("--declared-total", type=float, default=HUB_TOTAL_PARAMS)
    args = ap.parse_args(argv)

    if args.check_params:
        c = closure(args.declared_total, args.scale or "full")
        print_closure(c)
        return 0 if c["ok"] else 2

    if args.ladder:
        for t in ladder(args.scale or "full"):
            print(f"ctx {t['ctx']:5d} {'Q4_0' if t['q4'] else 'Q8_0'} "
                  f"fixed {t['fixed_mib']:7.1f} MiB  need {t['need_mib']:7.1f} MiB")
        return 0

    if args.budget:
        d = derive(model(args.scale or "full"))
        frees = [args.free_mib] if args.free_mib else [1344, 1440, 1600, 1728, 1792]
        print(f"fixed {d['fixed_bytes'] / MiB:.1f} MiB, expert 1.6875 MiB")
        for f in frees:
            b = budget(d, f)
            print(f"  free {f:5d} -> slab {b['slab_mib']:4d} cache {b['cache_mib']:7.1f} "
                  f"slots {b['slots']:4d}")
        return 0

    if args.emit_consts:
        vp, cp = emit_consts(args.out, args.scale or "full")
        print(f"wrote {vp}")
        print(f"wrote {cp}")
        return 0

    if args.synthetic:
        out = Path(args.out or (REPO / "build" / "synthetic"))
        man = write_artifact(out, args.scale or "tiny", sparse=args.sparse,
                             no_core=args.no_core, seed=args.seed, force=args.force,
                             expert_quant=args.expert_quant, rope_theta=args.rope_theta)
        print(f"scale={man['scale']} experts={man['expert_quant']} "
              f"core={man['core_bytes']} engram={man['engram']['bytes']:,} -> {out}")
        return 0

    if args.pack:
        out = Path(args.out or (REPO / "build" / "full"))
        try:
            man = pack_checkpoint(out, args.pack, args.scale or "full",
                                  chunk_rows=args.chunk_rows,
                                  expert_quant=args.expert_quant)
        except (FormatError, streader.SafetensorsError) as e:
            print(f"FAIL {e}")
            return 2
        print(f"packed {man['source']} -> {out} "
              f"(core {man['core_bytes']:,} B, engram {man['engram']['bytes']:,} B)")
        return 0

    if args.check_hf:
        try:
            r = inspect_hf(args.check_hf, args.cache, args.scale or "full")
        except (FormatError, streader.SafetensorsError, OSError,
                urllib.error.URLError) as e:
            print(f"FAIL {e}")
            return 2
        print_hf_report(r)
        return 0

    if args.pack_hf:
        out = Path(args.out or (REPO / "build" / "hf"))
        try:
            man = pack_hf(args.pack_hf, out, args.scale or "full",
                          expert_quant=args.expert_quant, chunk_rows=args.chunk_rows,
                          keep_shards=args.keep_shards)
        except (FormatError, streader.SafetensorsError, OSError) as e:
            print(f"FAIL {e}")
            return 2
        if man.get("partial"):
            return 0
        print(f"packed {man['source']} -> {out} "
              f"(core {man['core_bytes']:,} B, engram {man['engram']['bytes']:,} B)")
        return 0

    if args.check_checkpoint:
        problems = check_checkpoint(args.check_checkpoint, args.scale or "full")
        if problems:
            for p in problems:
                print(f"FAIL {p}")
            return 2
        m = model(args.scale or "full")
        print(f"checkpoint OK: {len(expected_tensor_shapes(m))} tensors present, "
              "shapes and PLE metadata match the generated consts")
        info = config_info(args.check_checkpoint)
        for k, v in info.items():
            print(f"  config {k} = {v}")
        if "rope_theta" in info:
            print(f"  -> rope_theta {info['rope_theta']} is the 5th --gen argument")
        return 0

    out = Path(args.out or (REPO / "build" / "synthetic"))
    problems = verify(out)
    if problems:
        for p in problems:
            print(f"FAIL {p}")
        return 2
    print(f"OK {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
