"""Phase 1 GGUF v3 loader gates.

Two independent synthetic writers exercise `src/gguf.v` without downloading any
multi-GB artifact:

* A tiny hand-rolled GGUF v3 header writer emits one tensor of every ggml type
  the engine references, plus an MTP `blk.40.*` tensor and a routed-expert
  tensor, so we can assert the parser's type table, alignment handling, routed
  byte accounting, and PLE cross-check against `src/consts.v`.
* `gguf.GGUFWriter` (the upstream Python library) emits a small real Q8_0
  `per_layer_token_embd.weight` table; `--gguf-engram-test` reads it through the
  production `O_DIRECT` + `io_uring` ring and dumps its 16-row Q8_1 packet, which
  we compare byte-for-byte against an independent NumPy decode.
"""

import re
import struct
import subprocess
import sys

import numpy as np
import pytest

import repack

gguf = pytest.importorskip("gguf")

# ggml_type id -> (name, elements_per_block, bytes_per_block)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    30: ("BF16", 1, 2),
    2: ("Q4_0", 32, 18),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
}

# GGUF metadata value type ids
_U8, _U32, _F32, _STR, _ARR = 0, 4, 6, 8, 9
_I64 = 11


def _gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv_str(key: str, val: str) -> bytes:
    return _gstr(key) + struct.pack("<I", _STR) + _gstr(val)


def _kv_u32(key: str, val: int) -> bytes:
    return _gstr(key) + struct.pack("<I", _U32) + struct.pack("<I", val)


def _kv_f32(key: str, val: float) -> bytes:
    return _gstr(key) + struct.pack("<I", _F32) + struct.pack("<f", val)


def _kv_i64_array(key: str, vals) -> bytes:
    out = _gstr(key) + struct.pack("<I", _ARR) + struct.pack("<I", _I64)
    out += struct.pack("<Q", len(vals))
    for v in vals:
        out += struct.pack("<q", int(v))
    return out


def _kv_str_array(key: str, vals) -> bytes:
    out = _gstr(key) + struct.pack("<I", _ARR) + struct.pack("<I", _STR)
    out += struct.pack("<Q", len(vals))
    for v in vals:
        out += _gstr(v)
    return out


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a

def write_gguf_with_data(path, tensors, kvs, alignment=32):
    """Like write_synthetic_gguf but each tensor carries real `raw` bytes.

    `tensors` is a list of (name, dims, gtype_id, raw_bytes). Data is laid out at
    data_start with per-tensor alignment; the parser's abs_offset points at it.
    """
    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    for _k, v in kvs:
        header += v

    def infos_with(rels):
        out = b""
        for (name, dims, gtype, _raw), rel in zip(tensors, rels):
            out += _gstr(name) + struct.pack("<I", len(dims))
            for d in dims:
                out += struct.pack("<Q", d)
            out += struct.pack("<I", gtype) + struct.pack("<Q", rel)
        return out

    placeholder = infos_with([0] * len(tensors))
    header_len = len(header) + len(placeholder)
    data_start = _align_up(header_len, alignment)

    rels, data, cum = [], bytearray(), 0
    for _name, _dims, _gtype, raw in tensors:
        cum = _align_up(cum, alignment)
        if len(data) < cum:
            data += b"\x00" * (cum - len(data))
        rels.append(cum)
        data += raw
        cum += len(raw)

    header += infos_with(rels)
    pad = data_start - len(header)
    body = bytearray(b"\x00" * pad) + data
    path.write_bytes(header + bytes(body))
    return data_start


def write_synthetic_gguf(path, tensors, kvs, alignment=32):
    """Write a minimal but well-formed GGUF v3 file.

    `tensors` is a list of (name, [ne0, ...], ggml_type_id). Tensor payloads are
    zero-filled; the loader never reads them here, only the info table.
    """
    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    for k, v in kvs:
        header += v

    # Assign relative offsets now that sizes are known.
    rel = 0
    infos, payload = b"", b""
    for name, dims, gtype in tensors:
        _, be, bb = GGML_TYPES[gtype]
        n = 1
        for d in dims:
            n *= d
        assert n % be == 0, f"{name}: {n} not a multiple of block {be}"
        nbytes = (n // be) * bb
        infos += _gstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", gtype) + struct.pack("<Q", rel)
        rel += _align_up(nbytes, alignment)
    header += infos

    data_start = _align_up(len(header), alignment)
    pad = data_start - len(header)
    path.write_bytes(header + b"\x00" * (pad + rel))
    return data_start, rel


def _run(vbin, *args):
    return subprocess.run([str(vbin), *args], capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------ header


def _mixed_file(path, multipliers=None):
    tensors = []
    for tid, (name, be, _bb) in GGML_TYPES.items():
        tensors.append((f"t.{name}", [be], tid))
    # MTP head (must parse but be excluded from validation) and a routed expert.
    tensors.append(("blk.40.mtp_test.weight", [32], 8))
    tensors.append(("blk.0.ffn_gate_exps.weight", [32], 8))

    from repack import model, ple_metadata

    mults, offsets, sizes = ple_metadata(model("full"))
    m = multipliers if multipliers is not None else mults
    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
        ("qwen4exp.rope.freq_base", _kv_f32("qwen4exp.rope.freq_base", 1e7)),
        ("tokenizer.ggml.eos_token_id", _kv_u32("tokenizer.ggml.eos_token_id", 248046)),
        ("qwen4exp.ple.layer_multipliers", _kv_i64_array("qwen4exp.ple.layer_multipliers", m)),
        ("qwen4exp.ple.head_offsets", _kv_i64_array("qwen4exp.ple.head_offsets", offsets)),
        ("qwen4exp.ple.head_vocab_sizes", _kv_i64_array("qwen4exp.ple.head_vocab_sizes", sizes)),
    ]
    return write_synthetic_gguf(path, tensors, kvs)


def test_gguf_check_all_types(vbin, tmp_path):
    p = tmp_path / "mixed.gguf"
    data_start, rel = _mixed_file(p)
    r = _run(vbin, "--gguf-check", str(p))
    out = r.stdout + r.stderr
    assert r.returncode == 0, out

    assert re.search(r"v3 tensors=17 kv=7 align=32", out), out
    assert f"data_start={data_start}" in out, out
    assert "arch=qwen4exp" in out, out
    assert re.search(r"rope_freq_base=1e\+?0?7", out), out
    assert "eos=248046" in out, out
    assert "block_count=41" in out, out
    # One routed expert tensor (Q8_0, 1 block) is the only `_exps.` payload.
    assert re.search(r"routed_exps=34 bytes", out), out
    for name, _be, _bb in GGML_TYPES.values():
        assert f"{name}:" in out, out
    # PLE constants match src/consts.v.
    assert "consts_match=true" in out, out


def test_gguf_check_explicit_alignment_64(vbin, tmp_path):
    p = tmp_path / "align64.gguf"
    tensors = [("w", [256], 12)]
    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("general.alignment", _kv_u32("general.alignment", 64)),
    ]
    data_start, _rel = write_synthetic_gguf(p, tensors, kvs, alignment=64)
    r = _run(vbin, "--gguf-check", str(p))
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "align=64" in out, out
    assert f"data_start={data_start}" in out, out
    assert data_start % 64 == 0, data_start


def test_gguf_validate_rejects_ple_mismatch(vbin, tmp_path):
    p = tmp_path / "badple.gguf"
    _mixed_file(p, multipliers=[1, 2, 3])
    r = _run(vbin, "--gguf-check", str(p), "--validate")
    out = r.stdout + r.stderr
    assert "consts_match=false" in out, out
    assert r.returncode == 1, out
    assert "PLE hash constants disagree" in out, out


def test_gguf_check_streams_large_kv_section(vbin, tmp_path):
    """A tokenizer-sized string array (>1 MiB) must be skipped across chunk refills."""
    p = tmp_path / "bigkv.gguf"
    tokens = [f"tok_{i:06d}_abcdefghijklmnop" for i in range(40000)]
    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("tokenizer.ggml.tokens", _kv_str_array("tokenizer.ggml.tokens", tokens)),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
    ]
    tensors = [("blk.0.ffn_gate_exps.weight", [32], 8)]
    data_start, _rel = write_synthetic_gguf(p, tensors, kvs)
    assert p.stat().st_size > 1 << 20, "KV section must exceed one 1 MiB chunk"
    r = _run(vbin, "--gguf-check", str(p))
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "v3 tensors=1 kv=3" in out, out
    assert "block_count=41" in out, out
    assert f"data_start={data_start}" in out, out
    assert "routed_exps=34 bytes" in out, out


def test_gguf_check_reports_missing_tensor(vbin, tmp_path):
    """A structurally valid header still fails validation on the tensor map."""
    p = tmp_path / "mixed.gguf"
    _mixed_file(p)
    r = _run(vbin, "--gguf-check", str(p), "--validate")
    out = r.stdout + r.stderr
    # It got past arch / block_count / PLE and stopped at the first missing map
    # tensor, proving blk.40.* was skipped rather than tripping validation.
    assert r.returncode == 1, out
    assert "missing tensor output.weight" in out, out


# ------------------------------------------------------------------ engram


def _write_ngram_q8(path, rows=64, seed=7):
    from gguf.quants import quantize

    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((rows, 128)).astype(np.float32) * 0.1)
    q = quantize(data, gguf.GGMLQuantizationType.Q8_0)
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_uint32("split.no", 0)
    w.add_tensor("per_layer_token_embd.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return data


def _expected_q8_1(path, rows=16):
    from gguf.quants import dequantize

    r = gguf.GGUFReader(str(path))
    t = r.tensors[0]
    deq = dequantize(np.ascontiguousarray(t.data).reshape(-1), gguf.GGMLQuantizationType.Q8_0)
    vals = deq.reshape(-1, 128)[:rows].reshape(-1).astype(np.float64)
    n = vals.size // 32
    q8 = np.zeros(vals.size, dtype=np.int8)
    d8 = np.zeros(n, dtype=np.float32)
    s8 = np.zeros(n, dtype=np.float32)
    for bi in range(n):
        v = vals[bi * 32:(bi + 1) * 32]
        amax = np.max(np.abs(v))
        if amax == 0:
            continue
        d = np.float32(amax / 127.0)
        q = np.clip(np.rint(v / d), -128, 127).astype(np.int32)
        q8[bi * 32:(bi + 1) * 32] = q.astype(np.int8)
        d8[bi] = d
        s8[bi] = d * np.float32(q.sum())
    return q8, d8, s8


def test_gguf_engram_q8_0_roundtrip(vbin, tmp_path):
    p = tmp_path / "ngram.gguf"
    _write_ngram_q8(p)
    dump = tmp_path / "q8.bin"
    r = _run(vbin, "--gguf-engram-test", str(p), "--dump", str(dump))
    out = r.stdout + r.stderr
    if r.returncode != 0 and "O_DIRECT" in out:
        pytest.skip(f"filesystem lacks O_DIRECT: {out}")
    assert r.returncode == 0, out
    assert "format: Q8_0 row_bytes=136" in out, out
    assert "data_start=" in out, out
    assert re.search(r"cached delta [-\d.]+ MiB rss delta [-\d.]+ MiB", out), out
    assert "GGUF ENGRAM TEST PASS" in out, out

    got = np.fromfile(dump, dtype=np.uint8)
    assert got.size == 2560, got.size
    eq8, ed8, es8 = _expected_q8_1(p)
    gq8 = got[:2048].view(np.int8)
    gd8 = got[2048:2304].view(np.float32)
    gs8 = got[2304:].view(np.float32)
    assert np.array_equal(gq8, eq8)
    assert np.array_equal(gd8, ed8)
    assert np.array_equal(gs8, es8)


def test_gguf_engram_rejects_q4e(vbin, tmp_path):
    """The dual-format reader must not mistake a plain `.q4e` blob for Q8_0."""
    p = tmp_path / "fake.q4e"
    p.write_bytes(np.arange(64 * 72, dtype=np.uint8).tobytes())
    r = _run(vbin, "--gguf-engram-test", str(p))
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "expected a Q8_0 GGUF engram" in out, out


# ------------------------------------------------------------- kernel parity
def test_gguf_kernel_parity(tmp_path):
    """The 7 GGUF GEMVs must match gguf.quants.dequantize on real shapes."""
    import os
    import shutil

    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not installed")
    repo = repack.REPO
    env = dict(os.environ, PYTHONPATH=str(repo / "build" / "pydeps"))

    b = subprocess.run(["make", "test-parity-build"], cwd=repo,
                       capture_output=True, text=True, timeout=1200)
    assert b.returncode == 0, b.stdout + b.stderr

    fx = tmp_path / "gguf_parity.bin"
    g = subprocess.run(
        [sys.executable, str(repo / "tools" / "gen_gguf_parity.py"), "--out", str(fx)],
        capture_output=True, text=True, env=env, timeout=300)
    assert g.returncode == 0, g.stdout + g.stderr

    r = subprocess.run([str(repo / "build" / "gpu_parity"), "ggufk", str(fx)],
                       capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    if r.returncode != 0 and ("no CUDA-capable" in out or "initialization error" in out):
        pytest.skip(out.strip().splitlines()[-1] if out.strip() else "no CUDA device")
    assert r.returncode == 0, out
    assert "PARITY PASS" in out, out
    for t in ("Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "F32", "BF16"):
        line = next((ln for ln in out.splitlines() if ln.strip().startswith(t + " [")), None)
        assert line is not None, (t, out)
        assert "OK" in line and "FAIL" not in line, (t, line)
    assert "qsa_deinterleave_qg" in out and "mismatches=0" in out, out


# ------------------------------------------------------- model load + dispatch
_FIN16 = {8: [0], 12: [0, 2], 13: [0, 2], 14: [208], 23: [0]}


def _mk_quant(rng, qtype, n_in, n_out):
    _name, be, bb = GGML_TYPES[qtype]
    blk = n_in // be
    raw = bytearray(rng.integers(0, 256, n_out * blk * bb, dtype=np.uint8).tobytes())
    for r in range(n_out):
        for bi in range(blk):
            off = (r * blk + bi) * bb
            for fo in _FIN16[qtype]:
                v = np.float16(rng.uniform(-0.5, 0.5)).view(np.uint16).tobytes()
                raw[off + fo] = v[0]
                raw[off + fo + 1] = v[1]
    return raw


def _mk_q8_0_ctrl(rng, n_in, n_out, d):
    """Build Q8_0 blocks with a fixed fp16 scale and bounded int8 quants.

    `_mk_quant` fills arbitrary bytes with arbitrary fp16 scales; a single GEMV
    parity check tolerates that, but a recurrent GDN chain amplifies the result.
    A controlled scale keeps the synthetic model numerically well behaved while
    still exercising the Q8_1 activation path.
    """
    assert n_in % 32 == 0
    nb = n_in // 32
    qv = rng.integers(-120, 121, size=(n_out, n_in)).astype(np.int8)
    raw = np.empty((n_out, nb, 34), np.uint8)
    raw[:, :, 0:2] = np.frombuffer(np.float16(d).tobytes(), np.uint8)
    raw[:, :, 2:34] = qv.reshape(n_out, nb, 32).view(np.uint8)
    return raw.tobytes(), float(d) * qv.astype(np.float64)


def _q8_1_dev(x):
    """Replicate qwen4_quant_q8_1: d=amax/127, id=127/amax, rn, s=d*sum."""
    x = np.asarray(x, dtype=np.float32)
    n = x.size
    xq = np.zeros(n, dtype=np.float32)
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        amax = np.float32(np.max(np.abs(blk)))
        if amax == 0:
            continue
        d = np.float32(amax / np.float32(127.0))
        idr = np.float32(np.float32(127.0) / amax)
        v = np.clip(np.rint(np.float32(blk * idr)).astype(np.int32), -128, 127)
        xq[b * 32:(b + 1) * 32] = (d * v.astype(np.float32)).astype(np.float32)
    return xq


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_gguf_model_load_dispatch(vbin, tmp_path):
    from gguf.quants import dequantize

    rng = np.random.default_rng(11)
    spec = [(8, 64, 8), (12, 256, 8), (13, 256, 8), (14, 256, 8),
            (23, 256, 8), (0, 64, 8), (30, 64, 8)]
    cases = []  # (name, [n_in,n_out], gid, raw, deq)
    for gid, nin, nout in spec:
        name = f"ggml.t.{GGML_TYPES[gid][0]}"
        if gid == 0:
            W = (rng.standard_normal((nout, nin)) * 0.1).astype(np.float32)
            raw, deq = W.tobytes(), W.astype(np.float64)
        elif gid == 30:
            Wf = (rng.standard_normal((nout, nin)) * 0.1).astype(np.float32)
            bits = (Wf.view(np.uint32) >> 16).astype(np.uint16)
            raw = bits.tobytes()
            deq = ((bits.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        else:
            raw = _mk_quant(rng, gid, nin, nout)
            deq = dequantize(np.frombuffer(bytes(raw), np.uint8).reshape(nout, -1),
                             gguf.GGMLQuantizationType(gid)).astype(np.float64)
        cases.append((name, [nin, nout], gid, raw, deq))

    embW = (rng.standard_normal((8, 64)) * 0.1).astype(np.float32)
    emb = (embW.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    cases.append(("token_embd.weight", [64, 8], 30, emb, None))
    cases.append(("blk.0.ffn_gate_exps.weight", [32, 2], 8, _mk_quant(rng, 8, 32, 2), None))
    cases.append(("blk.40.mtp.weight", [32, 1], 8, _mk_quant(rng, 8, 32, 1), None))

    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
    ]
    p = tmp_path / "model.gguf"
    write_gguf_with_data(p, [(n, d, g, r) for (n, d, g, r, _dq) in cases], kvs)

    dump = tmp_path / "dump"
    r = _run(vbin, "--gguf-load", str(p), "--dump-dir", str(dump))
    out = r.stdout + r.stderr
    if r.returncode != 0 and ("CUDA" in out or "cuInit" in out or "cuMemAlloc" in out):
        pytest.skip(out.strip().splitlines()[-1] if out.strip() else "no CUDA device")
    assert r.returncode == 0, out
    assert "GGUF LOAD PASS" in out, out
    assert "gpu=7 routed=1 mtp_skipped=1" in out, out

    for name, dims, gid, _raw, deq in cases[:7]:
        nin, nout = dims
        x = np.fromfile(dump / f"{name}.x.f32", dtype=np.float32)
        y = np.fromfile(dump / f"{name}.y.f32", dtype=np.float32)
        assert x.size == nin and y.size == nout, (name, x.size, y.size)
        act = x.astype(np.float64) if gid in (0, 30) else _q8_1_dev(x).astype(np.float64)
        c = _cos(y, deq @ act)
        assert c >= 0.9999, (name, c)


# ---------------------------------------------------- Phase 4a-2: HC + head


def _silu(x):
    return x / (1.0 + np.exp(np.clip(-x, -700.0, 700.0)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(np.clip(-x, -700.0, 700.0)))


def _grouped_rms(x, w, group, eps=1e-6):
    x = np.asarray(x, dtype=np.float64)
    y = np.empty_like(x)
    for g in range(x.size // group):
        s = x[g * group:(g + 1) * group]
        rms = 1.0 / np.sqrt(np.mean(s * s) + eps)
        y[g * group:(g + 1) * group] = s * rms * w[g * group:(g + 1) * group]
    return y


def _ref_hc_chain(dq, emb, hc=4):
    """Reference for gguf_forward_hc_head: two HC mixers + final mixer + head."""
    D = emb.size
    H = np.tile(emb.astype(np.float64), hc)

    def hc_pre(tag):
        xn = _grouped_rms(H, dq[f"blk.0.hc_{tag}_norm.weight"], D)
        q = _q8_1_dev(xn).astype(np.float64)
        out = dq[f"blk.0.hc_{tag}_down_inject.weight"] @ q  # [LR+4]
        down, injl = out[:256], out[256:]
        mid = _silu(down / hc)
        qm = _q8_1_dev(mid).astype(np.float64)
        u = _sigmoid(dq[f"blk.0.hc_{tag}_up.weight"] @ qm)
        inj = 2.0 * _sigmoid(injl / hc)
        mixed = (u.reshape(hc, D) * xn.reshape(hc, D)).mean(0)
        return inj, mixed

    inj, mixed = hc_pre("attn")
    H = H + (inj[:, None] * mixed[None, :]).reshape(-1)
    inj, mixed = hc_pre("ffn")
    H = H + (inj[:, None] * mixed[None, :]).reshape(-1)

    xn = _grouped_rms(H, dq["output_hc_norm.weight"], D)
    down = dq["output_hc_down.weight"] @ xn
    mid = _silu(down / hc)
    u = _sigmoid(dq["output_hc_up.weight"] @ mid)
    fout = (u.reshape(hc, D) * xn.reshape(hc, D)).mean(0)
    logits = dq["output.weight"] @ _q8_1_dev(fout).astype(np.float64)
    return fout, logits


def _bf16_raw(rng, n_in, n_out):
    Wf = (rng.standard_normal((n_out, n_in)) * 0.1).astype(np.float32)
    bits = (Wf.view(np.uint32) >> 16).astype(np.uint16)
    raw = bits.tobytes()
    deq = ((bits.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
    return raw, deq


def _f32_raw(rng, n):
    Wf = (rng.standard_normal(n) * 0.1).astype(np.float32)
    return Wf.tobytes(), Wf.astype(np.float64)


def test_gguf_hc_head_forward(vbin, tmp_path):
    """GGUF HC mixers + final mixer + Q6_K head must match an independent ref.

    Exercises the boot-time norm unfold (synthetic norms are stored folded, i.e.
    `w = 1 + w_hf`), the fused `hc_*_down_inject [256 | 4]` split, both fused-Q8_0
    and BF16 GEMV paths, and the head, all through `gguf_forward_hc_head`.
    """
    from gguf.quants import dequantize

    rng = np.random.default_rng(7)
    D, LR = 2048, 256
    HCN = D * 4
    VOCAB = 112
    NTOK = 8

    trips = []  # (name, [n_in,n_out], gid, raw)
    dq = {}

    def add(name, dims, gid, raw, dval):
        trips.append((name, dims, gid, raw))
        dq[name] = dval

    emb_t, emb_d = _bf16_raw(rng, D, NTOK)
    add("token_embd.weight", [D, NTOK], 30, emb_t, emb_d)

    for tag in ("attn", "ffn"):
        # norm stored folded (random around 1.0)
        nr, nd = _f32_raw(rng, HCN)
        nd = nd + 1.0  # folded: w = 1 + w_hf
        nr = nd.astype(np.float32).tobytes()
        add(f"blk.0.hc_{tag}_norm.weight", [HCN], 0, nr, nd)
        # fused down+inject [HCN, 260] Q8_0
        r = _mk_quant(rng, 8, HCN, LR + 4)
        add(f"blk.0.hc_{tag}_down_inject.weight", [HCN, LR + 4], 8, r,
            dequantize(np.frombuffer(bytes(r), np.uint8).reshape(LR + 4, -1),
                       gguf.GGMLQuantizationType(8)).astype(np.float64))
        # up [256, 8192] Q8_0
        r = _mk_quant(rng, 8, LR, HCN)
        add(f"blk.0.hc_{tag}_up.weight", [LR, HCN], 8, r,
            dequantize(np.frombuffer(bytes(r), np.uint8).reshape(HCN, -1),
                       gguf.GGMLQuantizationType(8)).astype(np.float64))

    nr, nd = _f32_raw(rng, HCN)
    nd = nd + 4.0
    add("output_hc_norm.weight", [HCN], 0, nd.astype(np.float32).tobytes(), nd)
    r, d = _bf16_raw(rng, HCN, LR)
    add("output_hc_down.weight", [HCN, LR], 30, r, d)
    r, d = _bf16_raw(rng, LR, HCN)
    add("output_hc_up.weight", [LR, HCN], 30, r, d)
    r = _mk_quant(rng, 14, D, VOCAB)
    add("output.weight", [D, VOCAB], 14, r,
        dequantize(np.frombuffer(bytes(r), np.uint8).reshape(VOCAB, -1),
                   gguf.GGMLQuantizationType(14)).astype(np.float64))

    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
    ]
    p = tmp_path / "hc.gguf"
    write_gguf_with_data(p, trips, kvs)

    out1 = tmp_path / "run1"
    r = _run(vbin, "--gguf-hc", str(p), "3", str(out1))
    out = r.stdout + r.stderr
    if r.returncode != 0 and ("CUDA" in out or "cuInit" in out or "cuMemAlloc" in out
                              or "cuMemGetInfo" in out):
        pytest.skip(out.strip().splitlines()[-1] if out.strip() else "no CUDA device")
    assert r.returncode == 0, out
    assert "GGUF HC PASS" in out, out

    fout = np.fromfile(out1 / "hc_out.f32", dtype=np.float32)
    logits = np.fromfile(out1 / "logits.f32", dtype=np.float32)
    assert fout.size == D and logits.size == VOCAB, (fout.size, logits.size)

    emb = dq["token_embd.weight"][3]
    rf, rl = _ref_hc_chain(dq, emb)
    cf = _cos(fout, rf)
    cl = _cos(logits, rl)
    print(f"  GGUF HC: hc_out cos={cf:.7f}  logits cos={cl:.7f}")
    assert cf >= 0.9999, ("hc_out cos", cf)
    assert cl >= 0.9999, ("logits cos", cl)

    # Determinism: an identical repeat run must be bit-identical.
    out2 = tmp_path / "run2"
    r2 = _run(vbin, "--gguf-hc", str(p), "3", str(out2))
    assert r2.returncode == 0, (r2.stdout + r2.stderr)
    l2 = np.fromfile(out2 / "logits.f32", dtype=np.float32)
    assert np.array_equal(logits, l2), "logits differ between identical runs"


# ---------------------------------------------------- Phase 4a-3: GDN


def _gdn_ref(W, emb, toks, tiled=True):
    """Reference for run_gguf_gdn over consecutive tokens from a zero state.

    `W` holds the dequantized GGUF weights; `ssm_a` is the stored `-exp(A_log)`
    so `decay = exp(ssm_a * softplus(alpha + dt))` needs no re-exp. `tiled`
    selects the GGUF V-head pairing (hv % 16) vs the .q4e grouped (hv >> 1).
    """
    D, HK, HV, HD, K = 2048, 16, 32, 128, 4
    KEY, VAL = HK * HD, HV * HD
    CONV = 2 * KEY + VAL
    eps = 1e-6
    conv_w = W["conv"]  # [8192,4]
    ring = np.zeros((CONV, K - 1))
    S = np.zeros((HV, HD, HD))
    norm_w = W["norm"]
    outs = []
    for tok in toks:
        x = emb[tok].astype(np.float64)
        qkvz = W["qkv_gate"] @ _q8_1_dev(x).astype(np.float64)     # [12288]
        ba = W["ba"] @ x                                           # bf16 weights, f32 act
        beta_logit, alpha = ba[:HV], ba[HV:2 * HV]
        pre, z = qkvz[:CONV], qkvz[CONV:]
        acc = conv_w[:, 3] * pre + ring[:, 0] * conv_w[:, 0] + ring[:, 1] * conv_w[:, 1] + ring[:, 2] * conv_w[:, 2]
        cstep = _silu(acc)
        ring = np.stack([ring[:, 1], ring[:, 2], pre], axis=1)
        q = cstep[:KEY].reshape(HK, HD)
        k = cstep[KEY:2 * KEY].reshape(HK, HD)
        v = cstep[2 * KEY:CONV].reshape(HV, HD)
        q = q / np.sqrt((q * q).sum(1, keepdims=True) + eps) / np.sqrt(HD)
        k = k / np.sqrt((k * k).sum(1, keepdims=True) + eps)
        ap = alpha + W["dt"]
        sp = np.where(ap > 20.0, ap, np.log1p(np.exp(np.minimum(ap, 700.0))))
        decay = np.exp(W["ssm_a"] * sp)
        beta = _sigmoid(beta_logit)
        o = np.zeros((HV, HD))
        for hv in range(HV):
            hk = (hv % HK) if tiled else (hv // 2)
            Sh = decay[hv] * S[hv]
            vhat = Sh @ k[hk]
            dv = beta[hv] * (v[hv] - vhat)
            Sh = Sh + np.outer(dv, k[hk])
            S[hv] = Sh
            o[hv] = Sh @ q[hk]
        ss = (o * o).sum(1, keepdims=True)
        sc = 1.0 / np.sqrt(ss / HD + eps)
        y = o * sc * norm_w * _sigmoid(z.reshape(HV, HD))
        outs.append(W["ssm_out"] @ _q8_1_dev(y.reshape(-1)).astype(np.float64))
    return outs


def test_gguf_gdn_forward(vbin, tmp_path):
    """5-step GDN with conv ring + recurrent state must match a NumPy reference."""
    rng = np.random.default_rng(19)
    D, HK, HV, HD, K = 2048, 16, 32, 128, 4
    KEY, VAL = HK * HD, HV * HD
    CONV = 2 * KEY + VAL
    NTOK = 8

    trips, W = [], {}

    def add(name, dims, gid, raw, dval):
        trips.append((name, dims, gid, raw))
        W[name] = dval

    r, d = _bf16_raw(rng, D, NTOK)
    add("token_embd.weight", [D, NTOK], 30, r, d)

    r, dq = _mk_q8_0_ctrl(rng, D, CONV + VAL, 0.006)  # Q8_0 [2048, 12288]
    add("blk.0.attn_qkv_gate.weight", [D, CONV + VAL], 8, r, dq)

    r, d = _bf16_raw(rng, D, 2 * HV)  # [64, 2048]
    add("blk.0.ssm_beta_alpha.weight", [D, 2 * HV], 30, r, d)

    A = rng.uniform(0.1, 5.0, HV).astype(np.float32)
    add("blk.0.ssm_a", [HV], 0, (-A).tobytes(), (-A).astype(np.float64))
    dt = (1.0 + 0.2 * rng.standard_normal(HV)).astype(np.float32)
    add("blk.0.ssm_dt.bias", [HV], 0, dt.tobytes(), dt.astype(np.float64))
    cw = (0.3 * rng.standard_normal((CONV, K))).astype(np.float32)
    add("blk.0.ssm_conv1d.weight", [K, CONV], 0, cw.tobytes(), cw.astype(np.float64))
    nw = (1.0 + 0.05 * rng.standard_normal(HD)).astype(np.float32)
    add("blk.0.ssm_norm.weight", [HD], 0, nw.tobytes(), nw.astype(np.float64))

    r, dq = _mk_q8_0_ctrl(rng, VAL, D, 0.006)  # Q8_0 [4096, 2048]
    add("blk.0.ssm_out.weight", [VAL, D], 8, r, dq)

    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
    ]
    p = tmp_path / "gdn.gguf"
    write_gguf_with_data(p, trips, kvs)

    toks = [0, 1, 2, 3, 4]
    out1 = tmp_path / "run1"
    r = _run(vbin, "--gguf-gdn", str(p), ",".join(map(str, toks)), str(out1))
    out = r.stdout + r.stderr
    if r.returncode != 0 and ("CUDA" in out or "cuInit" in out or "cuMemAlloc" in out
                              or "cuMemGetInfo" in out):
        pytest.skip(out.strip().splitlines()[-1] if out.strip() else "no CUDA device")
    assert r.returncode == 0, out
    assert "GGUF GDN PASS" in out, out

    Wd = {}
    Wd["qkv_gate"] = W["blk.0.attn_qkv_gate.weight"]
    Wd["ba"] = W["blk.0.ssm_beta_alpha.weight"]
    Wd["dt"] = W["blk.0.ssm_dt.bias"]
    Wd["ssm_a"] = W["blk.0.ssm_a"]
    Wd["conv"] = W["blk.0.ssm_conv1d.weight"]
    Wd["norm"] = W["blk.0.ssm_norm.weight"]
    Wd["ssm_out"] = W["blk.0.ssm_out.weight"]
    emb = W["token_embd.weight"]

    ref = _gdn_ref(Wd, emb, toks, tiled=True)
    grouped = _gdn_ref(Wd, emb, toks, tiled=False)
    cs = []
    for i in range(len(toks)):
        eng = np.fromfile(out1 / f"gdn_{i}.f32", dtype=np.float32)
        assert eng.size == D
        cs.append(_cos(eng, ref[i]))
    print("  GDN step cos:", [f"{c:.6f}" for c in cs])
    worst = min(cs)
    assert worst >= 0.9999, (worst, cs)
    # The engine must use the tiled order: the grouped reference differs clearly.
    eng0 = np.fromfile(out1 / "gdn_0.f32", dtype=np.float32)
    assert _cos(eng0, grouped[0]) < 0.999, "grouped V-order should not match"

    # determinism: fresh process, same tokens -> bit-identical outputs
    out2 = tmp_path / "run2"
    r2 = _run(vbin, "--gguf-gdn", str(p), ",".join(map(str, toks)), str(out2))
    assert r2.returncode == 0, (r2.stdout + r2.stderr)
    for i in range(len(toks)):
        a = np.fromfile(out1 / f"gdn_{i}.f32", dtype=np.float32)
        b = np.fromfile(out2 / f"gdn_{i}.f32", dtype=np.float32)
        assert np.array_equal(a, b), f"step {i} differs between identical runs"


# ---------------------------------------------------- Phase 4a-4: QSA


def _q8_0_dev(vec):
    """Dequantize a Q8_0 vector the way quant_kv_q8 packs it (f32 rounding)."""
    v = np.asarray(vec, dtype=np.float32)
    out = np.zeros_like(v)
    for b in range(v.size // 32):
        blk = v[b * 32:(b + 1) * 32]
        amax = np.float32(np.max(np.abs(blk)))
        if amax == 0:
            continue
        d = np.float16(np.float32(amax / np.float32(127.0)))
        idr = np.float32(127.0) / amax
        q = np.clip(np.rint(blk * idr), -127, 127).astype(np.float32)
        out[b * 32:(b + 1) * 32] = np.float32(d) * q
    return out.astype(np.float64)


def _rope_cs(pos, theta, rot):
    half = rot // 2
    f = theta ** (-np.arange(half) / half)
    a = pos * f
    return np.cos(a), np.sin(a)


def _rms_heads(x, w, nheads, hd, eps=1e-6):
    xr = np.asarray(x, dtype=np.float64).reshape(nheads, hd)
    ss = (xr * xr).sum(1, keepdims=True)
    return (xr * (1.0 / np.sqrt(ss / hd + eps)) * w[None, :]).reshape(-1)


def _rope_heads(x, cos, sin, nheads, hd, rot):
    xr = np.asarray(x, dtype=np.float64).reshape(nheads, hd).copy()
    half = rot // 2
    y = xr.copy()
    y[:, :half] = xr[:, :half] * cos - xr[:, half:rot] * sin
    y[:, half:rot] = xr[:, half:rot] * cos + xr[:, :half] * sin
    return y.reshape(-1)


def _qsa_ref(W, emb, toks, theta, concat=False):
    D, HQ, HKV, HD, IH, IHD, RATIO, ROT = 2048, 16, 2, 256, 4, 128, 4, 64
    qdim, kvdim = HQ * HD, HKV * HD
    kcache = np.zeros((len(toks), kvdim))
    vcache = np.zeros((len(toks), kvdim))
    maxg = len(toks) // RATIO + 1
    idx_cache = np.zeros((maxg, IHD))
    roll = np.zeros(IHD)
    outs, ixq_last = [], None
    for pos, tok in enumerate(toks):
        x = emb[tok].astype(np.float64)
        q8x = _q8_1_dev(x).astype(np.float64)
        qg = W["attn_q"] @ q8x
        if concat:
            qq, gate = qg[:qdim], qg[qdim:]
        else:
            qq = qg.reshape(HQ, 2, HD)[:, 0, :].reshape(-1)
            gate = qg.reshape(HQ, 2, HD)[:, 1, :].reshape(-1)
        kt = W["attn_k"] @ x
        vt = W["attn_v"] @ x
        ixq = W["idx_q"] @ x
        ixk = W["idx_k"] @ x
        cos, sin = _rope_cs(pos, theta, ROT)
        qq = _rope_heads(_rms_heads(qq, W["q_norm"], HQ, HD), cos, sin, HQ, HD, ROT)
        kt = _rope_heads(_rms_heads(kt, W["k_norm"], HKV, HD), cos, sin, HKV, HD, ROT)
        ixq = _rope_heads(_rms_heads(ixq, W["iq_norm"], IH, IHD), cos, sin, IH, IHD, ROT)
        ixq_last = ixq
        kcache[pos] = _q8_0_dev(kt)
        vcache[pos] = _q8_0_dev(vt)
        roll = roll + ixk
        if pos % RATIO == RATIO - 1:
            mean = roll / RATIO
            mean = mean * (1.0 / np.sqrt((mean * mean).sum() / IHD + 1e-6)) * W["ik_norm"]
            gc, gs = _rope_cs(pos - pos % RATIO, theta, ROT)
            idx_cache[pos // RATIO] = _rope_heads(mean, gc, gs, 1, IHD, ROT)
            roll = np.zeros(IHD)
        nval = pos + 1
        o = np.zeros((HQ, HD))
        hpb = HQ // HKV
        for h in range(HQ):
            kv = h // hpb
            sc = (kcache[:nval, kv * HD:(kv + 1) * HD] @ qq[h * HD:(h + 1) * HD]) / np.sqrt(HD)
            p = np.exp(sc - sc.max())
            p /= p.sum()
            o[h] = p @ vcache[:nval, kv * HD:(kv + 1) * HD]
        y = o.reshape(-1) * _sigmoid(gate)
        outs.append(W["attn_output"] @ _q8_1_dev(y).astype(np.float64))
    ng = len(toks) // RATIO
    scores = []
    for gi in range(ng):
        k = idx_cache[gi]
        tot = 0.0
        for h in range(IH):
            qh = ixq_last[h * IHD:(h + 1) * IHD]
            tot += max(float(qh @ k), 0.0)
        scores.append(tot / np.sqrt(IHD))
    return outs, idx_cache[:ng], np.asarray(scores)


def test_gguf_qsa_forward(vbin, tmp_path):
    """8-token QSA: deinterleave, RoPE, Q8_0 KV, indexer pooling, GQA, gating."""
    rng = np.random.default_rng(29)
    D, HQ, HKV, HD, IH, IHD = 2048, 16, 2, 256, 4, 128
    NTOK = 16
    THETA = 1.0e7

    trips, W = [], {}

    def add(name, dims, gid, raw, dval):
        trips.append((name, dims, gid, raw))
        W[name] = dval

    def add_norm(name, n):
        wf = (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)
        add(name, [n], 0, wf.tobytes(), wf.astype(np.float64))

    r, d = _bf16_raw(rng, D, NTOK)
    add("token_embd.weight", [D, NTOK], 30, r, d)

    r, dq = _mk_q8_0_ctrl(rng, D, HQ * 2 * HD, 0.006)  # attn_q [2048,8192]
    add("blk.3.attn_q.weight", [D, HQ * 2 * HD], 8, r, dq)
    r, d = _bf16_raw(rng, D, HKV * HD)  # attn_k / attn_v [2048,512]
    add("blk.3.attn_k.weight", [D, HKV * HD], 30, r, d)
    r, d = _bf16_raw(rng, D, HKV * HD)
    add("blk.3.attn_v.weight", [D, HKV * HD], 30, r, d)
    r, dq = _mk_q8_0_ctrl(rng, HQ * HD, D, 0.004)  # attn_output [4096,2048]
    add("blk.3.attn_output.weight", [HQ * HD, D], 8, r, dq)
    add_norm("blk.3.attn_q_norm.weight", HD)
    add_norm("blk.3.attn_k_norm.weight", HD)

    r, d = _bf16_raw(rng, D, IH * IHD)  # indexer.q_proj [2048,512]
    add("blk.3.indexer.q_proj.weight", [D, IH * IHD], 30, r, d)
    r, d = _bf16_raw(rng, D, IHD)  # indexer.k_proj [2048,128]
    add("blk.3.indexer.k_proj.weight", [D, IHD], 30, r, d)
    add_norm("blk.3.indexer.q_norm.weight", IHD)
    add_norm("blk.3.indexer.k_norm.weight", IHD)

    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
        ("qwen4exp.rope.freq_base", _kv_f32("qwen4exp.rope.freq_base", THETA)),
    ]
    p = tmp_path / "qsa.gguf"
    write_gguf_with_data(p, trips, kvs)

    toks = list(range(8))
    out1 = tmp_path / "run1"
    r = _run(vbin, "--gguf-qsa", str(p), ",".join(map(str, toks)), str(out1))
    out = r.stdout + r.stderr
    if r.returncode != 0 and ("CUDA" in out or "cuInit" in out or "cuMemAlloc" in out
                              or "cuMemGetInfo" in out):
        pytest.skip(out.strip().splitlines()[-1] if out.strip() else "no CUDA device")
    assert r.returncode == 0, out
    assert "GGUF QSA PASS" in out, out

    Wd = {
        "attn_q": W["blk.3.attn_q.weight"],
        "attn_k": W["blk.3.attn_k.weight"],
        "attn_v": W["blk.3.attn_v.weight"],
        "attn_output": W["blk.3.attn_output.weight"],
        "q_norm": W["blk.3.attn_q_norm.weight"],
        "k_norm": W["blk.3.attn_k_norm.weight"],
        "idx_q": W["blk.3.indexer.q_proj.weight"],
        "idx_k": W["blk.3.indexer.k_proj.weight"],
        "iq_norm": W["blk.3.indexer.q_norm.weight"],
        "ik_norm": W["blk.3.indexer.k_norm.weight"],
    }
    emb = W["token_embd.weight"]

    ref, idx_ref, sc_ref = _qsa_ref(Wd, emb, toks, THETA)
    cs = []
    for i in range(len(toks)):
        eng = np.fromfile(out1 / f"out_{i}.f32", dtype=np.float32)
        assert eng.size == D
        cs.append(_cos(eng, ref[i]))
    print("  QSA step cos:", [f"{c:.6f}" for c in cs])
    assert min(cs) >= 0.9999, cs

    idx_got = np.fromfile(out1 / "idx.f32", dtype=np.float32).reshape(-1, IHD)
    assert idx_got.shape == idx_ref.shape, (idx_got.shape, idx_ref.shape)
    ci = _cos(idx_got.reshape(-1), idx_ref.reshape(-1))
    sc_got = np.fromfile(out1 / "scores.f32", dtype=np.float32)
    csco = _cos(sc_got, sc_ref)
    print(f"  QSA indexer cache cos={ci:.7f}  scores cos={csco:.7f}")
    assert ci >= 0.9999, ci
    assert csco >= 0.999, csco

    # Concatenated [Q(4096) | Gate(4096)] must NOT match: proves deinterleave_qg.
    ref_cat, _, _ = _qsa_ref(Wd, emb, toks, THETA, concat=True)
    eng0 = np.fromfile(out1 / "out_0.f32", dtype=np.float32)
    assert _cos(eng0, ref_cat[0]) < 0.999, "concatenated q|gate should not match"

    # determinism
    out2 = tmp_path / "run2"
    r2 = _run(vbin, "--gguf-qsa", str(p), ",".join(map(str, toks)), str(out2))
    assert r2.returncode == 0, (r2.stdout + r2.stderr)
    for i in range(len(toks)):
        a = np.fromfile(out1 / f"out_{i}.f32", dtype=np.float32)
        b = np.fromfile(out2 / f"out_{i}.f32", dtype=np.float32)
        assert np.array_equal(a, b), f"step {i} differs between identical runs"


# ---------------------------------------------------- Phase 4a-5: PLE / Engram


def _q8_1_rt(vals):
    """Re-quantise to Q8_1 then dequantise, matching engram_io.gather_q8_1."""
    v = np.asarray(vals, dtype=np.float64)
    out = np.zeros_like(v)
    for b in range(v.size // 32):
        blk = v[b * 32:(b + 1) * 32]
        amax = np.float32(np.max(np.abs(blk)))
        if amax == 0:
            continue
        d = np.float32(amax / np.float32(127.0))
        idr = np.float32(127.0) / amax
        q = np.clip(np.rint(np.float32(blk) * idr), -128, 127).astype(np.float32)
        out[b * 32:(b + 1) * 32] = np.float32(d) * q
    return out


def _ple_rows(hist, pos, mult, offs, sizes, pad):
    t0 = hist[pos & 7]
    t1 = pad
    t2 = pad
    if pos >= 1:
        t1 = hist[(pos - 1) & 7]
    if pos >= 2:
        t2 = hist[(pos - 2) & 7]
    if t1 == pad:
        t2 = pad
    M = (1 << 64) - 1
    rows = []
    for h in range(16):
        n = 2 if h < 8 else 3
        mixed = (t0 * mult[0]) & M
        if n > 1:
            mixed ^= (t1 * mult[1]) & M
        if n > 2:
            mixed ^= (t2 * mult[2]) & M
        sm = mixed if mixed < (1 << 63) else mixed - (1 << 64)
        rows.append(offs[h] + sm % sizes[h])
    return rows


def _mk_q4_rows(rng, nrows, d=0.02):
    raw = bytearray()
    deq = []
    dr = float(np.float32(np.float16(d)))  # the exact fp16 stored in the file
    for _ in range(nrows):
        nib = rng.integers(0, 16, size=128)
        row = bytearray()
        for b in range(4):
            dd = np.float16(d).tobytes()
            row += dd
            for j in range(16):
                row.append(int(nib[b * 32 + j]) | (int(nib[b * 32 + 16 + j]) << 4))
        raw += row
        deq.append(dr * (nib.astype(np.float64) - 8.0))
    return bytes(raw), deq


def _mk_q8_rows(rng, nrows, d=0.002):
    raw = bytearray()
    deq = []
    dr = float(np.float32(np.float16(d)))  # the exact fp16 stored in the file
    for _ in range(nrows):
        q = rng.integers(-127, 128, size=128).astype(np.int8)
        row = bytearray()
        for b in range(4):
            row += np.float16(d).tobytes()
            row += q[b * 32:(b + 1) * 32].tobytes()
        raw += row
        deq.append(dr * q.astype(np.float64))
    return bytes(raw), deq


def _grouped_rms_n(x, w, groups, group, eps=1e-6):
    x = np.asarray(x, dtype=np.float64).reshape(groups, group)
    ss = (x * x).sum(1, keepdims=True)
    return (x * (1.0 / np.sqrt(ss / group + eps)) * w.reshape(groups, group)).reshape(-1)


def _ple_ref(W, emb, toks, pad, mult, offs, sizes, engram_deq):
    HCS, D = 4, 2048
    hcsz = HCS * D
    d = engram_deq.shape[1]
    hist = [0] * 8
    state = np.zeros((hcsz, 9))
    outs = []
    for pos, tok in enumerate(toks):
        hist[pos & 7] = tok
        H = np.tile(emb[tok].astype(np.float64), HCS)
        rows = _ple_rows(hist, pos, mult, offs, sizes, pad)
        gathered = np.concatenate([engram_deq[r] for r in rows]).astype(np.float64)
        xple = _q8_1_rt(gathered)
        key = W["ple_key"] @ xple
        val = W["ple_value"] @ xple
        kn = _grouped_rms_n(key, W["ple_norm_key"], HCS, D)
        qn = _grouped_rms_n(H, W["ple_norm_query"], HCS, D)
        gated = np.zeros(hcsz)
        for s in range(HCS):
            g = float(np.dot(kn[s * D:(s + 1) * D], qn[s * D:(s + 1) * D]) / np.sqrt(D))
            sg = 0.5 if g == 0 else 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(max(abs(g), 1e-6)), g)))
            gated[s * D:(s + 1) * D] = sg * val
        normed = _grouped_rms_n(gated, W["ple_norm_conv"], HCS, D)
        conv = np.zeros(hcsz)
        cw = W["conv"]
        for c in range(hcsz):
            a = cw[c, 0] * state[c, 0] + cw[c, 1] * state[c, 3] + cw[c, 2] * state[c, 6] + cw[c, 3] * normed[c]
            conv[c] = a / (1.0 + np.exp(-a))
        state = np.concatenate([state[:, 1:], normed[:, None]], axis=1)
        H = H + gated + conv
        outs.append(H)
    return outs


def _ple_model(rng, path, mult, offs, sizes, eos):
    D = 2048
    NTOK = 16
    trips, W = [], {}

    def add(name, dims, gid, raw, dval):
        trips.append((name, dims, gid, raw))
        W[name] = dval

    r, d = _bf16_raw(rng, D, NTOK)
    add("token_embd.weight", [D, NTOK], 30, r, d)
    r, d = _bf16_raw(rng, D, 4 * D)  # ple_key [2048,8192]
    add("blk.1.ple_key.weight", [D, 4 * D], 30, r, d)
    r, d = _bf16_raw(rng, D, D)  # ple_value [2048,2048]
    add("blk.1.ple_value.weight", [D, D], 30, r, d)
    for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
        wf = (1.0 + 0.1 * rng.standard_normal(4 * D)).astype(np.float32)
        add(f"blk.1.{nm}.weight", [4 * D], 0, wf.tobytes(), wf.astype(np.float64))
    r, d = _bf16_raw(rng, 4, 4 * D)  # conv1d [4,8192] -> deq [8192,4]
    add("blk.1.ple_conv1d.weight", [4, 4 * D], 30, r, d)

    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
        ("tokenizer.ggml.eos_token_id", _kv_u32("tokenizer.ggml.eos_token_id", eos)),
        ("qwen4exp.ple.layer_multipliers", _kv_i64_array("qwen4exp.ple.layer_multipliers", mult)),
        ("qwen4exp.ple.head_offsets", _kv_i64_array("qwen4exp.ple.head_offsets", offs)),
        ("qwen4exp.ple.head_vocab_sizes", _kv_i64_array("qwen4exp.ple.head_vocab_sizes", sizes)),
    ]
    write_gguf_with_data(path, trips, kvs)
    return W


def test_gguf_ple_forward(vbin, tmp_path):
    """6-token PLE injection over both Engram formats, with an EOS reset."""
    rng = np.random.default_rng(41)
    D = 2048
    mult = [1000003, 1000033, 1000037]
    offs = [h * 16 for h in range(16)]
    sizes = [16] * 16
    eos = 5
    NROWS = 256
    toks = [0, 1, 5, 2, 3, 5, 6]

    model = tmp_path / "ple.gguf"
    W = _ple_model(rng, model, mult, offs, sizes, eos)
    emb = W["token_embd.weight"]
    Wd = {
        "ple_key": W["blk.1.ple_key.weight"],
        "ple_value": W["blk.1.ple_value.weight"],
        "ple_norm_key": W["blk.1.ple_norm_key.weight"],
        "ple_norm_query": W["blk.1.ple_norm_query.weight"],
        "ple_norm_conv": W["blk.1.ple_norm_conv.weight"],
        "conv": W["blk.1.ple_conv1d.weight"],
    }

    def run_case(tag, engram, deq):
        out = tmp_path / f"out_{tag}"
        r = _run(vbin, "--gguf-ple", str(model), str(engram), ",".join(map(str, toks)),
                 str(out))
        txt = r.stdout + r.stderr
        if r.returncode != 0 and ("CUDA" in txt or "cuInit" in txt or "cuMemAlloc" in txt
                                  or "cuMemGetInfo" in txt or "O_DIRECT" in txt):
            pytest.skip(txt.strip().splitlines()[-1] if txt.strip() else "skip")
        assert r.returncode == 0, txt
        assert "GGUF PLE PASS" in txt, txt
        ref = _ple_ref(Wd, emb, toks, eos, mult, offs, sizes, deq)
        cs = []
        for i in range(len(toks)):
            got = np.fromfile(out / f"H_{i}.f32", dtype=np.float32)
            assert got.size == 4 * D
            cs.append(_cos(got, ref[i]))
        print(f"  PLE {tag} step cos:", [f"{c:.6f}" for c in cs])
        assert min(cs) >= 0.9999, (tag, cs)

    # Q4_0 `.bin`
    raw4, deq4 = _mk_q4_rows(rng, NROWS)
    p4 = tmp_path / "engram_q4.bin"
    p4.write_bytes(raw4 + b"\x00" * 10240)
    assert p4.stat().st_size >= NROWS * 72 + 8192
    run_case("Q4_0", p4, np.asarray(deq4))

    # Q8_0 `.gguf`
    raw8, deq8 = _mk_q8_rows(rng, NROWS)
    p8 = tmp_path / "engram_q8.gguf"
    write_gguf_with_data(p8, [("per_layer_token_embd.weight", [128, NROWS], 8,
                               raw8 + b"\x00" * 10240)],
                         [("general.architecture", _kv_str("general.architecture", "qwen4exp"))])
    run_case("Q8_0", p8, np.asarray(deq8))

    # No Engram -> clean no-op: H stays the broadcast embedding.
    out = tmp_path / "out_none"
    r = _run(vbin, "--gguf-ple", str(model), "-", ",".join(map(str, toks)), str(out))
    assert r.returncode == 0, (r.stdout + r.stderr)
    for i, tok in enumerate(toks):
        got = np.fromfile(out / f"H_{i}.f32", dtype=np.float32)
        want = np.tile(emb[tok].astype(np.float64), 4)
        assert _cos(got, want) >= 0.999999, (i, _cos(got, want))


# ---------------------------------------------------- Phase 4a-6: MoE


def _moe_model(rng, path, gt, ut, dt, emb, toks, nex=8):
    """Build a synthetic GGUF MoE layer with 8 activated experts of mixed IQ types."""
    from gguf.quants import dequantize
    D, DFF = 2048, 512
    NTOK = emb.shape[0]

    trips, W = [], {}

    def add(name, dims, gid, raw, dval):
        trips.append((name, dims, gid, raw))
        W[name] = dval

    bits = (emb.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    add("token_embd.weight", [D, NTOK], 30, bits.tobytes(), emb.astype(np.float64))

    # Router: force top-8 = experts 0..7 (columns 8..255 are zero), with distinct
    # positive logits so ids/order are stable and weights differ per expert.
    u = emb[toks].sum(0).astype(np.float64)
    u /= np.linalg.norm(u)
    Wr = np.zeros((256, D), np.float64)
    for e in range(nex):
        Wr[e] = (e + 1) * 4.0 * u
    add("blk.0.ffn_gate_inp.weight", [D, 256], 0, Wr.astype(np.float32).tobytes(),
        Wr.astype(np.float64))

    wg = (0.1 * rng.standard_normal(D)).astype(np.float32)
    add("blk.0.ffn_gate_inp_shexp.weight", [D], 0, wg.tobytes(), wg.astype(np.float64))

    for nm, nin, nout in (("gate", D, DFF), ("up", D, DFF), ("down", DFF, D)):
        raw, deq = _mk_q8_0_ctrl(rng, nin, nout, 0.006)
        add(f"blk.0.ffn_{nm}_shexp.weight", [nin, nout], 8, raw, deq)

    from test_avx2_moe import _finite_iq, IQ_BB
    gb = nex * DFF * (D // 256)
    db = nex * D * (DFF // 256)
    for nm, gid, nblk, shape in (("gate", gt, gb, (nex, DFF, D)),
                                 ("up", ut, gb, (nex, DFF, D)),
                                 ("down", dt, db, (nex, D, DFF))):
        raw = _finite_iq(rng, gid, nblk)
        deq = dequantize(np.frombuffer(raw, np.uint8).reshape(-1, IQ_BB[gid]),
                         gguf.GGMLQuantizationType(gid)).astype(np.float64).reshape(shape)
        dims = [D, DFF, nex] if nm != "down" else [DFF, D, nex]
        add(f"blk.0.ffn_{nm}_exps.weight", dims, gid, raw, deq)

    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", 41)),
    ]
    write_gguf_with_data(path, trips, kvs)
    return W


def _moe_ref(W, x):
    from test_avx2_moe import _iq_q8_1, _iq_q8_k, _iq_q8k_deq
    D = 2048
    x = np.asarray(x, dtype=np.float64)
    logits = W["blk.0.ffn_gate_inp.weight"] @ x
    ids = np.argsort(-logits)[:8]
    mx = logits[ids[0]]
    p = np.exp(logits[ids] - mx)
    p = p / p.sum()
    q8x, d8x = _iq_q8_1(x.astype(np.float32))
    xf = (d8x.repeat(32) * q8x.astype(np.float32)).astype(np.float32)
    sg = W["blk.0.ffn_gate_shexp.weight"] @ xf
    su = W["blk.0.ffn_up_shexp.weight"] @ xf
    mid = (sg / (1.0 + np.exp(-sg))) * su
    q8m, d8m = _iq_q8_1(mid.astype(np.float32))
    midf = (d8m.repeat(32) * q8m.astype(np.float32)).astype(np.float32)
    sdown = W["blk.0.ffn_down_shexp.weight"] @ midf
    g = 1.0 / (1.0 + np.exp(-(W["blk.0.ffn_gate_inp_shexp.weight"] @ x)))
    sdown = sdown * g
    xa = _iq_q8k_deq(_iq_q8_k(xf))
    Wg = W["blk.0.ffn_gate_exps.weight"]
    Wu = W["blk.0.ffn_up_exps.weight"]
    Wd = W["blk.0.ffn_down_exps.weight"]
    y = np.zeros(D, np.float64)
    for e, w in zip(ids, p):
        gg = Wg[e] @ xa
        uu = Wu[e] @ xa
        mid_e = (gg / (1.0 + np.exp(-gg))) * uu
        mide = _iq_q8k_deq(_iq_q8_k(mid_e.astype(np.float32)))
        y += w * (Wd[e] @ mide)
    return sdown + y, ids.astype(np.uint16), p


def test_gguf_moe_forward(vbin, tmp_path):
    rng = np.random.default_rng(53)
    D, NTOK = 2048, 8
    toks = [0, 1, 2, 3, 4]
    _raw, emb = _bf16_raw(rng, D, NTOK)
    cases = [(22, 18, 21), (29, 22, 21)]
    for ci, (gt, ut, dt) in enumerate(cases):
        model = tmp_path / f"moe{ci}.gguf"
        W = _moe_model(rng, model, gt, ut, dt, emb, toks)
        outs = []
        for th in (6, 1):
            out = tmp_path / f"out{ci}_{th}"
            r = _run(vbin, "--gguf-moe", str(model), ",".join(map(str, toks)), str(out), str(th))
            txt = r.stdout + r.stderr
            if r.returncode != 0 and ("CUDA" in txt or "cuInit" in txt or "cuMemAlloc" in txt
                                      or "cuMemGetInfo" in txt):
                pytest.skip(txt.strip().splitlines()[-1] if txt.strip() else "skip")
            assert r.returncode == 0, txt
            assert "GGUF MOE PASS" in txt, txt
            outs.append(out)
        o6, o1 = outs
        cs = []
        for i in range(len(toks)):
            got = np.fromfile(o6 / f"out_{i}.f32", dtype=np.float32)
            ref, ids, pw = _moe_ref(W, emb[toks[i]])
            c = _cos(got, ref)
            cs.append(c)
            pkt = np.fromfile(o6 / f"pkt_{i}.bin", dtype=np.uint8)
            gids = pkt[2592:2608].view(np.uint16)
            gw = pkt[2560:2592].view(np.float32)
            assert np.array_equal(gids, ids), (ci, i, gids, ids)
            assert np.allclose(gw, pw, atol=2e-5), (ci, i, gw, pw)
        print(f"  MoE case {ci} ({gt},{ut},{dt}) step cos:", [f"{c:.6f}" for c in cs])
        assert min(cs) >= 0.9999, (ci, cs)
        # 1T and 6T must be bit-identical.
        for i in range(len(toks)):
            a = np.fromfile(o6 / f"out_{i}.f32", dtype=np.float32)
            b = np.fromfile(o1 / f"out_{i}.f32", dtype=np.float32)
            assert np.array_equal(a, b), (ci, i, "1T != 6T")

    # determinism on the last model
    outd = tmp_path / "det"
    r = _run(vbin, "--gguf-moe", str(model), ",".join(map(str, toks)), str(outd), "6")
    assert r.returncode == 0, (r.stdout + r.stderr)
    for i in range(len(toks)):
        a = np.fromfile(outs[0] / f"out_{i}.f32", dtype=np.float32)
        b = np.fromfile(outd / f"out_{i}.f32", dtype=np.float32)
        assert np.array_equal(a, b), (i, "repeat differs")


# ==================================================== Phase 4a-7 full stack


def _write_sparse_gguf(path, tensors, kvs, alignment=32):
    """tensors: (name, dims, gid, size_bytes, [(rel_off, bytes), ...])."""
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", len(kvs))
    for _k, v in kvs:
        header += v

    def infos(rels):
        out = b""
        for (name, dims, gid, _size, _segs), rel in zip(tensors, rels):
            out += _gstr(name) + struct.pack("<I", len(dims))
            for d in dims:
                out += struct.pack("<Q", d)
            out += struct.pack("<I", gid) + struct.pack("<Q", rel)
        return out

    header_len = len(header) + len(infos([0] * len(tensors)))
    data_start = _align_up(header_len, alignment)
    rels, cum = [], 0
    for (_n, _d, _g, size, _s) in tensors:
        cum = _align_up(cum, alignment)
        rels.append(cum)
        cum += size
    header += infos(rels)
    end = data_start + cum
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"\x00" * (data_start - len(header)))
        for (_n, _d, _g, _size, segs), rel in zip(tensors, rels):
            base = data_start + rel
            for off, b in segs:
                f.seek(base + off)
                f.write(b)
        f.truncate(end)
    return data_start


def _fold(rng, n, centre=0.0):
    wf = (1.0 + 0.1 * rng.standard_normal(n) + centre).astype(np.float32)
    return wf.tobytes(), wf.astype(np.float64)


def _fs_model(rng, path, V=16, NTOK=8, kinds=("gdn", "gdn", "qsa")):
    from test_avx2_moe import _finite_iq, IQ_BB
    D, DFF, HCN, LR = 2048, 512, 4 * 2048, 256
    NEX = 256
    FILLED = 8
    nlayers = len(kinds)  # e.g. (0 GDN, 1 GDN+PLE, 2 QSA)
    mult = [1000003, 1000033, 1000037]
    offs = [h * 16 for h in range(16)]
    sizes = [16] * 16
    eos = 5

    tensors, M = [], {"layers": [], "V": V, "ids_meta": (mult, offs, sizes, eos)}

    def norm(name, n, centre=0.0):
        raw, deq = _fold(rng, n, centre)
        tensors.append((name, [n], 0, len(raw), [(0, raw)]))
        return deq

    def q8(name, nin, nout, d=2.0 ** -13):
        raw, deq = _mk_q8_0_ctrl(rng, nin, nout, d)
        tensors.append((name, [nin, nout], 8, len(raw), [(0, raw)]))
        return deq

    def bf(name, nin, nout):
        raw, deq = _bf16_raw(rng, nin, nout)
        tensors.append((name, [nin, nout], 30, len(raw), [(0, raw)]))
        return deq

    def f32(name, vals):
        raw = vals.astype(np.float32).tobytes()
        tensors.append((name, [vals.size], 0, len(raw), [(0, raw)]))
        return vals.astype(np.float64)

    def f32mat(name, W):
        Wf = np.ascontiguousarray(W, dtype=np.float32)
        nout, nin = Wf.shape
        tensors.append((name, [nin, nout], 0, Wf.nbytes, [(0, Wf.tobytes())]))
        return Wf.astype(np.float64)

    # token embedding
    er, ed = _bf16_raw(rng, D, NTOK)
    tensors.append(("token_embd.weight", [D, NTOK], 30, len(er), [(0, er)]))
    M["emb"] = ed

    # PLE metadata + tensors (layer 1)
    ple = {"pk": bf("blk.1.ple_key.weight", D, HCN),
           "pv": bf("blk.1.ple_value.weight", D, D),
           "pnk": norm("blk.1.ple_norm_key.weight", HCN),
           "pnq": norm("blk.1.ple_norm_query.weight", HCN),
           "pnc": norm("blk.1.ple_norm_conv.weight", HCN)}
    cr, cd = _bf16_raw(rng, 4, HCN)
    tensors.append(("blk.1.ple_conv1d.weight", [4, HCN], 30, len(cr), [(0, cr)]))
    ple["conv"] = cd
    M["ple"] = ple

    for l, kind in enumerate(kinds):
        hc = {}
        hc["an"] = norm(f"blk.{l}.hc_attn_norm.weight", HCN)
        hc["adi"] = q8(f"blk.{l}.hc_attn_down_inject.weight", HCN, LR + 4)
        hc["au"] = q8(f"blk.{l}.hc_attn_up.weight", LR, HCN)
        hc["hn"] = norm(f"blk.{l}.hc_ffn_norm.weight", HCN)
        hc["hdi"] = q8(f"blk.{l}.hc_ffn_down_inject.weight", HCN, LR + 4)
        hc["hu"] = q8(f"blk.{l}.hc_ffn_up.weight", LR, HCN)
        # Deterministic routing: all-zero logits make qwen4_router_top8 pick
        # experts 0..7 (lowest-id tie-break) with equal 1/8 weights, independent
        # of the activation, so runtime and NumPy reference always agree.
        ginp = np.zeros((256, D), np.float32)
        moe = {"ginp": f32mat(f"blk.{l}.ffn_gate_inp.weight", ginp),
               "gins": f32(f"blk.{l}.ffn_gate_inp_shexp.weight", rng.standard_normal(D) * 0.1),
               "gsh": q8(f"blk.{l}.ffn_gate_shexp.weight", D, DFF),
               "ush": q8(f"blk.{l}.ffn_up_shexp.weight", D, DFF),
               "dsh": q8(f"blk.{l}.ffn_down_shexp.weight", DFF, D)}
        exps = {}
        for nm, gid, nbi in (("gate", 16, 8), ("up", 16, 8), ("down", 22, 2)):
            bb = IQ_BB[gid]
            rows = DFF if nm != "down" else D
            per_exp_blocks = rows * nbi
            gstride = per_exp_blocks * bb
            segs, raws = [], []
            for e in range(FILLED):
                raw = _fs_iq_ctrl(rng, gid, per_exp_blocks)
                raws.append(raw)
                segs.append((e * gstride, raw))
            dims = [D, DFF, NEX] if nm != "down" else [DFF, D, NEX]
            tensors.append((f"blk.{l}.ffn_{nm}_exps.weight", dims, gid, NEX * gstride, segs))
            exps[nm] = (raws, gid, nbi)
        moe["exps"] = exps
        ly = {"kind": kind, "hc": hc, "moe": moe}
        if kind == "gdn":
            g = {}
            g["qkv"] = q8(f"blk.{l}.attn_qkv_gate.weight", D, 12288)
            g["ba"] = bf(f"blk.{l}.ssm_beta_alpha.weight", D, 64)
            A = rng.uniform(3.0, 7.0, 32).astype(np.float32)
            g["a"] = f32(f"blk.{l}.ssm_a", -A)
            g["dt"] = f32(f"blk.{l}.ssm_dt.bias", (1.0 + 0.2 * rng.standard_normal(32)).astype(np.float32))
            cw = (0.3 * rng.standard_normal((8192, 4))).astype(np.float32)
            tensors.append((f"blk.{l}.ssm_conv1d.weight", [4, 8192], 0, cw.nbytes, [(0, cw.tobytes())]))
            g["conv"] = cw.astype(np.float64)
            g["nrm"] = f32(f"blk.{l}.ssm_norm.weight", (1.0 + 0.05 * rng.standard_normal(128)).astype(np.float32))
            g["sout"] = q8(f"blk.{l}.ssm_out.weight", 4096, D)
            ly["gdn"] = g
        else:
            qs = {}
            qs["aq"] = q8(f"blk.{l}.attn_q.weight", D, 8192)
            qs["ak"] = bf(f"blk.{l}.attn_k.weight", D, 512)
            qs["av"] = bf(f"blk.{l}.attn_v.weight", D, 512)
            qs["ao"] = q8(f"blk.{l}.attn_output.weight", 4096, D)
            qs["qn"] = norm(f"blk.{l}.attn_q_norm.weight", 256)
            qs["kn"] = norm(f"blk.{l}.attn_k_norm.weight", 256)
            qs["iq"] = bf(f"blk.{l}.indexer.q_proj.weight", D, 512)
            qs["ik"] = bf(f"blk.{l}.indexer.k_proj.weight", D, 128)
            qs["iqn"] = norm(f"blk.{l}.indexer.q_norm.weight", 128)
            qs["ikn"] = norm(f"blk.{l}.indexer.k_norm.weight", 128)
            ly["qsa"] = qs
        M["layers"].append(ly)

    M["ohc_norm"] = norm("output_hc_norm.weight", HCN, centre=3.33)
    M["ohc_down"] = bf("output_hc_down.weight", HCN, LR)
    M["ohc_up"] = bf("output_hc_up.weight", LR, HCN)
    oraw = _mk_quant(rng, 14, D, V)
    tensors.append(("output.weight", [D, V], 14, len(oraw), [(0, oraw)]))
    from gguf.quants import dequantize
    M["out_w"] = dequantize(np.frombuffer(oraw, np.uint8).reshape(V, -1),
                            gguf.GGMLQuantizationType(14)).astype(np.float64)
    # skipped MTP tensor
    mraw = _mk_quant(rng, 8, 32, 1)
    tensors.append(("blk.40.mtp.weight", [32, 1], 8, len(mraw), [(0, mraw)]))

    kvs = [
        ("general.architecture", _kv_str("general.architecture", "qwen4exp")),
        ("qwen4exp.block_count", _kv_u32("qwen4exp.block_count", nlayers + 1)),
        ("qwen4exp.rope.freq_base", _kv_f32("qwen4exp.rope.freq_base", 1.0e7)),
        ("tokenizer.ggml.eos_token_id", _kv_u32("tokenizer.ggml.eos_token_id", eos)),
        ("qwen4exp.ple.layer_multipliers", _kv_i64_array("qwen4exp.ple.layer_multipliers", mult)),
        ("qwen4exp.ple.head_offsets", _kv_i64_array("qwen4exp.ple.head_offsets", offs)),
        ("qwen4exp.ple.head_vocab_sizes", _kv_i64_array("qwen4exp.ple.head_vocab_sizes", sizes)),
    ]
    _write_sparse_gguf(path, tensors, kvs)
    return M


def _fs_iq_ctrl(rng, qtype, nblocks, d=2.0 ** -13):
    """IQ blocks with a controlled fp16 `d` (offset 0) so the deep chain stays
    well conditioned. Only valid for types whose scale is at byte 0 (not IQ1_M)."""
    from test_avx2_moe import IQ_BB

    bb = IQ_BB[qtype]
    raw = bytearray(rng.integers(0, 256, nblocks * bb, dtype=np.uint8).tobytes())
    db = np.float16(d).tobytes()
    for i in range(nblocks):
        off = i * bb
        raw[off] = db[0]
        raw[off + 1] = db[1]
    return raw


def _fs_exp_deq(exps, nm, e, layer, cache):
    """Dequantise one routed expert of one projection (cached per layer)."""
    from test_avx2_moe import IQ_BB
    from gguf.quants import dequantize

    ck = (layer, nm, e)
    if ck in cache:
        return cache[ck]
    raws, gid, _nbi = exps[nm]
    arr = dequantize(np.frombuffer(raws[e], np.uint8).reshape(-1, IQ_BB[gid]),
                     gguf.GGMLQuantizationType(gid)).astype(np.float64)
    shape = (512, 2048) if nm != "down" else (2048, 512)
    arr = arr.reshape(shape)
    cache[ck] = arr
    return arr


def _fs_hc_mix(hcd, kn, kdi, ku, H):
    """gguf_hc_pre: xn, fused down|inject, silu(down/4), sigmoid up, mean mix."""
    HCS, D = 4, 2048
    xn = _grouped_rms(H, hcd[kn], D)
    q = _q8_1_dev(xn).astype(np.float64)
    out = hcd[kdi] @ q  # [LR + 4]
    down, injl = out[:256], out[256:]
    mid = _silu(down / HCS)
    qm = _q8_1_dev(mid).astype(np.float64)
    u = _sigmoid(hcd[ku] @ qm)
    inj = 2.0 * _sigmoid(injl / HCS)
    mixed = (u.reshape(HCS, D) * xn.reshape(HCS, D)).mean(0)
    return inj, mixed


def _fs_gdn_step(g, x, st):
    """One GDN token with the tiled (hv & 15) V-head pairing, state in `st`."""
    D, HK, HV, HD, K = 2048, 16, 32, 128, 4
    KEY, VAL = HK * HD, HV * HD
    CONV = 2 * KEY + VAL
    eps = 1e-6
    conv_w = g["conv"]
    ring, S = st["ring"], st["S"]
    x = np.asarray(x, np.float64)
    qkvz = g["qkv"] @ _q8_1_dev(x).astype(np.float64)
    ba = g["ba"] @ x
    beta_logit, alpha = ba[:HV], ba[HV:2 * HV]
    pre, z = qkvz[:CONV], qkvz[CONV:]
    acc = (conv_w[:, 3] * pre + ring[:, 0] * conv_w[:, 0] + ring[:, 1] * conv_w[:, 1]
           + ring[:, 2] * conv_w[:, 2])
    cstep = _silu(acc)
    st["ring"] = np.stack([ring[:, 1], ring[:, 2], pre], axis=1)
    q = cstep[:KEY].reshape(HK, HD)
    k = cstep[KEY:2 * KEY].reshape(HK, HD)
    v = cstep[2 * KEY:CONV].reshape(HV, HD)
    q = q / np.sqrt((q * q).sum(1, keepdims=True) + eps) / np.sqrt(HD)
    k = k / np.sqrt((k * k).sum(1, keepdims=True) + eps)
    ap = alpha + g["dt"]
    sp = np.where(ap > 20.0, ap, np.log1p(np.exp(np.minimum(ap, 700.0))))
    decay = np.exp(g["a"] * sp)
    beta = _sigmoid(beta_logit)
    o = np.zeros((HV, HD))
    for hv in range(HV):
        hk = hv % HK
        Sh = decay[hv] * S[hv]
        vhat = Sh @ k[hk]
        dv = beta[hv] * (v[hv] - vhat)
        Sh = Sh + np.outer(dv, k[hk])
        S[hv] = Sh
        o[hv] = Sh @ q[hk]
    st["S"] = S
    ss = (o * o).sum(1, keepdims=True)
    sc = 1.0 / np.sqrt(ss / HD + eps)
    y = o * sc * g["nrm"] * _sigmoid(z.reshape(HV, HD))
    return g["sout"] @ _q8_1_dev(y.reshape(-1)).astype(np.float64)


def _fs_qsa_step(qs, x, pos, st, theta):
    """One dense QSA token (indexer bypass is the small-context path)."""
    D, HQ, HKV, HD, IH, IHD, RATIO, ROT = 2048, 16, 2, 256, 4, 128, 4, 64
    qdim, kvdim = HQ * HD, HKV * HD
    x = np.asarray(x, np.float64)
    q8x = _q8_1_dev(x).astype(np.float64)
    qg = qs["aq"] @ q8x
    qq = qg.reshape(HQ, 2, HD)[:, 0, :].reshape(-1)
    gate = qg.reshape(HQ, 2, HD)[:, 1, :].reshape(-1)
    kt = qs["ak"] @ x
    vt = qs["av"] @ x
    ixk = qs["ik"] @ x
    cos, sin = _rope_cs(pos, theta, ROT)
    qq = _rope_heads(_rms_heads(qq, qs["qn"], HQ, HD), cos, sin, HQ, HD, ROT)
    kt = _rope_heads(_rms_heads(kt, qs["kn"], HKV, HD), cos, sin, HKV, HD, ROT)
    st["kc"][pos] = _q8_0_dev(kt)
    st["vc"][pos] = _q8_0_dev(vt)
    st["roll"] = st["roll"] + ixk
    if pos % RATIO == RATIO - 1:
        mean = st["roll"] / RATIO
        mean = mean * (1.0 / np.sqrt((mean * mean).sum() / IHD + 1e-6)) * qs["ikn"]
        gc, gs = _rope_cs(pos - pos % RATIO, theta, ROT)
        st["idx"][pos // RATIO] = _rope_heads(mean, gc, gs, 1, IHD, ROT)
        st["roll"] = np.zeros(IHD)
    nval = pos + 1
    hpb = HQ // HKV
    o = np.zeros((HQ, HD))
    for h in range(HQ):
        kv = h // hpb
        sc = (st["kc"][:nval, kv * HD:(kv + 1) * HD] @ qq[h * HD:(h + 1) * HD]) / np.sqrt(HD)
        p = np.exp(sc - sc.max())
        p /= p.sum()
        o[h] = p @ st["vc"][:nval, kv * HD:(kv + 1) * HD]
    y = o.reshape(-1) * _sigmoid(gate)
    return qs["ao"] @ _q8_1_dev(y).astype(np.float64)


def _fs_ple_step(pl, H, hist, pos, engram_deq, meta, st):
    """gguf_ple_submit/inject for one token: 16-row gather -> gate -> dilated conv."""
    HCS, D = 4, 2048
    hcsz = HCS * D
    mult, offs, sizes, pad = meta
    rows = _ple_rows(hist, pos, mult, offs, sizes, pad)
    gathered = np.concatenate([engram_deq[r] for r in rows]).astype(np.float64)
    xple = _q8_1_rt(gathered)
    key = pl["pk"] @ xple
    val = pl["pv"] @ xple
    kn = _grouped_rms_n(key, pl["pnk"], HCS, D)
    qn = _grouped_rms_n(H, pl["pnq"], HCS, D)
    gated = np.zeros(hcsz)
    for s in range(HCS):
        gg = float(np.dot(kn[s * D:(s + 1) * D], qn[s * D:(s + 1) * D]) / np.sqrt(D))
        sg = 0.5 if gg == 0 else 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(max(abs(gg), 1e-6)), gg)))
        gated[s * D:(s + 1) * D] = sg * val
    normed = _grouped_rms_n(gated, pl["pnc"], HCS, D)
    conv = np.zeros(hcsz)
    cw = pl["conv"]
    state = st["conv"]
    for c in range(hcsz):
        a = cw[c, 0] * state[c, 0] + cw[c, 1] * state[c, 3] + cw[c, 2] * state[c, 6] + cw[c, 3] * normed[c]
        conv[c] = a / (1.0 + np.exp(-a))
    st["conv"] = np.concatenate([state[:, 1:], normed[:, None]], axis=1)
    return H + gated + conv


def _fs_moe_step(ly, x, layer, cache):
    """gguf_moe_step: F32 router -> shared expert (Q8_1) || routed IQ experts."""
    from test_avx2_moe import _iq_q8_1, _iq_q8_k, _iq_q8k_deq
    D, DFF = 2048, 512
    moe = ly["moe"]
    x = np.asarray(x, np.float64)
    logits = moe["ginp"] @ x
    ids = np.argsort(-logits, kind="stable")[:8]
    mx = logits[ids[0]]
    p = np.exp(logits[ids] - mx)
    p = p / p.sum()
    x32 = x.astype(np.float32)
    q8x, d8x = _iq_q8_1(x32)
    xf = (d8x.repeat(32) * q8x.astype(np.float32)).astype(np.float32)
    sg = moe["gsh"] @ xf
    su = moe["ush"] @ xf
    mid = _silu(sg) * su
    q8m, d8m = _iq_q8_1(mid.astype(np.float32))
    midf = (d8m.repeat(32) * q8m.astype(np.float32)).astype(np.float32)
    sdown = moe["dsh"] @ midf
    g = _sigmoid(moe["gins"] @ x)
    sdown = sdown * g
    xa = _iq_q8k_deq(_iq_q8_k(xf))
    y = np.zeros(D)
    for e, w in zip(ids, p):
        if e >= 8:
            continue
        gg = _fs_exp_deq(moe["exps"], "gate", e, layer, cache) @ xa
        uu = _fs_exp_deq(moe["exps"], "up", e, layer, cache) @ xa
        mid_e = _silu(gg) * uu
        mide = _iq_q8k_deq(_iq_q8_k(mid_e.astype(np.float32)))
        y += w * (_fs_exp_deq(moe["exps"], "down", e, layer, cache) @ mide)
    return sdown + y


def _fs_forward(M, toks, engram_deq=None, theta=1.0e7):
    """Independent NumPy reference for gguf_forward_token over a token list."""
    D, HCS = 2048, 4
    meta = M["ids_meta"]
    pad = meta[3] if meta[3] > 0 else 248044
    meta = (meta[0], meta[1], meta[2], pad)
    nt = len(toks)
    hist = [0] * 8
    pl_st = {"conv": np.zeros((HCS * D, 9))}
    CONV = 2 * (16 * 128) + 32 * 128
    gdn_st = {l: {"S": np.zeros((32, 128, 128)), "ring": np.zeros((CONV, 3))}
              for l, ly in enumerate(M["layers"]) if ly["kind"] == "gdn"}
    qsa_st = {l: {"kc": np.zeros((nt, 512)), "vc": np.zeros((nt, 512)),
                  "idx": np.zeros((nt // 4 + 1, 128)), "roll": np.zeros(128)}
              for l, ly in enumerate(M["layers"]) if ly["kind"] == "qsa"}
    cache = {}
    logits_list = []
    for pos, tok in enumerate(toks):
        hist[pos & 7] = tok
        H = np.tile(M["emb"][tok].astype(np.float64), HCS)
        for l, ly in enumerate(M["layers"]):
            if l == 1 and engram_deq is not None:
                H = _fs_ple_step(M["ple"], H, hist, pos, engram_deq, meta, pl_st)
            inj, mixed = _fs_hc_mix(ly["hc"], "an", "adi", "au", H)
            if ly["kind"] == "gdn":
                y = _fs_gdn_step(ly["gdn"], mixed, gdn_st[l])
            else:
                y = _fs_qsa_step(ly["qsa"], mixed, pos, qsa_st[l], theta)
            H = H + (inj[:, None] * y[None, :]).reshape(-1)
            inj, mixed = _fs_hc_mix(ly["hc"], "hn", "hdi", "hu", H)
            y = _fs_moe_step(ly, mixed, l, cache)
            H = H + (inj[:, None] * y[None, :]).reshape(-1)
        xn = _grouped_rms(H, M["ohc_norm"], D)
        down = M["ohc_down"] @ xn
        mid = _silu(down / HCS)
        u = _sigmoid(M["ohc_up"] @ mid)
        fout = (u.reshape(HCS, D) * xn.reshape(HCS, D)).mean(0)
        logits_list.append(M["out_w"] @ _q8_1_dev(fout).astype(np.float64))
    return logits_list


def test_gguf_full_forward(vbin, tmp_path):
    """Full 3-layer (2 GDN + 1 QSA) forward over both Engram formats + none.

    Exercises the composed `gguf_forward_token`: BF16 embed -> PLE -> HC pre/post
    mixers -> GDN (tiled V-heads) / QSA (deinterleave, Q8_0 KV, indexer) -> MoE
    (F32 router, shared expert, mixed IQ routed) -> final HC -> Q6_K head, with
    an EOS in the token stream to reset the PLE n-gram segment. Every step's
    logits must match the independent NumPy reference, and a reset+replay must
    be bit-identical.
    """
    rng = np.random.default_rng(67)
    D, NTOK, V = 2048, 16, 16
    toks = [0, 1, 5, 2, 3]
    model = tmp_path / "fs.gguf"
    M = _fs_model(rng, model, V=V, NTOK=NTOK)

    NROWS = 256
    raw4, deq4 = _mk_q4_rows(rng, NROWS)
    p4 = tmp_path / "engram_q4.bin"
    p4.write_bytes(raw4 + b"\x00" * 10240)
    raw8, deq8 = _mk_q8_rows(rng, NROWS)
    p8 = tmp_path / "engram_q8.gguf"
    write_gguf_with_data(p8, [("per_layer_token_embd.weight", [128, NROWS], 8,
                               raw8 + b"\x00" * 10240)],
                         [("general.architecture", _kv_str("general.architecture", "qwen4exp"))])

    cases = [("Q4_0", p4, np.asarray(deq4)),
             ("Q8_0", p8, np.asarray(deq8)),
             ("none", "-", None)]

    for tag, engram, deq in cases:
        out = tmp_path / f"fs_{tag}"
        tokstr = ",".join(map(str, toks))
        r = _run(vbin, "--gguf-logits", str(model), tokstr, str(out), str(engram), "64")
        txt = r.stdout + r.stderr
        if r.returncode != 0 and ("CUDA" in txt or "cuInit" in txt or "cuMemAlloc" in txt
                                  or "cuMemGetInfo" in txt or "O_DIRECT" in txt):
            pytest.skip(txt.strip().splitlines()[-1] if txt.strip() else "skip")
        assert r.returncode == 0, txt
        assert "GGUF LOGITS PASS" in txt, txt

        ref = _fs_forward(M, toks, engram_deq=deq)
        cs = []
        for i in range(len(toks)):
            got = np.fromfile(out / f"logits_{i}.f32", dtype=np.float32)
            assert got.size == V, (tag, i, got.size)
            cs.append(_cos(got, ref[i]))
            # reset+replay must be bit-identical to pass 0
            got2 = np.fromfile(out / f"logits2_{i}.f32", dtype=np.float32)
            assert np.array_equal(got, got2), (tag, i, "replay differs")
        print(f"  full-stack {tag} step cos:", [f"{c:.6f}" for c in cs])
        assert min(cs) >= 0.9999, (tag, cs)


def test_gguf_cli_smoke(vbin, tmp_path):
    """--gguf-gen is deterministic and --gguf-serve speaks the .q4e protocol."""
    rng = np.random.default_rng(71)
    model = tmp_path / "sm.gguf"
    _fs_model(rng, model, V=16, NTOK=16)
    toks = "0,1,2"

    def skippable(r):
        txt = r.stdout + r.stderr
        return r.returncode != 0 and ("CUDA" in txt or "cuInit" in txt or "cuMemAlloc" in txt
                                      or "cuMemGetInfo" in txt or "O_DIRECT" in txt)

    r1 = _run(vbin, "--gguf-gen", str(model), toks, "4", "-", "64")
    if skippable(r1):
        pytest.skip((r1.stdout + r1.stderr).strip().splitlines()[-1])
    assert r1.returncode == 0, (r1.stdout + r1.stderr)
    out1 = r1.stdout + r1.stderr
    assert "GGUF GEN" in out1 and "DONE" in out1, out1
    ids1 = [ln for ln in out1.splitlines() if ln.startswith("TOK ")]
    assert len(ids1) == 4, out1

    r2 = _run(vbin, "--gguf-gen", str(model), toks, "4", "-", "64")
    assert r2.returncode == 0, (r2.stdout + r2.stderr)
    ids2 = [ln for ln in (r2.stdout + r2.stderr).splitlines() if ln.startswith("TOK ")]
    assert ids1 == ids2, (ids1, ids2)

    # Serve: RESET then a greedy GEN, then QUIT, fed over stdin.
    stdin = "RESET\nGEN 2 0 1 0 0\nQUIT\n"
    r3 = subprocess.run([str(vbin), "--gguf-serve", str(model), "-", "6", "64"],
                        input=stdin, capture_output=True, text=True, timeout=300)
    out3 = r3.stdout + r3.stderr
    if skippable(r3):
        pytest.skip(out3.strip().splitlines()[-1])
    assert r3.returncode == 0, out3
    assert "READY engram=false" in out3, out3
    assert "OK RESET pos=0" in out3, out3
    assert out3.count("TOK ") >= 2, out3
