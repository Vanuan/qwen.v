"""Routed-expert path (option b): parity, Q3_K gate, cold-DDR4 benchmark.

The cross-language test is the important one: it builds an expert with
`q4format` and compares this kernel against a Python reconstruction, so a
byte-layout error cannot hide behind the C code's own reference.
"""

import shutil
import struct
import subprocess

import numpy as np
import pytest

import q3kformat as q3
import q4format as q4
import repack

CC = shutil.which("gcc")
CSRC = repack.REPO / "csrc"

pytestmark = pytest.mark.skipif(
    CC is None or not (CSRC / "avx2_moe.c").exists(), reason="gcc or sources missing"
)

D_MODEL = 2048
D_FF = 512
K = 8
GU = D_FF * (D_MODEL // 32) * 18
DOWN = D_MODEL * (D_FF // 32) * 18


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("moe") / "test_avx2_moe"
    r = subprocess.run(
        [CC, "-O3", "-mavx2", "-mfma", "-mf16c", "-pthread", "-std=c11",
         "-Wall", "-Wextra", f"-I{CSRC}",
         "-o", str(out), str(CSRC / "avx2_moe.c"), str(CSRC / "test_avx2_moe.c"), "-lm"],
        capture_output=True, text=True, timeout=600,
    )
    assert r.returncode == 0, (r.stdout + r.stderr)
    return out


def test_selftest_and_q3k_gate(exe):
    r = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)
    assert "SELFTEST PASS" in r.stdout, r.stdout
    # default pool size is the physical-core count, not the SMT count
    assert "threads=6" in r.stdout, r.stdout
    # the Q3_K path is live (its math is gated below against Python)
    assert "Q3_K path: rc=0" in r.stdout, r.stdout


def _q8_1(x):
    """Mirror avx2_moe_quantize_q8_1 exactly (amax/127, half-even rounding)."""
    nb = x.size // 32
    xb = x.reshape(nb, 32).astype(np.float32)
    amax = np.abs(xb).max(axis=1).astype(np.float32)
    d = np.zeros(nb, np.float32)
    inv = np.zeros(nb, np.float32)
    nz = amax > 0
    d[nz] = (amax[nz] / np.float32(127.0)).astype(np.float32)
    inv[nz] = (np.float32(127.0) / amax[nz]).astype(np.float32)
    q = np.rint(xb * inv[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127)
    s = np.zeros(nb, np.float32)
    s[nz] = (d[nz] * q[nz].sum(axis=1).astype(np.float32)).astype(np.float32)
    q = np.where(nz[:, None], q, 0).astype(np.int8)
    return q.reshape(-1), d, s


def _q8_k(x):
    """Mirror avx2_moe_quantize_q8_k exactly (amax/127, half-even rounding)."""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    nbk = x.size // 256
    xb = x.reshape(nbk, 256)
    amax = np.abs(xb).max(axis=1).astype(np.float32)
    d = np.zeros(nbk, np.float32)
    inv = np.zeros(nbk, np.float32)
    nz = amax > 0
    d[nz] = (amax[nz] / np.float32(127.0)).astype(np.float32)
    inv[nz] = (np.float32(127.0) / amax[nz]).astype(np.float32)
    q = np.zeros_like(xb, dtype=np.int32)
    q[nz] = np.rint(xb[nz] * inv[nz, None]).astype(np.int32)
    q = np.clip(q, -128, 127)
    bsums = q.reshape(nbk, 16, 16).sum(axis=2).astype(np.int16)
    return q.astype(np.int8).reshape(-1), d, bsums


def _q8_k_deq(x):
    q, d, _ = _q8_k(x)
    return d.repeat(256) * q.astype(np.float32)


def _q8_1_deq(x):
    q, d, _ = _q8_1(np.asarray(x, np.float32))
    return d.repeat(32) * q.astype(np.float32)


def _deq(blob, rows, cols):
    return q4.dequantize(np.frombuffer(blob, np.uint8)).reshape(rows, cols).astype(np.float32)


def test_cross_language_against_q4format(exe, tmp_path):
    rng = np.random.default_rng(11)
    wg = (rng.standard_normal((D_FF, D_MODEL)) * 0.02).astype(np.float32)
    wu = (rng.standard_normal((D_FF, D_MODEL)) * 0.02).astype(np.float32)
    wd = (rng.standard_normal((D_MODEL, D_FF)) * 0.02).astype(np.float32)
    blob = (q4.quantize(wg.ravel()).tobytes()
            + q4.quantize(wu.ravel()).tobytes()
            + q4.quantize(wd.ravel()).tobytes())
    assert len(blob) == 2 * GU + DOWN == repack.derive(repack.model("full"))["expert_bytes"]

    x = rng.standard_normal(D_MODEL).astype(np.float32)
    (tmp_path / "w.bin").write_bytes(blob)
    x.tofile(tmp_path / "x.bin")

    r = subprocess.run([str(exe), "--dot", str(tmp_path / "w.bin"), str(tmp_path / "x.bin"),
                        str(tmp_path / "y.bin")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)
    y = np.fromfile(tmp_path / "y.bin", dtype=np.float32)

    q, d, _ = _q8_1(x)
    xd = (d.repeat(32) * q.astype(np.float32))

    g = _deq(blob[:GU], D_FF, D_MODEL) @ xd
    u = _deq(blob[GU:2 * GU], D_FF, D_MODEL) @ xd
    mid = (g / (np.float32(1.0) + np.exp(-g))) * u

    mq, md, _ = _q8_1(mid.astype(np.float32))
    mid_dq = md.repeat(32) * mq.astype(np.float32)
    ref = _deq(blob[2 * GU:], D_MODEL, D_FF) @ mid_dq

    cos = float(y @ ref / (np.linalg.norm(y) * np.linalg.norm(ref)))
    rel = float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))
    assert cos > 0.999999, (cos, rel)
    assert rel < 1e-3, (cos, rel)


def test_cross_language_q3k_against_python(exe, tmp_path):
    """Q3_K: one expert blob -> AVX2 layer vs a Python decoding of the same bytes."""
    rng = np.random.default_rng(29)
    wg = (rng.standard_normal((D_FF, D_MODEL)) * 0.02).astype(np.float32)
    wu = (rng.standard_normal((D_FF, D_MODEL)) * 0.02).astype(np.float32)
    wd = (rng.standard_normal((D_MODEL, D_FF)) * 0.02).astype(np.float32)
    bg = q3.quantize(wg.ravel())
    bu = q3.quantize(wu.ravel())
    bd = q3.quantize(wd.ravel())
    blob = bg.tobytes() + bu.tobytes() + bd.tobytes()
    assert len(bg) == D_FF * (D_MODEL // 256) * 110
    assert len(blob) == 1_351_680  # repack's Q3_K expert_bytes

    x = rng.standard_normal(D_MODEL).astype(np.float32)
    (tmp_path / "w3.bin").write_bytes(blob)
    x.tofile(tmp_path / "x.bin")

    r = subprocess.run([str(exe), "--dot3k", str(tmp_path / "w3.bin"), str(tmp_path / "x.bin"),
                        str(tmp_path / "y.bin")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)
    y = np.fromfile(tmp_path / "y.bin", dtype=np.float32)

    # The kernel sees Q8_1 from the router, dequantises it, then re-quantises to
    # Q8_K.  Mirror every rounding step.
    xd = _q8_k_deq(_q8_1_deq(x))
    g = q3.dequantize(bg).reshape(D_FF, D_MODEL) @ xd
    u = q3.dequantize(bu).reshape(D_FF, D_MODEL) @ xd
    mid = (g / (np.float32(1.0) + np.exp(-g))) * u
    ref = q3.dequantize(bd).reshape(D_MODEL, D_FF) @ _q8_k_deq(mid.astype(np.float32))

    cos = float(y @ ref / (np.linalg.norm(y) * np.linalg.norm(ref)))
    rel = float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))
    assert cos > 0.99999, (cos, rel)
    assert rel < 2e-3, (cos, rel)


def test_chunk_matches_per_token_layer(exe):
    """Batched (CSR, expert-id order) == per-token (rank order) to float noise."""
    r = subprocess.run([str(exe), "--chunk"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)
    assert "CHUNK PASS" in r.stdout, r.stdout


def test_bench_runs_and_reports_default_threads(exe):
    r = subprocess.run([str(exe), "--bench", "1"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)
    assert "threads=6" in r.stdout, r.stdout
    gbs = float(r.stdout.split("gbs=")[1].split()[0])
    assert gbs > 5.0, r.stdout


# --------------------------------------------------------------- GGUF IQ path
gguf = pytest.importorskip("gguf")

IQ_BB = {21: 110, 22: 82, 18: 98, 17: 74, 16: 66, 29: 56}


def _finite_iq(rng, qtype, nblocks):
    bb = IQ_BB[qtype]
    raw = bytearray(rng.integers(0, 256, nblocks * bb, dtype=np.uint8).tobytes())
    for i in range(nblocks):
        off = i * bb
        if qtype == 29:  # IQ1_M: d is packed in the top nibbles of scales[0..7]
            for wi in range(4):
                o = off + 48 + 2 * wi
                v = (raw[o] | (raw[o + 1] << 8)) & 0x0FFF | 0x3000
                raw[o] = v & 0xFF
                raw[o + 1] = (v >> 8) & 0xFF
        else:  # force a finite fp16 d = 0.5
            raw[off] = 0x00
            raw[off + 1] = 0x38
    return bytes(raw)


def _iq_q8_1(x):
    x = np.asarray(x, np.float32)
    nb = x.size // 32
    q = np.zeros(x.size, np.int8)
    d = np.zeros(nb, np.float32)
    for b in range(nb):
        blk = x[b * 32:(b + 1) * 32]
        amax = np.float32(np.max(np.abs(blk)))
        if amax == 0:
            continue
        d[b] = np.float32(amax / np.float32(127.0))
        idr = np.float32(np.float32(127.0) / amax)
        q[b * 32:(b + 1) * 32] = np.clip(np.rint(np.float32(blk * idr)), -128, 127).astype(np.int8)
    return q, d


def _iq_q8_k(x):
    x = np.asarray(x, np.float32)
    nb = x.size // 256
    out = bytearray()
    for k in range(nb):
        xb = x[k * 256:(k + 1) * 256]
        amax = np.float32(np.max(np.abs(xb)))
        d = np.float32(0.0)
        qs = np.zeros(256, np.int8)
        if amax != 0:
            d = np.float32(amax / np.float32(127.0))
            idr = np.float32(np.float32(127.0) / amax)
            qs = np.clip(np.rint(np.float32(xb * idr)), -128, 127).astype(np.int8)
        out += struct.pack("<f", float(d)) + qs.tobytes()
        out += b"".join(struct.pack("<h", int(qs[s * 16:(s + 1) * 16].astype(np.int32).sum())) for s in range(16))
    return bytes(out)


def _iq_q8k_deq(qk):
    nb = len(qk) // 292
    parts = []
    for k in range(nb):
        b = qk[k * 292:(k + 1) * 292]
        d = struct.unpack("<f", b[:4])[0]
        parts.append(d * np.frombuffer(b[4:260], np.int8).astype(np.float64))
    return np.concatenate(parts)


def _iq_cos(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.mark.parametrize("qtype", [21, 22, 18, 17, 16, 29])
@pytest.mark.parametrize("nbin", [8, 2])
def test_iq_dot_parity(exe, tmp_path, qtype, nbin):
    from gguf.quants import dequantize

    rng = np.random.default_rng(qtype * 1000 + nbin)
    nrow = 8
    raw = _finite_iq(rng, qtype, nrow * nbin)
    x = (rng.standard_normal(nbin * 256) * 1.3).astype(np.float32)
    xk = _iq_q8_k(x)

    W = tmp_path / "w.bin"; W.write_bytes(raw)
    X = tmp_path / "x.bin"; X.write_bytes(xk)
    OUT = tmp_path / "o.bin"
    r = subprocess.run([str(exe), "--dotiq", str(qtype), str(W), str(X), str(OUT),
                        str(nrow), str(nbin)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)
    y = np.fromfile(OUT, np.float32)
    wd = dequantize(np.frombuffer(raw, np.uint8).reshape(nrow * nbin, IQ_BB[qtype]),
                    gguf.GGMLQuantizationType(qtype)).astype(np.float64).reshape(nrow, nbin * 256)
    ref = wd @ _iq_q8k_deq(xk)
    c = _iq_cos(y, ref)
    assert c >= 0.999999, (qtype, nbin, c)


@pytest.mark.parametrize("gt,ut,dt", [(16, 18, 21), (29, 22, 21)])
def test_gguf_moe_mixed(exe, tmp_path, gt, ut, dt):
    from gguf.quants import dequantize

    rng = np.random.default_rng(gt * 7 + ut * 3 + dt)
    nex, nbi, nbf = 8, 8, 2
    gblocks = nex * 512 * nbi
    ublocks = nex * 512 * nbi
    dblocks = nex * 2048 * nbf
    graw = _finite_iq(rng, gt, gblocks)
    uraw = _finite_iq(rng, ut, ublocks)
    draw = _finite_iq(rng, dt, dblocks)

    gp = tmp_path / "g.bin"; gp.write_bytes(graw)
    up = tmp_path / "u.bin"; up.write_bytes(uraw)
    dp = tmp_path / "d.bin"; dp.write_bytes(draw)
    x = (rng.standard_normal(2048) * 1.1).astype(np.float32)
    xp = tmp_path / "x.bin"; xp.write_bytes(x.tobytes())
    op = tmp_path / "o.bin"

    r = subprocess.run([str(exe), "--ggufmoe", str(gp), str(gt), str(up), str(ut),
                        str(dp), str(dt), str(xp), str(op)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)
    y = np.fromfile(op, np.float32)

    xq, d8 = _iq_q8_1(x)
    xf = (d8.repeat(32) * xq.astype(np.float32)).astype(np.float32)
    xa = _iq_q8k_deq(_iq_q8_k(xf))
    wg = dequantize(np.frombuffer(graw, np.uint8).reshape(gblocks, IQ_BB[gt]),
                    gguf.GGMLQuantizationType(gt)).astype(np.float64).reshape(nex, 512, 2048)
    wu = dequantize(np.frombuffer(uraw, np.uint8).reshape(ublocks, IQ_BB[ut]),
                    gguf.GGMLQuantizationType(ut)).astype(np.float64).reshape(nex, 512, 2048)
    wd = dequantize(np.frombuffer(draw, np.uint8).reshape(dblocks, IQ_BB[dt]),
                    gguf.GGMLQuantizationType(dt)).astype(np.float64).reshape(nex, 2048, 512)
    yref = np.zeros(2048, np.float64)
    for e in range(nex):
        g = wg[e] @ xa
        u = wu[e] @ xa
        mid = (g / (1.0 + np.exp(-g))) * u
        mida = _iq_q8k_deq(_iq_q8_k(mid.astype(np.float32)))
        yref += 0.05 * (e + 1) * (wd[e] @ mida)
    c = _iq_cos(y, yref)
    assert c >= 0.999999, (gt, ut, dt, c)


def test_gguf_moe_threaded_equals_serial(exe, tmp_path):
    """The 6-thread pool must reproduce the 1-thread GGUF layer bit-for-bit."""
    rng = np.random.default_rng(4242)
    gt, ut, dt = 16, 18, 21
    nex, nbi, nbf = 8, 8, 2
    gblocks, ublocks, dblocks = nex * 512 * nbi, nex * 512 * nbi, nex * 2048 * nbf
    gp = tmp_path / "g.bin"; gp.write_bytes(_finite_iq(rng, gt, gblocks))
    up = tmp_path / "u.bin"; up.write_bytes(_finite_iq(rng, ut, ublocks))
    dp = tmp_path / "d.bin"; dp.write_bytes(_finite_iq(rng, dt, dblocks))
    x = (rng.standard_normal(2048)).astype(np.float32)
    xp = tmp_path / "x.bin"; xp.write_bytes(x.tobytes())

    outs = []
    for th in (1, 6):
        op = tmp_path / f"o{th}.bin"
        r = subprocess.run([str(exe), "--ggufmoe", str(gp), str(gt), str(up), str(ut),
                            str(dp), str(dt), str(xp), str(op), "--threads", str(th)],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, (r.stdout + r.stderr)
        outs.append(np.fromfile(op, np.float32))
    assert np.array_equal(outs[0], outs[1]), "threaded != serial"
