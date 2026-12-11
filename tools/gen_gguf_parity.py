"""Generate the GGUF GEMV parity fixture consumed by `gpu_parity ggufk`.

Each case carries a real-shape weight matrix in its exact GGUF AoS block layout,
the Qwen4 Q8_1 activation (q8/d8/s8) the engine would feed, and a reference
output computed by dequantising the *same* bytes with `gguf.quants.dequantize`
(an independent oracle — not a copy of the kernel). K-quant / IQ4_XS blocks are
synthesised directly (the pure-Python quantiser only implements Q8_0/F32/BF16)
with finite fp16 scale fields so the reference is well-conditioned.

Q6_K and Q8_0 (and IQ4_XS) cases use a 1–2 byte non-4-aligned weight offset to
exercise the byte-assembly load paths.
"""

import argparse
import struct
from pathlib import Path

import numpy as np

import gguf
from gguf.quants import dequantize, quantize

QT = gguf.GGMLQuantizationType
SIZES = {
    QT.Q8_0: (32, 34),
    QT.Q4_K: (256, 144),
    QT.Q5_K: (256, 176),
    QT.Q6_K: (256, 210),
    QT.IQ4_XS: (256, 136),
    QT.IQ3_S: (256, 110),
    QT.F32: (1, 4),
    QT.BF16: (1, 2),
}

# (type, n_in, n_out, pad) — real Qwen4 shapes (n_in from 2048/4096/8192; odd n_out
# 260 for the HC inject projection), plus unaligned starts for byte-load paths.
CASES = [
    (QT.Q8_0, 2048, 512, 2),
    (QT.Q8_0, 256, 512, 2),
    (QT.Q8_0, 2048, 260, 0),
    (QT.Q4_K, 2048, 512, 0),
    (QT.Q5_K, 4096, 256, 0),
    (QT.Q6_K, 2048, 512, 2),
    (QT.Q6_K, 4096, 2048, 2),
    (QT.IQ4_XS, 8192, 128, 2),
    (QT.IQ3_S, 2048, 512, 2),
    (QT.IQ3_S, 512, 2048, 2),
    (QT.F32, 2048, 260, 0),
    (QT.BF16, 8192, 260, 0),
    (QT.BF16, 2048, 64, 0),
]

# fp16 scale-field byte offsets whose contents we overwrite with a finite value.
FINITE16 = {
    QT.Q8_0: [0],
    QT.Q4_K: [0, 2],
    QT.Q5_K: [0, 2],
    QT.Q6_K: [208],
    QT.IQ4_XS: [0],
    QT.IQ3_S: [0],
}


def q8_1(x: np.ndarray):
    """Engine Q8_1: d = amax/127, q = rint(x/d) clipped [-128,127], s = d*Σq."""
    n = x.size
    nb = n // 32
    q = np.zeros(n, dtype=np.int8)
    d = np.zeros(nb, dtype=np.float32)
    s = np.zeros(nb, dtype=np.float32)
    for b in range(nb):
        blk = x[b * 32:(b + 1) * 32].astype(np.float64)
        amax = np.max(np.abs(blk))
        if amax == 0:
            continue
        db = amax / 127.0
        qi = np.clip(np.rint(blk / db), -128, 127).astype(np.int32)
        q[b * 32:(b + 1) * 32] = qi.astype(np.int8)
        d[b] = np.float32(db)
        s[b] = np.float32(db * float(qi.sum()))
    return q, d, s


def make_case(rng, qtype, n_in, n_out, pad):
    be, ts = SIZES[qtype]
    has_q8 = qtype not in (QT.F32, QT.BF16)
    W = (rng.standard_normal((n_out, n_in)).astype(np.float32) * 0.1)

    if qtype == QT.F32:
        raw = W.astype("<f4").tobytes()
        deq = W.astype(np.float64)
        x = (rng.standard_normal(n_in) * 1.0).astype(np.float32)
        yref = deq @ x.astype(np.float64)
        q8b = db = sb = b""
    elif qtype == QT.BF16:
        bits = (W.view(np.uint32) >> 16).astype(np.uint16)
        raw = bits.astype("<u2").tobytes()
        deq = ((bits.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        x = (rng.standard_normal(n_in) * 1.0).astype(np.float32)
        yref = deq @ x.astype(np.float64)
        q8b = db = sb = b""
    elif qtype == QT.Q8_0:
        qb = quantize(W, qtype)  # (n_out, n_in/32*34) uint8
        raw = np.ascontiguousarray(qb).tobytes()
        deq = dequantize(np.ascontiguousarray(qb).reshape(n_out, -1), qtype).astype(np.float64)
        x = (rng.standard_normal(n_in) * 1.0).astype(np.float32)
        q, d, s = q8_1(x)
        xq1 = (d.repeat(32) * q.astype(np.float32)).astype(np.float64)
        yref = deq @ xq1
        q8b, db, sb = q.tobytes(), d.tobytes(), s.tobytes()
    else:
        nb_blk = n_in // be
        raw_arr = rng.integers(0, 256, n_out * nb_blk * ts, dtype=np.uint8)
        block = bytearray(nb_blk * ts)
        for r in range(n_out):
            base = r * nb_blk * ts
            # finite fp16 fields per block
            for bi in range(nb_blk):
                off = base + bi * ts
                for fo in FINITE16[qtype]:
                    v = np.float16(rng.uniform(-0.5, 0.5)).view(np.uint16).tobytes()
                    raw_arr[off + fo] = v[0]
                    raw_arr[off + fo + 1] = v[1]
        raw = raw_arr.tobytes()
        raw2 = raw_arr.reshape(n_out, -1)
        deq = dequantize(raw2, qtype).astype(np.float64)
        x = (rng.standard_normal(n_in) * 1.0).astype(np.float32)
        q, d, s = q8_1(x)
        xq1 = (d.repeat(32) * q.astype(np.float32)).astype(np.float64)
        yref = deq @ xq1
        q8b, db, sb = q.tobytes(), d.tobytes(), s.tobytes()

    return {
        "type": int(qtype), "n_in": n_in, "n_out": n_out, "pad": pad,
        "has_q8": 1 if has_q8 else 0,
        "raw": raw, "x": x.astype("<f4").tobytes(),
        "q8": q8b, "d8": db, "s8": sb,
        "yref": np.asarray(yref, dtype=np.float32).tobytes(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/gguf_parity.bin")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    out = bytearray()
    out += b"Q4GK" + struct.pack("<II", 1, len(CASES))
    for qtype, n_in, n_out, pad in CASES:
        c = make_case(rng, qtype, n_in, n_out, pad)
        out += struct.pack("<IIIIIQ", c["type"], c["n_in"], c["n_out"], c["pad"],
                           c["has_q8"], len(c["raw"]))
        out += b"\x00" * pad + c["raw"]
        out += c["x"] + c["q8"] + c["d8"] + c["s8"] + c["yref"]

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    print(f"wrote {path} ({len(out)} bytes, {len(CASES)} cases)")


if __name__ == "__main__":
    main()
