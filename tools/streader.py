"""Minimal safetensors reader/writer (no torch, no mmap).

Format: 8-byte little-endian header length, JSON header, then raw tensor
data. Each header entry is {"dtype", "shape", "data_offsets": [begin, end]}.

Only the dtypes a Qwen checkpoint actually uses are supported. BF16 is
decoded by widening the exponent/mantissa bits into float32, which is exact.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_KNOWN = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "I32": 4, "I64": 8,
          "U8": 1, "I8": 1}


def _f8_e4m3_lut() -> np.ndarray:
    """OCP E4M3FN: 1 sign, 4 exponent (bias 7), 3 mantissa, 0x7F/0xFF = NaN.

    No infinities.  0x7E = 448.0, 0x00 = +0, 0x80 = -0, subnormals are
    m * 2^-9.  Built once; tests compare all 256 entries against the formula.
    """
    global _F8_LUT
    if _F8_LUT is None:
        v = np.zeros(256, dtype=np.float32)
        for b in range(256):
            s = -1.0 if b & 0x80 else 1.0
            e = (b >> 3) & 0x0F
            m = b & 0x07
            if e == 0x0F and m == 0x07:
                v[b] = np.nan
            elif e == 0:
                v[b] = s * (m * 2.0 ** -9)
            else:
                v[b] = s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
        _F8_LUT = v
    return _F8_LUT


_F8_LUT: np.ndarray | None = None
F8_E4M3 = "F8_E4M3"


class SafetensorsError(ValueError):
    pass


class SafetensorsReader:
    def __init__(self, path: str | Path, weight_block_size: tuple[int, int] = (128, 128)):
        self.path = Path(path)
        self.weight_block_size = tuple(weight_block_size)
        self._scale_override: dict[str, np.ndarray] = {}
        self._scale_cache: dict[str, tuple[np.ndarray, int, int]] = {}
        self._f = open(self.path, "rb")
        raw = self._f.read(8)
        if len(raw) != 8:
            raise SafetensorsError("file shorter than 8-byte header length")
        (n,) = struct.unpack("<Q", raw)
        if n == 0 or n > 100 * 1024 * 1024:
            raise SafetensorsError(f"implausible header length {n}")
        blob = self._f.read(n)
        if len(blob) != n:
            raise SafetensorsError("truncated JSON header")
        self.header = json.loads(blob)
        self._data_start = 8 + n
        if "__metadata__" in self.header:
            self._metadata = self.header.pop("__metadata__")
        else:
            self._metadata = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._f.close()

    @property
    def names(self) -> list[str]:
        return sorted(self.header)

    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    def info(self, name: str) -> dict:
        try:
            e = self.header[name]
        except KeyError:
            raise SafetensorsError(f"no tensor {name!r}") from None
        if e["dtype"] not in _KNOWN:
            raise SafetensorsError(f"unsupported dtype {e['dtype']!r} for {name!r}")
        begin, end = e["data_offsets"]
        shape = tuple(e["shape"])
        want = int(np.prod(shape)) * _KNOWN[e["dtype"]]
        if end - begin != want:
            raise SafetensorsError(
                f"{name!r}: shape/dtype imply {want} bytes, header says {end - begin}"
            )
        return {"dtype": e["dtype"], "shape": shape, "begin": begin, "end": end}

    def dtype_of(self, name: str) -> str:
        return self.info(name)["dtype"]

    def scale_name(self, name: str) -> str | None:
        """The quantization scale for an FP8 tensor, if the checkpoint has one.

        Normal tensors use `<name>_scale_inv`; this repo's PLE embedding uses a
        single BF16 `<prefix>.ngram_embedding.weight_scale` shared by all 128
        row shards, so that sibling is probed too.
        """
        for suf in ("_scale_inv", "_scale"):
            cand = name + suf
            if cand in self.header or cand in self._scale_override:
                return cand
        marker = ".ngram_embedding.shard_"
        if marker in name:
            base = name.split(marker)[0] + ".ngram_embedding.weight"
            for suf in ("_scale_inv", "_scale"):
                cand = base + suf
                if cand in self.header or cand in self._scale_override:
                    return cand
        return None

    def set_scale_override(self, scale_name: str, values: np.ndarray) -> None:
        """Provide a scale tensor stored in a different shard."""
        self._scale_override[scale_name] = np.asarray(values, dtype=np.float32)

    def _scale_for(self, name: str, rows: int, cols: int) -> tuple[np.ndarray, int, int]:
        sc_name = self.scale_name(name)
        if sc_name is None:
            raise SafetensorsError(f"FP8 tensor {name!r} has no scale tensor")
        if sc_name in self._scale_cache:
            return self._scale_cache[sc_name]
        if sc_name in self._scale_override:
            sc_raw = np.asarray(self._scale_override[sc_name], dtype=np.float32)
        else:
            sc_raw = np.asarray(self.tensor(sc_name), dtype=np.float32)

        if sc_raw.size == 1:
            sc = sc_raw.reshape(1, 1)
            bh, bw = rows, cols  # per-tensor: one multiplier
        elif sc_raw.ndim == 1 and sc_raw.size == rows:
            sc = sc_raw.reshape(rows, 1)  # per-row
            bh, bw = 1, cols
        else:
            sc = sc_raw.reshape(1, -1) if sc_raw.ndim == 1 else sc_raw
            sr, scol = sc.shape
            # Prefer the configured block size (config.json); only infer when the
            # scale shape proves it wrong.  `rows // sr` alone is ambiguous
            # (e.g. 300 rows / 3 scale rows is not 128).
            bh = self.weight_block_size[0]
            bw = self.weight_block_size[1]
            if sr and -(-rows // max(1, bh)) != sr and rows % sr == 0:
                bh = rows // sr
            if scol and -(-cols // max(1, bw)) != scol and cols % scol == 0:
                bw = cols // scol
        self._scale_cache[sc_name] = (sc, bh, bw)
        return self._scale_cache[sc_name]

    def read_rows(self, name: str, start: int, count: int,
                  cols: int | None = None) -> np.ndarray:
        """Stream ``count`` row-major rows starting at ``start`` as float32.

        A tensor of shape ``(r, ...)`` is treated as ``r`` rows of
        ``prod(shape[1:])`` elements.  Pass ``cols`` to reinterpret a tensor
        with leading dimensions (e.g. the `[experts, 2*d_ff, d]` gate/up blob)
        as ``total/cols`` flat rows.  The repacker uses this to quantise the
        1 GB LM-head / embedding matrices and the 4 GB expert tensors without
        ever materialising the whole tensor.
        """
        inf = self.info(name)
        if not inf["shape"]:
            raise SafetensorsError(f"{name!r} is a scalar")
        total = int(np.prod(inf["shape"], dtype=np.int64))
        if cols is None:
            cols = int(np.prod(inf["shape"][1:], dtype=np.int64)) if len(inf["shape"]) > 1 else 1
        if cols <= 0 or total % cols:
            raise SafetensorsError(f"{name!r}: {total} elements are not rows of {cols}")
        rows = total // cols
        if start < 0 or count < 0 or start + count > rows:
            raise SafetensorsError(
                f"{name!r}: rows [{start}, {start + count}) outside {rows}"
            )
        elem = _KNOWN[inf["dtype"]]
        off = start * cols * elem
        nbytes = count * cols * elem
        self._f.seek(self._data_start + inf["begin"] + off)
        raw = self._f.read(nbytes)
        if len(raw) != nbytes:
            raise SafetensorsError(f"truncated rows for {name!r}")
        dt = inf["dtype"]
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return f32.reshape(count, cols).copy()
        if dt == F8_E4M3:
            idx = np.frombuffer(raw, dtype=np.uint8).reshape(count, cols)
            vals = _f8_e4m3_lut()[idx]
            sc, bh, bw = self._scale_for(name, rows, cols)
            if sc.size == 1:
                return np.ascontiguousarray(vals * sc[0, 0])
            rb = np.arange(start, start + count, dtype=np.int64) // bh
            col = np.repeat(sc[rb], bw, axis=1)[:, :cols]
            return np.ascontiguousarray(vals * col)
        npdt = {"F32": "<f4", "F16": "<f2", "I32": "<i4", "I64": "<i8",
                "U8": "u1", "I8": "i1"}[dt]
        return np.frombuffer(raw, dtype=npdt).reshape(count, cols).copy()

    def tensor(self, name: str) -> np.ndarray:
        inf = self.info(name)
        if inf["dtype"] == F8_E4M3:
            rows = int(np.prod(inf["shape"][:-1], dtype=np.int64)) if len(inf["shape"]) > 1 else 1
            cols = int(inf["shape"][-1]) if inf["shape"] else 1
            return self.read_rows(name, 0, rows).reshape(inf["shape"])
        self._f.seek(self._data_start + inf["begin"])
        raw = self._f.read(inf["end"] - inf["begin"])
        if len(raw) != inf["end"] - inf["begin"]:
            raise SafetensorsError(f"truncated data for {name!r}")
        dt = inf["dtype"]
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return f32.reshape(inf["shape"]).copy()
        npdt = {"F32": "<f4", "F16": "<f2", "I32": "<i4", "I64": "<i8",
                "U8": "u1", "I8": "i1"}[dt]
        return np.frombuffer(raw, dtype=npdt).reshape(inf["shape"]).copy()


def write_safetensors(path: str | Path, tensors: dict[str, np.ndarray],
                      dtypes: dict[str, str] | None = None) -> None:
    """Test/support helper: write a minimal valid safetensors file.

    `dtypes` overrides the encoding per tensor (e.g. `F8_E4M3` for a uint8
    payload, `BF16` for a float32 scalar), which the FP8 tests need.
    """
    dtypes = dtypes or {}
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    off = 0
    for name, arr in tensors.items():
        override = dtypes.get(name)
        if override == "F8_E4M3":
            dt, payload = "F8_E4M3", np.asarray(arr, dtype=np.uint8).tobytes()
        elif override == "BF16":
            bits = (np.asarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")
            dt, payload = "BF16", bits.tobytes()
        elif arr.dtype == np.float32:
            dt, payload = "F32", arr.astype("<f4").tobytes()
        elif arr.dtype == np.float16:
            dt, payload = "F16", arr.astype("<f2").tobytes()
        elif arr.dtype == np.int32:
            dt, payload = "I32", arr.astype("<i4").tobytes()
        elif arr.dtype == np.int64:
            dt, payload = "I64", arr.astype("<i8").tobytes()
        elif arr.dtype == np.uint8:
            dt, payload = "U8", arr.astype("u1").tobytes()
        else:
            raise SafetensorsError(f"cannot write dtype {arr.dtype}")
        header[name] = {"dtype": dt, "shape": list(arr.shape),
                        "data_offsets": [off, off + len(payload)]}
        off += len(payload)
        chunks.append(payload)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)  # keep the data 8-byte aligned
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for c in chunks:
            f.write(c)
