#!/usr/bin/env python3
"""Export `tokenizer.json` into the compact binary the V detokenizer reads.

The engine contract bans runtime JSON parsing, so the vocabulary is packed once
at build time. Only the *decode* direction is needed in V: the Bun gateway runs
the exact byte-level BPE encoder and sends `prompt_ids`.

Format (little-endian):

    magic     8s   b"QWEN4TK1"
    version   u32  1
    count     u32  number of entries
    reserved  u32  0
    entries:
        id     u32
        flags  u32  bit 0 = added/special (payload is literal UTF-8)
        len    u32
        payload     len bytes

For ordinary BPE tokens the payload is the tokenizer's byte-level Unicode
string (e.g. "Ġhello"), not raw UTF-8. The V decoder maps each code point back
to a byte. Added tokens are stored literally.

    python3 tools/export_tokenizer.py /home/john/qwen4/tokenizer.json build/tokenizer.bin
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

MAGIC = b"QWEN4TK1"
VERSION = 1
FLAG_ADDED = 1


def build(src: Path) -> bytes:
    data = json.loads(src.read_text())
    model = data["model"]
    vocab: dict[str, int] = model["vocab"]
    added = {int(t["id"]): t["content"] for t in data.get("added_tokens", [])}

    inverse = {idx: token for token, idx in vocab.items()}
    if len(inverse) != len(vocab):
        raise SystemExit("vocab contains duplicate ids")
    overlap = set(inverse) & set(added)
    if overlap:
        raise SystemExit(f"added tokens overlap base vocab ids: {sorted(overlap)[:5]}")

    max_id = max(max(inverse, default=-1), max(added, default=-1))
    if max_id < 0:
        raise SystemExit("empty tokenizer")

    entries: list[tuple[int, int, bytes]] = []
    for idx in range(max_id + 1):
        if idx in added:
            payload = added[idx].encode("utf-8")
            flags = FLAG_ADDED
        elif idx in inverse:
            payload = inverse[idx].encode("utf-8")
            flags = 0
        else:
            payload = b""
            flags = 0
        entries.append((idx, flags, payload))

    out = bytearray()
    out += struct.pack("<8sIII", MAGIC, VERSION, len(entries), 0)
    for idx, flags, payload in entries:
        out += struct.pack("<III", idx, flags, len(payload))
        out += payload
    return bytes(out)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    src = Path(argv[1])
    dst = Path(argv[2])
    if not src.exists():
        print(f"tokenizer not found: {src}", file=sys.stderr)
        return 1
    blob = build(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(blob)
    print(
        f"wrote {dst} ({len(blob)} bytes, "
        f"{struct.unpack_from('<I', blob, 12)[0]} entries)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
