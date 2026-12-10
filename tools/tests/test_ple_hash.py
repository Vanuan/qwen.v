"""PLE n-gram hashing, mirrored from `Qwen4MoeTextNGramEmbedding.forward`.

`--ple-rows` exposes `ple_rows_for()` from src/model.v, so this compares the V
implementation against an independent Python mirror of the reference math:

    mixed = XOR_s(tok[pos - s] * layer_multipliers[s])     # s = 0 is newest
    row   = offset[h] + remainder(mixed, head_vocab_sizes[h])

with int64 wrap-around and a *true* (non-negative) modulo, and with
`_shift_right_ignore_eos` segment handling: positions before the sequence start
are `eos_token_id` (248044), and when the immediately previous token is eos the
token two back belongs to the previous segment and is padded as well.

The pad value and the segment rule are the regressions this guards: the hash
once used Horner (`h * m + t`) with offset multipliers, which is green against
an implementation-mirroring test but produces unrelated PLE rows.
"""

import subprocess

import repack

PAD = 248044
MASK64 = (1 << 64) - 1
SIGN64 = 1 << 63


def _metadata():
    m = repack.model("full")
    mults, offsets, sizes = repack.ple_metadata(m)
    return m["ngram_heads"], mults, offsets, sizes


def _row_ids(pos: int, slots: list[int], mults, offsets, sizes, heads: int) -> list[int]:
    def tok_at(p: int) -> int:
        return slots[p & 7] if p >= 0 else PAD

    t0, t1, t2 = tok_at(pos), tok_at(pos - 1), tok_at(pos - 2)
    if t1 == PAD:  # a segment starts right after an eos
        t2 = PAD

    out = []
    for h in range(heads):
        ng = 2 if h < 8 else 3
        mixed = (t0 * mults[0]) & MASK64
        if ng > 1:
            mixed ^= (t1 * mults[1]) & MASK64
        if ng > 2:
            mixed ^= (t2 * mults[2]) & MASK64
        signed = mixed - (1 << 64) if mixed >= SIGN64 else mixed
        out.append(offsets[h] + signed % sizes[h])
    return out


def _mirror(pos: int, slots: list[int]) -> list[int]:
    heads, mults, offsets, sizes = _metadata()
    return _row_ids(pos, slots, mults, offsets, sizes, heads)


def _engine(vbin, pos: int, slots: list[int]) -> list[int]:
    r = subprocess.run([str(vbin), "--ple-rows", str(pos)] + [str(s) for s in slots],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    return [int(x) for x in r.stdout.strip().split(",")]


def test_pad_uses_eos_not_zero(vbin):
    slots = list(range(100, 108))
    for pos in (0, 1, 2, 3):
        got = _engine(vbin, pos, slots)
        want = _mirror(pos, slots)
        assert got == want, f"pos={pos}\n got {got[:4]}\nwant {want[:4]}"
        # pos 0 must not read slot 7 (the oldest ring entry)
        alt = _mirror(pos, [PAD if i == 7 else slots[i] for i in range(8)])
        if pos == 0:
            assert want == alt


def test_hash_matches_mid_sequence(vbin):
    slots = [11, 22, 33, 44, 55, 66, 77, 88]
    for pos in (8, 31, 4096):
        assert _engine(vbin, pos, slots) == _mirror(pos, slots)


def test_trigram_is_xor_of_independent_terms(vbin):
    """Horner (`h*m+t`) would pass an implementation mirror but not the source."""
    heads, mults, offsets, sizes = _metadata()
    slots = [5, 6, 7, 8, 9, 10, 11, 12]
    pos = 8
    t0, t1, t2 = slots[pos & 7], slots[(pos - 1) & 7], slots[(pos - 2) & 7]
    got = _engine(vbin, pos, slots)
    xor_ok = 0
    horner_hits = 0
    for h in range(heads):
        ng = 2 if h < 8 else 3
        xor_mixed = ((t0 * mults[0]) ^ (t1 * mults[1])) & MASK64
        if ng > 2:
            xor_mixed ^= t2 * mults[2]
        horner = ((t2 * mults[0] + t1) * mults[1] + t0) & MASK64
        signed = xor_mixed - (1 << 64) if xor_mixed >= SIGN64 else xor_mixed
        if got[h] == offsets[h] + signed % sizes[h]:
            xor_ok += 1
        if offsets[h] + (horner & MASK64) % sizes[h] == got[h]:
            horner_hits += 1
    assert xor_ok == heads
    assert horner_hits == 0


def test_segment_restarts_after_eos(vbin):
    """When the previous token is eos, the 2-back token is padded."""
    slots = [21, 22, 23, 24, 25, 26, 27, 28]
    pos = 8
    slots[(pos - 1) & 7] = PAD
    before = _engine(vbin, pos, slots)
    assert before == _mirror(pos, slots)
    # The token across the eos boundary must not influence any trigram row.
    slots[(pos - 2) & 7] = 123456
    assert _engine(vbin, pos, slots) == before


def test_pad_value_is_the_one_constant():
    """If the pad token changes, this test and the mirror both move."""
    src = (repack.REPO / "src" / "model.v").read_text()
    assert "const engram_pad_token = u32(248044)" in src
    assert PAD == 248044
