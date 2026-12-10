"""PRNG gate: xoshiro256++ must not be a zero function.

`make determinism` passes even if every draw is 0, so this compares the engine's
first eight words (via `--rng-check`) against an independent Python mirror of
splitmix64 + xoshiro256++, and checks the 4096-draw non-zero count.
"""

import re
import subprocess

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
C1 = 0xBF58476D1CE4E5B9
C2 = 0x94D049BB133111EB


def _seed_word(seed: int, i: int) -> int:
    z = (seed + (i + 1) * GAMMA) & MASK
    z = ((z ^ (z >> 30)) * C1) & MASK
    z = ((z ^ (z >> 27)) * C2) & MASK
    return (z ^ (z >> 31)) & MASK


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK


def _next(s: list[int]) -> int:
    res = (_rotl((s[0] + s[3]) & MASK, 23) + s[0]) & MASK
    t = (s[1] << 17) & MASK
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45)
    return res


def _mirror(seed: int, n: int) -> list[int]:
    s = [_seed_word(seed, i) for i in range(4)]
    return [_next(s) for _ in range(n)]


def test_engine_rng_matches_the_algorithm(vbin):
    seed = 12345
    r = subprocess.run([str(vbin), "--rng-check", str(seed)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    m = re.search(r"nonzero=(\d+) first=([\d,]+)", r.stdout)
    assert m, r.stdout
    assert int(m.group(1)) == 4096
    got = [int(x) for x in m.group(2).split(",")]
    want = _mirror(seed, 8)
    assert got == want, (got, want)
    assert len(set(got)) >= 7  # not degenerate


def test_default_seed_is_not_zero_and_is_diverse(vbin):
    r = subprocess.run([str(vbin), "--rng-check"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    m = re.search(r"rng seed=(\d+) nonzero=(\d+) first=([\d,]+)", r.stdout)
    assert m, r.stdout
    seed = int(m.group(1))
    assert int(m.group(2)) == 4096
    got = [int(x) for x in m.group(3).split(",")]
    assert got == _mirror(seed, 8)
    assert all(v != 0 for v in got)
