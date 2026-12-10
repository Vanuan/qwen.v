"""Arena layout and host-RAM guard (host-runnable, no GPU)."""

import re
import subprocess

RE_HEAD = re.compile(r"free ([\d.]+) MiB -> ctx (\d+) (\S+) slab (\d+) B")
RE_REGION = re.compile(r"^  (\w+) off (\d+) bytes (\d+) align (\d+)$", re.M)
RE_TOTAL = re.compile(r"^  layout_total (\d+)$", re.M)

ORDER = ["dense", "shared", "lm_head", "gdn_state", "gdn_conv", "ple_conv",
         "qsa_kv", "qsa_idx_k", "scratch"]


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _plan(vbin, free_mib: str):
    r = subprocess.run([str(vbin), "--mem-plan", free_mib],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    return r.stdout


def test_layout_is_contiguous_and_exact(vbin):
    out = _plan(vbin, "1520")
    head = RE_HEAD.search(out)
    assert head and head.group(2) == "8192" and head.group(3) == "Q8_0", out
    slab = int(head.group(4))

    regions = [(m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)))
               for m in RE_REGION.finditer(out)]
    assert [r[0] for r in regions] == ORDER, [r[0] for r in regions]

    prev_end = 0
    for name, off, size, align in regions:
        assert off == _align(prev_end, align), (name, off, prev_end, align)
        assert off % align == 0
        prev_end = off + size
    assert _align(prev_end, 4096) == slab
    assert int(RE_TOTAL.search(out).group(1)) == slab

    sizes = {name: size for name, _, size, _ in regions}
    assert sizes["dense"] == 962_699_264
    assert sizes["shared"] == 70_828_032
    assert sizes["lm_head"] == 286_064_640
    assert sizes["gdn_state"] == 62_914_560
    assert sizes["gdn_conv"] == 2_949_120
    assert sizes["ple_conv"] == 294_912
    assert sizes["scratch"] == 32 * (1 << 20)


def test_ladder_tiers_and_abort(vbin):
    r = subprocess.run([str(vbin), "--mem-plan", "1439"], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0
    assert "abort" in r.stdout, r.stdout
    out = _plan(vbin, "1520")
    assert "slab 1518919680 B" in out, out


def test_host_ram_guard_reports_numbers(vbin):
    r = subprocess.run([str(vbin), "--host-check"], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, (r.stdout + r.stderr)
    m1 = re.search(r"memavailable_bytes=(\d+)", r.stdout)
    m2 = re.search(r"experts_plus_2gib=(\d+)", r.stdout)
    assert m1 and m2, r.stdout
    assert int(m2.group(1)) == 18_119_393_280 + 286_064_640 + 2 * (1 << 30)
    assert ("HOST RAM OK" in r.stdout) or ("HOST RAM LOW" in r.stdout)
