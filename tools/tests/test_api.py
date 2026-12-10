"""The kernel ABI is declared once (csrc/api.h) and generated into src/kernels.v.

`api.h` is included by every `.cu`, so nvcc catches a definition/prototype drift.
These tests close the other two gaps:

* every `__global__` definition actually appears in `api.h` (otherwise the
  include cannot check it),
* `src/kernels.v` is byte-for-byte what the generator produces, and every
  wrapper stages `kernelParams` in a fixed `[N]voidptr` stack array.
"""

import re

import gen_kernels
import repack

CSRC = repack.REPO / "csrc"
API = CSRC / "api.h"
KV = repack.REPO / "src" / "kernels.v"

# `__global__ void __launch_bounds__(256, 2)\nqwen4_x(` and the simpler form.
_DEF_RE = re.compile(
    r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?(qwen4_\w+)\s*\("
)


def _definitions() -> set[str]:
    names: set[str] = set()
    for p in CSRC.glob("*.cu"):
        names |= set(_DEF_RE.findall(p.read_text()))
    return names


def test_every_defined_kernel_is_declared():
    """api.h is the one place a kernel is named, so nothing may bypass it."""
    declared = {k.name for k in gen_kernels.parse(API.read_text())}
    defined = _definitions()
    assert declared == defined, sorted(declared ^ defined)


def test_generated_file_is_in_sync():
    assert KV.read_text() == gen_kernels.render(API.read_text()), (
        "src/kernels.v is stale; run `make kernels`"
    )


def test_every_kernel_has_a_handle_and_a_launch_method():
    kernels = gen_kernels.parse(API.read_text())
    text = KV.read_text()
    for k in kernels:
        assert text.count(f"fn_{k.name} voidptr") == 1
        assert text.count(f") {k.name}(drv &CudaDriver,") == 1
        assert text.count(f"drv.get_func('{k.name}')") == 1


def test_wrappers_stage_params_on_the_stack():
    """No slice anywhere: a []voidptr would heap-allocate under -gc none."""
    kernels = gen_kernels.parse(API.read_text())
    text = KV.read_text()
    assert "[]voidptr" not in text
    assert text.count("mut kernel_params := unsafe { [") == len(kernels)
    for k in kernels:
        assert f"[{len(k.params)}]voidptr{{}}" in text


def test_type_mapping_is_pointer_to_u64_scalar_to_typed():
    kernels = {k.name: k for k in gen_kernels.parse(API.read_text())}

    g = kernels["qwen4_gemv_q4_0"]
    assert [(p.vname, p.vtype) for p in g.params] == [
        ("w", "u64"), ("q8", "u64"), ("d8", "u64"),
        ("n_in", "i32"), ("n_out", "i32"), ("y", "u64"),
    ]

    attend = kernels["qwen4_qsa_attend_q8"]
    assert len(attend.params) == 10
    assert attend.params[4].vtype == "i32" and attend.params[9].vtype == "u64"

    # `S` is not a legal V parameter name; the wrapper keeps the ABI order.
    assert kernels["qwen4_gdn_step"].params[0].vname == "v_S"
