"""Shard-by-shard `--pack-hf` (local mode: the same code path the repo uses).

The reference is `pack_checkpoint()` over the same shards, so any difference in
placement, resume state, or expert/engram handling shows up as a byte diff.
"""

import json
import sys
from pathlib import Path

import pytest

import repack
import streader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pack import _build_tiny_checkpoint  # noqa: E402


def _write_shards(ck: Path, tensors: dict, n: int = 3,
                  dtypes: dict[str, str] | None = None) -> None:
    (ck / "model.safetensors").unlink(missing_ok=True)
    dtypes = dtypes or {}
    names = sorted(tensors)
    weight_map = {}
    for i in range(n):
        group = names[i::n]
        fn = f"model-{i:05d}.safetensors"
        streader.write_safetensors(ck / fn, {k: tensors[k] for k in group},
                                   dtypes={k: dtypes[k] for k in group if k in dtypes})
        for k in group:
            weight_map[k] = fn
    (ck / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (ck / "config.json").write_text('{"rope_theta": 10000000.0, "tie_word_embeddings": false}')


def _bytes(p: Path) -> bytes:
    return p.read_bytes()


def test_pack_hf_matches_pack_checkpoint(tmp_path):
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    _write_shards(ck, tensors)

    ref = tmp_path / "ref"
    repack.pack_checkpoint(ref, ck, "tiny")
    out = tmp_path / "hf"
    man = repack.pack_hf(str(ck), out, "tiny")
    assert repack.verify(out) == []
    assert man["rope_theta"] == 10_000_000.0
    assert _bytes(out / "qwen4_core.q4e") == _bytes(ref / "qwen4_core.q4e")
    assert _bytes(out / "qwen4_engram.bin") == _bytes(ref / "qwen4_engram.bin")


def test_pack_hf_resumes_after_an_interrupted_run(tmp_path):
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    _write_shards(ck, tensors)
    ref = tmp_path / "ref"
    repack.pack_checkpoint(ref, ck, "tiny")

    out = tmp_path / "hf"
    part = repack.pack_hf(str(ck), out, "tiny", shard_limit=1)
    assert part["partial"] and part["done"] == 1
    state = json.loads((out / ".pack_progress.json").read_text())
    assert len(state["done"]) == 1

    man = repack.pack_hf(str(ck), out, "tiny")
    assert repack.verify(out) == []
    assert _bytes(out / "qwen4_core.q4e") == _bytes(ref / "qwen4_core.q4e")
    assert _bytes(out / "qwen4_engram.bin") == _bytes(ref / "qwen4_engram.bin")

    # a resume with everything done is a no-op
    man2 = repack.pack_hf(str(ck), out, "tiny")
    assert _bytes(out / "qwen4_core.q4e") == _bytes(ref / "qwen4_core.q4e")


def test_pack_hf_rejects_a_missing_tensor(tmp_path):
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    _write_shards(ck, tensors)
    idx = json.loads((ck / "model.safetensors.index.json").read_text())
    idx["weight_map"].pop("lm_head.weight")
    (ck / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(repack.FormatError, match="missing"):
        repack.pack_hf(str(ck), tmp_path / "out", "tiny")


def test_pack_hf_rejects_bad_ple_metadata(tmp_path):
    ck = tmp_path / "ck"
    tensors = _build_tiny_checkpoint(ck)
    m = repack.model("tiny")
    base = f"model.language_model.layers.{m['engram_layer']}.ple.ple_embedding."
    nheads = len(repack.ple_metadata(m)[1])
    tensors[base + "ngram_heads_offsets"] = tensors[base + "ngram_heads_offsets"] * 0
    _write_shards(ck, tensors)
    with pytest.raises(repack.FormatError, match="PLE metadata"):
        repack.pack_hf(str(ck), tmp_path / "out", "tiny")
