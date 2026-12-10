#!/usr/bin/env python3
"""Tier-B oracle dump for G5.1. Requires torch + transformers + the HF checkpoint.

Writes, into --out:
  argmax.txt        per-position greedy token id (for token-agreement parity)
  logits.f32        [seq, vocab] float32 little-endian
  layer{L}.f32      per-layer hidden states [seq, hidden] for each --layers entry
  index.json        ids / layer list / hidden-state count

Example:
  tools/oracle_dump.py --model /models/Qwen4-35B-A3B --ids tests/ids16.txt --out tests/oracle
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint directory (FP32/BF16)")
    ap.add_argument("--ids", required=True, help="file with whitespace/comma separated token ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,1,3,39", help="comma-separated decoder layers to dump")
    ap.add_argument("--gen", type=int, default=0,
                    help="also write gen.txt: N greedy continuation tokens")
    a = ap.parse_args()

    try:
        import torch
        import numpy as np
        from transformers import AutoModelForCausalLM
    except Exception as e:  # pragma: no cover - optional deps
        return f"needs torch + transformers + numpy: {e}" and 2

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(a.ids).read_text().replace(",", " ").split()
    ids = [int(x) for x in raw]
    layers = [int(x) for x in a.layers.split(",")]

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float32, trust_remote_code=True
    ).eval()
    with torch.no_grad():
        o = model(input_ids=torch.tensor([ids]), output_hidden_states=True, use_cache=False)

    logits = o.logits[0].to(torch.float32).numpy()
    (out / "argmax.txt").write_text("\n".join(str(int(t)) for t in logits.argmax(-1)))
    np.asarray(logits, dtype="<f4").tofile(out / "logits.f32")
    for l in layers:
        hs = o.hidden_states[l][0].to(torch.float32).numpy()
        np.asarray(hs, dtype="<f4").tofile(out / f"layer{l}.f32")

    theta = None
    cfg_path = Path(a.model) / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        theta = cfg.get("rope_theta", cfg.get("text_config", {}).get("rope_theta"))

    if a.gen > 0:
        cont = model.generate(
            input_ids=torch.tensor([ids]), max_new_tokens=a.gen,
            do_sample=False, pad_token_id=model.config.eos_token_id,
        )
        toks = [int(t) for t in cont[0, len(ids):].tolist()]
        (out / "gen.txt").write_text(",".join(str(t) for t in toks))

    (out / "index.json").write_text(json.dumps(
        {"ids": ids, "layers": layers, "hidden_states": len(o.hidden_states),
         "vocab": int(model.config.vocab_size), "rope_theta": theta,
         "generated": a.gen}
    ))
    extra = f", gen {a.gen}" if a.gen else ""
    print(f"wrote {a.out}: {len(ids)} positions, layers {layers}, vocab {model.config.vocab_size}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
