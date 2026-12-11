# qwen.v

Qwen4-35B-A3B running locally on a decade-old Dell XPS 15. No cloud, no PyTorch, no chat app.

**Hardware:** GTX 1050 Ti Max-Q (4 GB, GP107) · Intel i7-8750H (6C/12T) · 30 GB DDR4 · NVMe.

| Metric | Value |
| --- | --- |
| Model | Qwen4-35B-A3B · 56.8B stored · ~3B active |
| VRAM | 1,448.6 MiB @ 8k context, Q8 KV |
| Decode | 9.7 tok/s sustained · 12.7 tok/s burst |
| GPU GEMV | 93.8 GB/s |
| CPU experts | 16.18 GB/s · 35 ms/token |
| Engine deps | `libcuda.so.1` only |
| Tests | 102 engine · 46 harness |

## Architecture

- **GPU** — dense spine, shared experts, LM head, KV cache, recurrent state.
- **CPU** — all 10,240 routed experts, every token, no cache.
- **NVMe** — 20.5B Engram table via `O_DIRECT` + `io_uring`.
- **Gateway** — Bun, OpenAI-compatible `/v1/chat/completions`, streaming reasoning and tool calls.
- **HUD** — 10 Hz telemetry, not a chat app.

GPU↔CPU transfer is a 2,624-byte packet per layer out, one 8 KiB delta per layer back.

## Run

```sh
make preflight
make gate0
cd harness && bun install && bun run demo
```

Real engine: build with `make driver`, serve with `--serve-uds`, then `bun run start`.
See `harness/README.md`.

## Status

Built and gated: repacker, Q4_0/Q3_K codecs, VRAM ladder, `sm_61` kernels, AVX2 expert path,
`io_uring` Engram streaming, UDS server, gateway, HUD.

Remaining: full FP32 parity (`G5.1`), cross-turn prefix reuse, release packaging.

## Docs

`BLUEPRINT.md` · `CONTEXT_CONTRACT.md` · `harness/docs/PROTOCOL.md`
