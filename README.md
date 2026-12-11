# qwen.v

Local inference for Qwen4-35B-A3B on a Dell XPS 15: GTX 1050 Ti Max-Q (4 GB) and Core i7-8750H.

The engine is written in V against the raw CUDA Driver API. The gateway is Bun and exposes an
OpenAI-compatible HTTP/SSE API. A single-page HUD shows engine and host telemetry; the chat
client is external (for example, Zed over MCP).

## Hardware

| Component | Spec | Used for |
| --- | --- | --- |
| GPU | GTX 1050 Ti Max-Q, 4 GB, GP107, `sm_61` | dense weights, KV cache, recurrent state |
| CPU | Intel Core i7-8750H, 6C/12T, AVX2 | all routed experts |
| RAM | 30 GB DDR4 | expert pool; the decode bottleneck |
| Storage | NVMe SSD | Engram table |

## Numbers

| Metric | Value |
| --- | --- |
| Model | Qwen4-35B-A3B, 56.8B stored, ~3B active |
| VRAM at 8k/Q8 | 1,448.6 MiB |
| Decode | 9.7 tok/s sustained, 12.7 tok/s burst |
| GPU GEMV | 93.8 GB/s |
| CPU experts | 16.18 GB/s of a 17.6–19.1 GB/s DDR4 ceiling, 35 ms/token on 6 threads |
| Engine dependencies | `libcuda.so.1` |
| Tests | 102 engine, 46 harness |

## Design

- The GPU holds the dense spine, shared experts, LM head, KV cache, and recurrent state.
- The CPU runs all 10,240 routed experts every token. There is no expert cache.
- That path is limited by DDR4 bandwidth, not compute: 16.18 GB/s of a 17.6–19.1 GB/s ceiling.
  It uses 6 physical cores; 12 SMT threads are 39% slower because they contend for DDR4 load queues.
- The 20.5B Engram table is read from NVMe with `O_DIRECT` and `io_uring`.
- GPU-to-CPU dispatch is a 2,624-byte packet per layer. The return path is one 8 KiB delta per layer.

Decode speed is set by DDR4 bandwidth. The GPU term is about 15 ms/token; the CPU expert term is
about 35 ms/token, and it grows as the laptop throttles.

Inference does not link `libcudart`, `libcublas`, or PyTorch. PyTorch is used only by the offline
FP32 parity oracle, not by the running engine.

## Run

```sh
make preflight
make gate0
cd harness && bun install && bun run demo
```

Real engine: build with `make driver`, serve with `--serve-uds`, then `bun run start` from
`harness/`. See `harness/README.md`.

## Status

Built and gated: repacker, Q4_0/Q3_K codecs, VRAM ladder, `sm_61` kernels, AVX2 expert path,
`io_uring` Engram streaming, UDS server, gateway, HUD.

Remaining: full FP32 parity (`G5.1`), cross-turn prefix reuse, release packaging.

## Docs

`BLUEPRINT.md` · `CONTEXT_CONTRACT.md` · `harness/docs/PROTOCOL.md`
