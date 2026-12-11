# qwen.v

Local inference for Qwen4-35B-A3B on a Dell XPS 15: GTX 1050 Ti Max-Q (4 GB) and Core i7-8750H.

The engine is written in V against the raw CUDA Driver API. The gateway is Bun and exposes an
OpenAI-compatible HTTP/SSE API. A single-page HUD shows engine and host telemetry; the chat
client is external (for example, Zed over MCP).

![qwen.v HUD during a live Zed turn](docs/hud.png)

*Live Zed turn on the XPS 15: 32k context, Q3_K experts, 8.5 tok/s decode, engine linked on
`/tmp/engine.sock`.*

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
| Tests | 157 engine (incl. GGUF), 46 harness |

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

## Artifact paths

The engine has two independent weight paths. They share the kernels, the 24-symbol `libcuda`
surface, and the gateway; only the loader and tensor layout differ.

| | `.q4e` (repacked) | GGUF (GSQ RCO) |
| --- | --- | --- |
| Source | `Qwen/Qwen4-35B-A3B` safetensors, repacked offline | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (IQ3_XXS, RCO mixed types) |
| Prep | `repack.py --pack` / `--pack-hf` | none; read the GGUF in place |
| GPU dense | uniform Q4_0, SoA | 7 mixed types: F32, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS |
| CPU experts | uniform Q4_0 or Q3_K, AoS | 6 IQ types, per-layer, `mmap`ed |
| Engram | Q4_0, 72 B/row `.bin` | Q8_0, 136 B/row separate `.gguf` |
| Disk | 19.7 GB core + 11.5 GB Engram | 15.5 GB model + 21.8 GB ngram |
| MTP head | stripped at pack time | parsed, then skipped (`blk.40.*`) |

The GGUF path streams GPU tensors through pinned staging with `POSIX_FADV_DONTNEED`,
`mmap`s `token_embd` (BF16) and the 120 routed `_exps.` tensors, and unfolds the converter's
pre-folded norms at load. It is a separate reader and forward path (`src/gguf.v`,
`src/gguf_model.v`, `csrc/gguf_sm61.cu`), not a conversion step.

```sh
./bin/qwen4_gp107 --gguf-check model.gguf --validate
./bin/qwen4_gp107 --gguf-gen model.gguf 1,2,3 32 ngram.gguf 4096
./bin/qwen4_gp107 --gguf-serve model.gguf ngram.gguf 6 4096
python3 tools/chat.py --gguf --core model.gguf --engram ngram.gguf
```

## Run

The engine must be running before the gateway can serve completions. It loads the weights,
keeps them resident, and listens on a Unix socket.

Build the engine and the detokenizer sidecar once:

```sh
make bin/qwen4_serve
make tokenizer-bin        # $HOME/qwen4/tokenizer.json -> build/tokenizer.bin
```

Start the engine in the first terminal. `READY` means the weights are loaded:

```sh
./bin/qwen4_serve --serve-uds \
  "$HOME/qwen4/qwen4_core.q4e" \
  build/tokenizer.bin \
  6 /tmp/engine.sock
```

Expected startup lines:

```text
arena: ctx=8192 kv=Q8_0 fixed=1448.6 MiB
READY uds=/tmp/engine.sock tokenizer=build/tokenizer.bin engram=true
```

Add `--allow-swap` only if the `experts + 2 GiB` RAM guard refuses to start.

Start the gateway in a second terminal:

```sh
cd harness
bun install
QWEN4_TOKENIZER="$HOME/qwen4/tokenizer.json" bun run start
```

Then:

- HUD: `http://127.0.0.1:8000/hud`
- OpenAI base URL: `http://127.0.0.1:8000/v1`
- Model id: `qwen4-35b-a3b`

The gateway returns `503` until the engine socket is connected.

### Start the engine from the HUD

The gateway can spawn and own the engine. Start only the gateway:

```sh
cd harness
QWEN4_CORE="$HOME/qwen4/qwen4_core.q4e" \
QWEN4_TOKENIZER_BIN="$PWD/../build/tokenizer.bin" \
QWEN4_TOKENIZER="$HOME/qwen4/tokenizer.json" \
  bun run start
```

Open the HUD and use the **Engine Control** card, or `POST /control/engine/start`.
Set `QWEN4_CONTROL=0` to disable this.

## Status

Built and gated: `.q4e` repacker, Q4_0/Q3_K codecs, VRAM ladder, `sm_61` kernels, AVX2 expert
path, `io_uring` Engram streaming, UDS server, gateway, HUD.

GGUF GSQ RCO: streaming reader, dual-format Engram, and the full 40-layer forward
(`--gguf-gen`, `--gguf-serve`, `--gguf-profile`) are implemented and tested against synthetic
mixed-type models (`cos >= 0.9999`). The real 37 GB checkpoint has not been run here.

Remaining: `.q4e` FP32 parity (`G5.1`), a real-weight GGUF run, cross-turn prefix reuse, release
packaging.

## Docs

`BLUEPRINT.md` · `CONTEXT_CONTRACT.md` · `docs/GGUF_PHASE0.md` · `docs/GGUF_PHASE1.md` ·
`docs/GGUF_PHASE4.md` · `harness/docs/PROTOCOL.md`
