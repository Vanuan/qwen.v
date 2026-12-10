# Preflight — toolchain state, 2026-12-08

Recorded so the next session does not rediscover any of it. Everything below was executed and observed, not assumed.

## Installed and verified

| Component | Version / location | Verification performed |
| --- | --- | --- |
| V | 0.5.3 `c53fad0`, `.toolchain/v/v/v` | `v version`; `v -prod -gc none -cc gcc -cflags "-O3"` compiled and ran a program |
| `$embed_file` | built into V | compiled a `const b = $embed_file('blob.bin')` program, printed `b.len == 8` |
| CUDA toolkit | 12.4.131, `/usr/bin/nvcc` | `__dp4a` built for `sm_61`; PTX contains `dp4a.s32.s32`, SASS contains `IDP.4A`; `-Xptxas -v` printed `0 bytes spill stores, 0 bytes spill loads` |
| libcuda | `/usr/lib/x86_64-linux-gnu/libcuda.so` (+ `.so.1`) | present and linkable |
| Python | 3.14.4 | — |
| numpy | 2.3.5 | used by the codec and tests |
| pytest | 9.0.2 | `make gate0` -> 32 passed |

Installation was from the official release asset, no root:

```
https://github.com/vlang/v/releases/download/0.5.3/v_linux.zip
unzip -q v_linux.zip -d .toolchain/v      # zip root is a single `v/` directory
chmod +x .toolchain/v/v/v                # the zip does not restore the exec bit
```

The toolchain lives inside the repo because `/tmp` is cleared between agent invocations and `~` is not writable under the sandbox. It is ignored by `.gitignore`.

## Verified working set

```
make preflight      # versions of v, nvcc, libcuda
make consts         # regenerate src/consts.v + csrc/qwen4_dims.cuh
make gate0          # consts + the 32-test format/layout gate
python3 tools/repack.py --check-params          # Gate 0.0, currently FAIL by design (exit 2)
python3 tools/repack.py --synthetic --scale tiny --out build/tiny     # real small artifact
python3 tools/repack.py --synthetic --scale full --sparse --no-core --out build/full
python3 tools/repack.py --verify --out build/tiny
```

## Blocked, and what unblocks each

1. **CUDA 12.8 cannot be installed here.** `sudo` is hard-blocked by the sandbox (`The "no new privileges" flag is set`), so no apt install and no NVIDIA runfile.
   This is *not* currently blocking: 12.4 emits the same `sm_61` code path, and the 12.8 pin exists to stay below the CUDA 13.0 cut that removes Pascal, plus reproducibility. Options when root is available: `cuda-toolkit-12-8` from the NVIDIA repo, plus a Pascal-capable driver that meets 12.8's minimum. Verify with `nvidia-smi` and `nvcc --version` afterwards. If root is never available, a user-local runfile install (`--toolkit --toolkitpath=...`) is possible but needs ~4 GB and disk is 98% full.
2. **No GPU device from this shell.** `nvidia-smi` cannot talk to the driver, so G1–G5 (bandwidth, kernels, VRAM ceiling, end-to-end) are unrunnable here regardless of toolkit version.
3. **Checkpoint shapes are no longer a blocker.** `config.json` and all 33 safetensors
   headers were fetched from `huggingface.co/Qwen/Qwen4-35B-A3B` and reduced to
   `docs/qwen4_tensor_inventory.json`. Gate 0.0 now closes exactly. The *oracle dump* still
   needs the 113 GB of weights plus torch, which is a different (and later) problem.

## Environment constraints that shaped the work

* **Disk: 19 GB free, 98% used.** Full-scale artifacts are 19.1 GB (core) + 11.5 GB (engram). All full-scale tests therefore use `ftruncate` sparse files, guarded by a probe that skips the test on filesystems without hole support. The suite never materialises more than ~220 KB.
* **30 GB RAM, 21 GB free.** The 16.875 GiB expert pool will not fit comfortably beside the OS; `--scale` plans for a Q3_K fallback (12.9 GiB).
* **CPU has AVX2 + F16C but no AVX-512/VNNI.** The cold-expert path must use `_mm256_maddubs_epi16`; `vpdpbusd` does not exist on this machine.
* **`libcudart.so.12` is installed system-wide.** It is banned by the contract, so G1.1's `readelf -d` check matters: an accidental `-lcudart` would link silently.

## Result of the gates

`make gate0` -> **70 passed**, covering:

* Q4_0 geometry, nibble order, 18-byte blocks, 72-byte engram rows
* reconstruction error within `|d|`, cosine >= 0.995, re-encode bit-identical
* full-scale layout: engram exactly 11,520,258,048 B, core exactly 19,433,082,880 B, every
  expert offset 4 KiB-aligned
* a real sparse 11.5 GB engram file, plus header CRC corruption detection
* `test_profile.py` re-deriving all 12 component counts from the checkpoint inventory and
  comparing them against `repack.FULL_PARAMS`
* generated `src/consts.v` passing `v -check-syntax`
* generated `csrc/qwen4_dims.cuh` compiling under `nvcc -arch=sm_61` with its `static_assert`s

`--check-params` now **passes** with residual 0 against the Hub's 56,823,261,843 params.
`--budget` reports the real constraint: fixed VRAM is 1,448.6 MiB at 8k/Q8. Option (b) keeps
**zero** experts in VRAM, so the free-VRAM budget is spent on context, not on a cache.

## Option 2 (repack) state — 2026-12-09

The packer now has the layout the kernels actually read, verified end-to-end on a tiny
synthetic safetensors checkpoint:

```
python3 tools/repack.py --check-checkpoint <ckpt_dir>   # headers only: names/shapes/PLE metadata
python3 tools/repack.py --pack <ckpt_dir> --out build/full
make synthetic-full                                    # sparse zero-weight artifacts, same layout
```

* GPU Q4_0 (`dense`, `shared`, `lmhead`) is written SoA `[qs | d]`, and `dense_layout()`
  makes every such tensor start 16-byte aligned (`q4_dot32_soa` issues an `LDG.128`).
  `verify_soa_plan()` and `test_pack.py` pin both properties.
* `experts`/`embed_tokens` stay AoS; a router row is AoS Q8_0 (`block_q8_0`).
* `q_proj` `[head][q|gate]` is de-interleaved to `[q | gate]` before quantisation; an expert
  is `[gate | up | down]`, matching the AVX2 expert reader.
* `make synthetic-full` produces `19,725,053,952` B core + `11,520,258,048` B engram as sparse
  files; `--load-check` and `--verify` accept them. They are *structural* (zero weights):
  they exercise the loader, arena and VRAM ladder, not model quality.
* Gate 0 now runs **80 tests** (the 8 added by `test_pack.py` plus the checkpoint preflight).

## Option 2 follow-up — 2026-12-09 (on silicon)

* **PLE pad regression fixed.** Pre-sequence positions now pad the n-gram hash with
  `eos_token_id = 248044`, not 0. `--ple-rows <pos> <s0..s7>` exposes the hash and
  `test_ple_hash.py` compares it against an independent Python mirror. This also uncovered
  that **V 0.5.3's `*%`/`+%` wrapping operators silently evaluate to 0**; the polynomial
  hash now calls `qw4_hash_step()` in `src/cuda_sys.h`, where C unsigned arithmetic wraps
  by definition. Every PLE row before this fix was `offset + 0`.
* **Q3_K routed-expert path is validated and enabled.** `tools/q3kformat.py` decodes
  bit-identically to `gguf.quants.dequantize(..., Q3_K)` on arbitrary raw blocks, and the
  AVX2 kernel matches a Python reconstruction of the same bytes (`cos >= 0.99999`).
  `--expert-quant q3k` / `make synthetic-full EXPERT_QUANT=q3k` writes a
  15,446,863,872 B core (13.84 GB expert pool, 16.27 GB host guard).
* **G4.4 and G5.2 now pass on this host** using the Q3_K structural artifact:
  `make probe-vram` (1,000 tokens, 13.9 GB RSS, 0 swap) and `make determinism`
  (bit-identical). G5.1 still needs the BF16 checkpoint + torch.
* **`rope_theta` moved into the v3 header** (`rope_theta_bits`, float bits in the old
  reserved u32). `--pack` fills it from `config.json`; `--gen` uses it when the fifth
  argument is absent (synthetic artifacts carry 0 → the 1e7 default).
* **`--pack` prints progress + ETA** per GiB. `oracle_dump.py --gen N` now writes a greedy
  continuation (`gen.txt`), and `parity.py` prefers it over prompt-position argmax;
  `make parity` generates `PARITY_TOKENS` (default 64) tokens.
* Isolated 6-thread AVX2 throughput (40 layers, synthetic weights): **Q4_0 53.7 ms/token
  (10.6 GB/s)**, **Q3_K 68.1 ms/token (6.4 GB/s)**. In the full engine both are
  bandwidth-bound against the concurrent GPU stream and land within noise of each other
  (~44 s for load + 200 tokens). `MADV_HUGEPAGE` was tried on the expert mapping and made
  the fill 4× slower (synchronous compaction, zero huge pages) — do not add it.
* `make gate0`: **93 passed**.

## Wrap-up items — 2026-12-09

* **Wrapping arithmetic audit.** `src/` has no remaining `*%`/`+%`/`-%`. The xoshiro256++
  and splitmix64 seed (— a zeroed PRNG would still pass determinism) now live in
  `src/cuda_sys.h`, and `--rng-check [seed]` + `test_prng.py` compare the first eight words
  against an independent Python mirror and require 4096/4096 non-zero draws.
* **`--pack-hf <repo|dir>`.** Validates `config.json`, the index and *every shard header*
  (names/shapes) before any big transfer; reads the PLE metadata buffers with ranged GETs;
  pre-creates the two artifacts; then fetches one shard at a time, packs it, fsyncs, deletes
  it and records progress. `.pack_progress.json` resumes after a kill; a mismatched state
  forces a fresh pack. Local-directory mode is covered by `test_pack_hf.py` and produces
  bytes identical to `--pack` (including the resume path). Peak disk = core + engram + one
  shard + 2 GiB, checked up front against `disk_usage`.
* **Steady-state decode breakdown.** `--gen` now warms 4 tokens, then prints tok/s and
  per-token `cpu_moe`, `gpu`, `sync`, `engram`. Short runs are GPU-bound: **78.9 ms/token
  (12.7 tok/s)**, `sync=37.4 ms`, `cpu_moe=31.3 ms`. Over the 1,000-token soak the CPU MoE
  drifts to ~53 ms (laptop thermals) and becomes the critical path: **102.7 ms/token
  (9.7 tok/s)**, `sync` unchanged. `make determinism` compares only the token line so the
  timing output does not break G5.2.
* **`tools/chat.py`.** ~60-line tokenizer bridge (tokenizer.json → ids → `--gen` → text),
  with a fake-engine test; the V binary remains dependency-free. `tokenizers` is installed
  under `build/pydeps` for this host.
* `make gate0`: **102 passed**.
