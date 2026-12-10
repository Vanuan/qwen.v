# Qwen4-35B-A3B on GP107 — v2.1, verified against the real checkpoint

Status: **v2.4**, 2026-12-08. Option (b) implemented on the host side; the V driver builds, embeds the cubin/PTX pair and clears G1.1. Every `[V]` number comes from the real checkpoint, every `[M]` number was measured here.

---

## 0. Verdict, revised twice

v1 did not add up. v2 fixed the arithmetic but budgeted a **1.14 B** dense spine. The real
dense spine is **1.68 B** `[V]`, because HyperConnection is not a 4×4 matrix — it is a
low-rank-256 mixer costing **343 M parameters** (347 MiB at Q8, 184 MiB at Q4). That single
omission, present in v2 *and* in the reviewed patch, is larger than the entire expert cache.

| Claim | v2 / patch | Reality `[V]` |
| --- | --- | --- |
| Total params | 56.8 B | 56,823,261,843 exactly |
| Text-only | ~55.0 B | 55,518,065,827 |
| Vision + MTP | 0.45 B + ~2 B | 446,571,248 + 858,624,768 |
| Dense spine | 610 MiB (v2) / 700–768 MiB (patch) | **912.5 MiB** @ Q4_0 |
| Fixed VRAM | 1,098 / 1,220–1,290 MiB | **1,448.6 MiB** |
| Engram rows | 160,003,584 | **160,003,584** (128 × 1,250,028) — unchanged |
| QSA heads | 16 (v2) / 24 (patch) | **16** |

**Decision: option (b).** The GPU holds the dense spine, the shared experts, the LM head and
all recurrent state. Every routed expert runs on the CPU, always, on one fixed schedule — no
cache, no LFU/LRU, no `slot_of_expert` indirection, no hit/miss branching. Caching 0.87 % of
10,240 experts would have bought ~1.5 tok/s while keeping the branchiest code in the engine
alive; that trade is refused.

Measured on this host (`csrc/avx2_cold.c`, 12 threads, i7-8750H): the expert path costs
**35–37 ms/token at 15.1–16.1 GB/s**, about 85 % of the 17.6–19.1 GB/s streaming ceiling. So
decode ceiling is **~19 tok/s**, realistic 8–12, and it is bounded by *CPU memory bandwidth* —
nothing on the GTX 1050 can improve it.

---

## 1. Ground truth `[V]`

Source: `huggingface.co/Qwen/Qwen4-35B-A3B`, `config.json` + all 33 safetensors headers
(fetched 2026-12-08; repo created 2026-12-03, Apache-2.0). Regenerate with the inventory
JSON in `docs/`; `tools/tests/test_profile.py` fails if the profile drifts from it.

| Component | Params | Note |
| --- | --- | --- |
| Engram (`ple_embedding.ngram_embedding`) | 20,480,458,752 | 128 shards × [1,250,028, 128] |
| Routed experts | 32,212,254,720 | 40 × 256 × 3,145,728 |
| GDN dense | 1,011,553,920 | 30 × 33,718,464 |
| QSA dense | 285,744,640 | 10 × 28,574,464 |
| HyperConnection | 343,023,616 | 40 × 2 × 4,235,264 |
| Routers | 20,971,520 | `mlp.gate` |
| PLE aux | 21,028,899 | key_proj / conv1d / norms |
| Shared experts | 125,911,040 | incl. `shared_expert_gate` |
| Embed / LM head | 508,559,360 each | untied |
| **text total** | **55,518,065,827** | |
| MTP (stripped) | 858,624,768 | 1 MoE layer + attention |
| Vision (stripped) | 446,571,248 | 27 blocks, 1152 hidden |
| **grand total** | **56,823,261,843** | matches the Hub metadata |

### 1.1 Constants the prose got wrong

| Field | config.json | Correction |
| --- | --- | --- |
| `num_attention_heads` | **16** | not 24 |
| `head_dim` (QSA) | **256** | not 128 |
| `num_key_value_heads` | 2 | — |
| `partial_rotary_factor` | 0.25 | was absent |
| `output_gate_type` | sigmoid | was absent |
| `indexer_n_heads/head_dim/budget` | 4 / 128 / 2048 | — |
| `hc_count` / `hc_lowrank` | 4 / **256** | low-rank mixer, not a 4×4 matrix |
| `mamba_ssm_dtype` | **float32** | GDN state is FP32 (60 MiB), not FP16 (30 MiB) |
| `linear_conv_kernel_dim` | 4 | conv state missing from v2 |
| `ple_layer_ids` | [2] | zero-based **layer 1**, not "after layer 1" |
| `ngram_size` / `split_ngram_parts` | 3 / 128 | lookup is per-shard |
| `max_position_embeddings` | 1,048,576 | we cap at 8,192 by VRAM, not by model |

The "160,000,768 rows" figure is not reproducible: 128 shards × 1,250,028 rows = exactly
160,003,584, and v2's number was right. What *is* new is that the table is sharded, so the
row address is `part * 1,250_028 + row_in_part` and each shard is 90,002,016 B (not a 4 KiB
multiple). Concatenating shards yields the 4 KiB-aligned 11,520,258,048 B file, which is
what `repack` does.

### 1.2 HyperConnection, for real

Per layer, two blocks (attention and MLP), each:

```
h[4][2048]  --[256 x 8192 down]-->  low-rank 256
            --[8192 x 256 up]---->  mixed 4-stream residual
            +[4 x 8192 inject]--->  per-stream gate
            --> hc_norm [8192]
```

8192 = `hc_count × hidden_size` = 4 × 2048. That is 4,235,264 params per block,
8,470,528 per layer, 343,023,616 total.

---

## 2. Gate 0.0 — now passes

`python3 tools/repack.py --check-params` → residual **0**, exit 0. The books close exactly
because vision and MTP are counted as explicitly stripped, not left as a fudge factor.

---

## 3. Memory map

### 3.1 VRAM, fixed regions in allocation order `[D]`

Defaults: HC Q4_0, LM head Q4_0, KV Q8_0 at `MAX_CTX = 8,192`.

| Region | Bytes | MiB |
| --- | --- | --- |
| Dense spine (GDN+QSA+PLE aux Q4_0, HC Q4_0, routers Q8_0; norms/dt/A_log/conv FP32) | 962,699,264 | 918.1 |
| Shared experts Q4_0 | 70,828,032 | 67.5 |
| LM head Q4_0 | 286,064,640 | 272.8 |
| GDN state, 30 × 32 × 128 × 128 FP32 | 62,914,560 | 60.0 |
| conv1d rolling state, 30 × 8192 × 3 FP32 | 2,949,120 | 2.8 |
| PLE conv state, 8192 × 9 FP32 | 294,912 | 0.3 |
| QSA KV, 10 × 8,192 × 1024 Q8_0 | 89,128,960 | 85.0 |
| Indexer K-cache, 10 × 2,048 groups × 128 @ FP32 | 10,485,760 | 10.0 |
| Scratch + prefill activations | — | 32.0 |
| **Fixed** | 1,518,919,680 | **1,448.6** |

There is **no expert cache**. The slab above the fixed regions stays free for the driver and
for prefill staging, and `MAX_CTX` is derived at boot instead of baked in — never by degrading
a weight quant:

**GPU Q4_0 layout is SoA.** The GPU-resident `dense`, `shared`, and `lm_head` Q4_0 tensors are
packed per tensor as `[ qs: n_out·nb·16 | d: n_out·nb·2 ]` (identical byte count to the AoS
`block_q4_0` stream, so section sizes and the ladder are unchanged). This lets `qwen4_gemv_q4_0`
issue 16-byte `LDG.128` qs loads (lane stride 16 B) — the fix that took G1.2 from 34.6 to
93.8 GB/s. The routed `experts` and `embed_tokens` sections stay **AoS** (`block_q4_0`) for the
AVX2 pool and host embedding dequant. `tools/repack.py` implements this in one place:
`place_matrix()` streams every tensor to its section offset, splitting the Q4_0 nibble and
scale streams for the GPU sections, and `dense_layout()` gives every GPU Q4_0 tensor a
16-byte start offset (the LDG.128 requirement — `verify_soa_plan()` checks it). `q_proj` is
de-interleaved from `[head][q|gate]` to `[q | gate]` before quantisation, and the fused
expert tensor is written as `[gate | up | down]` per expert. `make check-ckpt` validates a
checkpoint's tensor names/shapes/PLE metadata from headers only; `make pack` writes both
artifacts. `make synthetic-full` writes the same layout with sparse zero weights so the
VRAM/loader gates do not need the checkpoint.

| `cuMemGetInfo` free | slab (−64) | policy |
| --- | --- | --- |
| < 1,445.1 | — | abort, naming the region that overran |
| 1,445.1 – 1,512.6 | 1,381.1 | `MAX_CTX = 4,096`, KV Q4_0 (22.5 MiB) |
| ≥ 1,512.6 | ≥ 1,448.6 | `MAX_CTX = 8,192`, KV Q8_0 (85 MiB) |
| ≥ 1,607.6 | ≥ 1,543.6 | `MAX_CTX = 16,384`, KV Q8_0 (170 MiB) |
| ≥ 1,797.6 | ≥ 1,733.6 | `MAX_CTX = 32,768`, KV Q8_0 (340 MiB) |

Both the KV cache **and** the indexer K-cache scale with `MAX_CTX`, so each tier
recomputes both slices (`fixed_at()` in `repack.py`, `fixed_at()` in `cuda_drv.v`).
Treating the 8k indexer slice as a fixed 10 MiB constant under-allocates by 10 MiB
at 16k and 30 MiB at 32k — it would silently hand the KV append memory that belongs
to scratch.

The 32 MiB scratch slab also carries two 1.69 MiB ping-pong expert staging buffers, used
only for prefill above batch ~200 where `dma_stream` can amortise the PCIe transfer.

### 3.2 Quantisation of the dense spine `[D]`

| Thing | Params | Q4_0 | Q8_0 |
| --- | --- | --- | --- |
| GDN + QSA + PLE aux | 1,318,327,459 | 741.5 MB | — |
| HyperConnection | 343,023,616 | 193.0 MB | 364.5 MB |
| Routers | 20,971,520 | — | 22.3 MB |

HC at Q8_0 costs +164 MiB for a residual-mixing matrix. Default is Q4_0; measure Tier-B
perplexity before trusting either.

### 3.3 Host and disk `[D]`

| Artifact | Bytes |
| --- | --- |
| `qwen4_core.q4e` | 19,725,053,952 (18.4 GiB) |
| \u251c input embeddings `embed_tokens` (untied) | 286,064,640 (272.8 MiB) |
| `qwen4_engram.bin` | 11,520,258,048 (10.729 GiB) |
| Expert pool Q4_0 | 18,119,393,280 (16.875 GiB) |
| Expert pool Q3_K | 13,841,203,200 (12.89 GiB) |

`tie_word_embeddings = false`, so `embed_tokens` is a distinct Q4_0 section (the same shape as
`lm_head`); the packer emits it rather than aliasing. PLE n-gram hash metadata
(`layer_multipliers`, head offsets and prime vocab sizes) is derived exactly from the config
(`seed=1234`, `ngram_vocab_size_base=10,000,000`) and reconciles with the checkpoint's
160,003,584 rows; `consts.v` carries it as three small arrays.

Host RAM: 16.875 GiB pageable for the routed experts plus 272.8 MiB for `embed_tokens`, no
`mlock`. `arena_init` reads `/proc/meminfo` `MemAvailable` and refuses to start unless it is
at least `experts_bytes + 2 GiB`, so swap thrashing cannot silently drop CPU decode. Prefer
Q3_K experts on a 30 GB box. Pinned staging is ~5.2 MiB; `RLIMIT_MEMLOCK` is reported with the
exact byte requirement if it is too low (the stock 64 KiB fails).

Engram addressing is page-straddle aware: `byte_off = row*72`, `lba = byte_off & ~4095`,
`in_slot = byte_off & 4095`, `read_len ∈ {4096, 8192}`. The ring is 32 × 8 KiB and
4 KiB-aligned: the arena allocates it with `cuMemHostAlloc(..., CU_MEMHOSTALLOC_DEVICEMAP)`
so GP107 reads it zero-copy, while the host-only path uses `posix_memalign(4096)`. Never
`cuMemHostRegister` on `malloc` memory: it fails `O_DIRECT` alignment and still draws
`RLIMIT_MEMLOCK`. `io_uring` submits `READ_FIXED` against the whole 256 KiB ring as one
registered buffer; it is probed at open and falls back to `O_DIRECT pread` with identical
byte semantics (this sandbox blocks the io_uring syscalls with `EPERM`).

Two wiring decisions, made before the cubin freeze:

* **PLE gather is CPU-side.** `engram_io.gather_q8_1` dequantises the 16 × 72 B rows and emits
  Q8_1 of the 2,048-float vector (2,560 B) into pinned staging; `HtoD` is one small copy. This
  adds no kernel and drops the DEVICEMAP requirement for PLE (the ring keeps it for other
  uses). Each 128-dim row is four Q4_0 blocks, so Q8_1 block boundaries align with the file.
* **RoPE uses a per-token CPU `cos`/`sin` slice**, not a `[max_ctx, 32]` VRAM table: 32 floats
  each, computed into a 512 B pinned buffer (pos and indexer group-start) and uploaded once per
  token. The arena accounts a 512 B `rope` scratch view; no ladder change.

---

### 3.4 QSA tensors — read from the inventory, not guessed `[V]`

| tensor | shape | note |
| --- | --- | --- |
| `self_attn.q_proj` | [8192, 2048] | 4096 q + 4096 output gate (sigmoid), not 4096 total |
| `self_attn.k_proj` | [512, 2048] | 2 KV heads × 256 |
| `self_attn.v_proj` | [512, 2048] | 2 KV heads × 256 |
| `self_attn.o_proj` | [2048, 4096] | 16 heads × 256 |
| `self_attn.q_norm` / `k_norm` | [256] | per head_dim, not per head |
| `indexer.index_qk_proj` | [640, 2048] | 4×128 q + 1×128 k (fused) |
| `indexer.q_layernorm` / `k_layernorm` | [128] | |

Two consequences for `qsa_sm61.cu`: the attention output is `sigmoid(gate) * o`, with the gate
produced as the second half of `q_proj` **per head** (`.view(..., -1, head_dim*2).chunk(2,-1)`);
and the GQA ratio is **8:1** (16 q-heads over 2 KV heads), so one KV tile serves 8 heads per
layer — load it once into shared and reuse it across all 8, or the KV traffic multiplies by 8.

Indexer semantics, also from the modelling source rather than inferred:

* `index_qk_proj` splits **by size**: q = first `4×128`, k = last `1×128` (not interleaved).
* The persistent cache holds **one 128-dim key per group** (mean over `compress_ratio`
  tokens), then RMSNorm, then RoPE — i.e. `ctx/4` entries per layer, so it tracks the
  context: 5.0 / 10.0 / 20.0 / 40.0 MiB (FP32) at 4k / 8k / 16k / 32k. That is a separate
  region from the KV cache and is included in `fixed_bytes`, recomputed per tier.
* Incomplete groups accumulate in a persistent `roll_sum[128]` per layer (5 KiB for 10),
  which `qwen4_qsa_indexer_append` zeroes only when a group completes.
* `score(group) = Σ_heads relu(q_h · k_g) / sqrt(128)` — relu **per head**, summed after.
* `group_budget = indexer_budget // compress_ratio = 512`, and only *complete* groups are
  candidates; below 2,048 tokens the indexer is bypassed and attention is dense.

Experts are stored fused too: `mlp.experts.gate_up_proj [256, 1024, 2048]` and
`mlp.experts.down_proj [256, 2048, 512]`. The `[gate(512) | up(512)]` row order is what
`avx2_moe` already assumes, so the repacker must not re-split them.

---

## 4. Roofline — additive per layer, not max over the token

v2 added the dense spine and the experts into one `max()`, which assumed the CPU cold path
could overlap with *all* GPU dense work. It cannot: layer `l+1` needs layer `l`'s MoE sum,
so CPU misses for layer `l` overlap only with layer `l`'s own shared + cached experts.

```
t = (B_dense + B_shared + B_lm + B_state_RW + B_kv_attend) / ~94 GB/s   ← GPU, MEASURED
  + N_experts · 1.6875 MiB / BW_experts                                ← CPU, MEASURED
  + 0.6 ms
```

with `B_dense` 912.5, `B_shared` 67.5, `B_lm` 272.8, `B_state_RW` = 60 read + 60 write,
`B_kv_attend` = attended-only 21.3 MiB ⇒ 1,462 MB = 1,394 MiB.

G1.2: GPU Q4_0 weights are now stored **SoA** (`[qs n_out·nb·16 | d n_out·nb·2]`, same
bytes) and `qwen4_gemv_q4_0` does an int4 (`LDG.128`) qs load with 4 rows/warp. On the real
GTX 1050 Ti Max-Q this moved the dp4a GEMV from **34.6 → 93.8 GB/s** on 2048×466033
(2048→512: 79 GB/s; 512→2048: 48.7 GB/s where `nb=16` idles half the warp), parity
`cos=1.0`, 0 spills / 54 regs. The raw uint4 streaming ceiling is 103 GB/s. The GPU term is
**~15.4 ms** (not the earlier 37 ms the AoS layout cost, nor the modelled 14.6 ms).

The routed-expert path now has two formats. Isolated on the 6-thread AVX2 pool (40 layers,
320 experts, synthetic weights): **Q4_0 53.7 ms/token (10.6 GB/s)**, **Q3_K 68.1 ms/token
(6.4 GB/s)**. Q3_K does ~2× the unpack work per weight but moves 24 % fewer bytes, so in the
engine (where the GPU is streaming ~1.3 GB/token at the same time) the two land within
noise of each other: ~44 s for a load + 200 generated tokens each on this host. Q3_K's
value is the 12.89 GiB host pool: it is the only format that fits when `MemAvailable` is
under the 20.55 GB Q4_0 guard.

Steady-state decode on the Q3_K structural artifact (`--gen`): a 120-token run measures
**78.9 ms/token (12.7 tok/s)** with `cpu_moe=31.3 ms`, `sync=37.4 ms` (CPU waiting on the
router-packet DtoH, so the GPU is the critical path), `gpu=3.4 ms`, `engram=0.0 ms`. Over a
sustained 1,000-token soak the CPU MoE drifts to ~53 ms as the laptop throttles and becomes
the critical path: **102.7 ms/token (9.7 tok/s)**, `sync` unchanged at 37.1 ms. The earlier
120–145 ms/token figure was measured under host memory pressure, not steady state.

The expert term is measured on the real layer path (`csrc/avx2_moe.c`, i7-8750H,
540 MiB per token, 3 tokens):

| threads | ms/token | GB/s |
| --- | --- | --- |
| 6 (default) | 34.99 | 16.18 |
| 8 | 35.25 | 16.06 |
| 12 | 48.52 | 11.67 |

SMT is actively harmful: 12 threads is **39 % slower** than 6, because the
hyperthreads contend for DDR4 load queues. The pool therefore defaults to the
physical-core count. 16.2 GB/s is ~85–90 % of the 17.6–19.1 GB/s streaming
ceiling, so the path is memory-bound, not instruction-bound.

t ≈ 15.4 (GPU, measured) + 35.0 (experts) + 0.6 ≈ **51 ms ⇒ ~20 tok/s ceiling**, 8–12 realistic.

A 3-bit expert format cuts bytes by 23.6 % (540 → 412.5 MiB). At 85 % of the ceiling that is
worth **at most ~4 tok/s**, and only if unpack cost stays flat — so adopt it for host RAM
(16.88 → 12.89 GiB), not for speed.

---

## 5. Interfaces

### 5.1 Driver FFI — versioned symbols only

`libcuda.so` exports both the CUDA 3.0 legacy entry points and the 64-bit `_v2` ones; the
unversioned `cuMemAlloc` takes an `unsigned int`. Verified on this machine:

```
cuMemAlloc   T  # legacy, 32-bit size
cuMemAlloc_v2 T # 64-bit size
```

`cuda.h` is included **only for prototypes**: V emits no C prototypes for `fn C.*`, and GCC 15
rejects implicit declarations. The `_v2` entry points are still named explicitly and the
`cuMemAlloc`/`cuMemGetInfo` macro remapping is never used. `cuMemGetInfo_v2` takes `size_t*`,
so it is bound as `&u64`; a `&u32` binding writes 8 bytes into a 4-byte slot. `cuMemAlloc_v2`
takes a `size_t` length and is likewise bound as `u64`.

V has no `<cuda.h>` macro remapping, so bind **`cuMemAlloc_v2`, `cuMemFree_v2`,
`cuMemGetInfo_v2`, `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`** explicitly and use
`CUdeviceptr` as a `u64`, never `voidptr` (which makes gcc's pointer checks fail).

Closed surface (24 symbols):

```
cuInit cuDeviceGet cuDeviceGetAttribute cuDevicePrimaryCtxRetain cuCtxSetCurrent
cuMemGetInfo_v2 cuMemAlloc_v2 cuMemFree_v2 cuMemcpyHtoD_v2 cuMemcpyDtoH_v2
cuMemcpyHtoDAsync_v2 cuMemcpyDtoHAsync_v2 cuMemHostAlloc cuMemFreeHost
cuMemHostGetDevicePointer_v2
cuModuleLoadData cuModuleGetFunction cuLaunchKernel
cuStreamCreate cuStreamSynchronize cuStreamWaitEvent
cuEventCreate cuEventRecord cuEventSynchronize
```

`cuStreamWaitEvent` is the 23rd: the compute/DMA dual-stream overlap cannot be
written without it, so the earlier "22-symbol surface" was one short. `cuMemFreeHost`
is the 24th and completes teardown of the ~5.3 MiB of pinned staging. `test_cuda_drv.py`
pins the whole set, so an accidental extra binding fails the gate.

The bindings are wrapped in a small `CudaDriver` (`open`/`attach`/`load_module`/`get_func`,
`launch_kernel`, `mem_alloc`/`mem_free`, `host_alloc`/`host_free`, `stream_*`, `event_*`).
It owns no allocations itself: the arena frees its slab and pinned staging through the
driver, so teardown cannot double-free.

**No `-lqwen4_sm61`.** Measured: compiling a `<<<>>>` launch with `nvcc -c` leaves
`U cudaLaunchKernel`, so a static library built that way drags in `libcudart` and fails
G1.1. `nvcc --cubin` discards host code, so the cubin itself is clean. Kernels are
`extern "C" __global__` entries resolved once via `cuModuleGetFunction` and launched from V
through `cuLaunchKernel`.

### 5.1b Kernel ABI source of truth

`csrc/api.h` is the only place a kernel signature is written. Every `.cu` includes it, so
nvcc rejects a definition that drifts from its prototype (wrong arity, pointer depth, or a
pointer where a float belongs). `tools/gen_kernels.py` parses the same prototypes and emits
`src/kernels.v`:

* a `KernelTable` with one `cuModuleGetFunction` handle per kernel and a `resolve()` that
  uses the generated names (no hand-typed strings),
* one launch method per kernel that stages `kernelParams` in a **fixed `[N]voidptr` stack
  array**. `cuLaunchKernel` copies the array synchronously, so no slice or heap scratch is
  needed on the token path (`-gc none`).

Adding a kernel is one edit to `api.h` plus `make kernels`; `test_api.py` fails if
`kernels.v` is stale, if a `__global__` definition is missing from `api.h`, or if a wrapper
contains a `[]voidptr`.

### 5.2 Kernel ABI

```c
struct __attribute__((aligned(64))) MoeDispatchPacket {  /* 2,624 B, GPU -> CPU */
    int8_t   x_q8[2048];      /* Q8_1 codes, computed on the GPU */
    float    d8[64];          /* Q8_1 scale per 32-block */
    float    s8[64];          /* MUST be d8 * sum(q8): the ggml Q8_1 convention */
    float    weight[8];
    uint16_t expert_id[8];
};
```

The CPU **never re-quantises** the activation: it consumes `x_q8/d8/s8` as-is, so the
GPU and CPU rounding paths cannot disagree and the shared expert and the routed experts
see bit-identical inputs. `s8` must already include `d8` — a producer that ships the raw
integer block sum is off by a factor of `d8` on every block.

No miss mask: nothing is cached, so all eight are CPU work by definition. `router_shared`
writes this packet to pinned host memory *before* starting the shared expert, so the AVX2
pool is already running while the GPU finishes. The CPU returns one 8 KiB `y_delta` per
layer (`HtoD`), one coalesced copy and one event.

| kernel | launch | measured |
| --- | --- | --- |
| `qwen4_gemv_q4_0` | `n_out/8 × 256` | 44 regs, 0 spills, warp per row |
| `qwen4_hc_down` | `256/256 × 256` | 45 regs, `silu(acc / hc_count)` |
| `qwen4_hc_up` | `8192/256 × 256` | 45 regs, `sigmoid(acc)` |
| `qwen4_hc_reduce` | `2048/256 × 256` | 56 regs, mean over 4 streams |
| `qwen4_hc_inject` | `4 × 256` | 43 regs, `2·sigmoid(acc/4)` per stream |
| `qwen4_hc_post` | `8192/256 × 256` | 10 regs, `h += inj[s]·y` |
| `qwen4_gdn_step` | `32 × 256` | 128 regs, 1,664 B smem, decay → rank-1 → gated norm |
| `qwen4_gdn_l2norm` | `16 × 128` | 28 regs, per-head L2-norm, q × 1/√128 |
| `qwen4_gdn_gates` | `1 × 32` | 13 regs, `decay=exp(g)`, `beta=sigmoid(b)` |
| `qwen4_router_top8` | `1 × 256` | 80 regs, 3,840 B smem, no pre-norm, Q8_0 weights |
| `qwen4_conv_step` | `nch/256 × 256` | 24 regs, rolling kernel 4 + silu |
| `qwen4_ple_gate` | `4 × 256` | 18 regs, 128 B smem, signed-sqrt gate × value |
| `qwen4_ple_conv` | `8192/256 × 256` | 18 regs, k=4 d=3 depthwise + silu |
| `qwen4_quant_q8_1` | `n/256 × 256` | 56 regs, bit-identical to the AVX2 quantiser |
| `qwen4_qsa_append_kv` | `2 × 256` | 12 regs, pure store (K pre-normed/roped) |
| `qwen4_head_norm_rope_f32` | `n_heads × 256` | 18 regs, 1,152 B smem, `(1+w)` + rotate_half over rot=64 |
| `qwen4_qsa_indexer_append` | `1 × 128` | 19 regs, 640 B smem, pool → `(1+w)` → rotate_half |
| `qwen4_qsa_index` | `4 × 256` | 32 regs, 1,032 B smem, top-512 groups |
| `qwen4_qsa_attend_q8` | `(2, 8) × 256` | 38 regs, 2,048 B smem |
| `qwen4_qsa_attend_q4` | `(2, 8) × 256` | 40 regs, 2,048 B smem |
| `qwen4_qsa_reduce_gate` | `16 × 256` | 48 regs, LSE merge of 8 splits + `sigmoid(gate)` |
| `qwen4_rmsnorm_f32` | `1 × 256` | 12 regs, 128 B smem, `(1 + w)` |
| `qwen4_rmsnorm_grouped_f32` | `n_groups × 256` | 18 regs, 128 B smem, group = 2048 or head_dim |
| `qwen4_shared_expert_gate` | `1 × 256` | 39 regs, 128 B smem, `sigmoid(w·x)` |
| `qwen4_add_residual` | `n/256 × 256` | 8 regs |
| `qwen4_swiglu_f32` | `n/256 × 256` | 14 regs |
| `qwen4_argmax_f32` | `1 × 256` | 13 regs, 256 B smem |

All twenty-seven compile with **0 spill stores / 0 spill loads** and 0 bytes of stack
frame under `-arch=sm_61` (G1.3). `gdn_step` uses 128 registers because
`__launch_bounds__(256, 2)` caps it there; 3 blocks/SM spills 4 bytes, so 2 is the
correct occupancy. Correctness is unverified — there is no device in this sandbox.

QSA split-KV ABI (grid `(2, 8)` = one q-head group × one KV split per block; 16 blocks
keep all 5 SMs fed while each KV token is loaded once and reused across 8 q-heads):

```c
qwen4_qsa_attend_q{8,4}(q, k, v, active, n_active, tail_from, n_tail, pO, pm, pl)
qwen4_qsa_index(q_idx, idx_cache, n_valid, bypass, scores, active_groups, n_active)
qwen4_qsa_indexer_append(idx_cache, roll_sum, k_tok, cos, sin, eps, pos, rope_dims)
qwen4_qsa_append_kv(k_cache, v_cache, k_new, v_new, cos, sin, pos, rope_dims)
qwen4_qsa_reduce_gate(pO, pm, pl, gate, y)
```

`tail_from`/`n_tail` carry the up-to-3 most recent causal tokens that
`select_compression_indices` appends *outside* the 2,048-token budget; split 0 attends
them after its group slice. Dropping them is a coherence bug past 2,048 tokens, not a
rounding difference.

### 5.3 Build

`nvcc --cubin` takes exactly one input file (measured: `nvcc fatal : A single input file is
required for a non-link phase when an outputfile is specified`). Use a unity TU:

```bash
nvcc --cubin -O3 -arch=sm_61 -Xptxas -O3,-v -o src/qwen4_sm61.cubin csrc/kernels_all.cu
nvcc --ptx   -O3 -arch=sm_61                          -o src/qwen4_sm61.ptx  csrc/kernels_all.cu
```

`csrc/kernels_all.cu` is six `#include` lines (each also includes `csrc/api.h`). Per-kernel
`__launch_bounds__(256, N)`, never a global `--maxrregcount`. `make kernels` regenerates
`src/kernels.v` from the same header; `gate0` depends on it, so a signature change that is not
re-generated cannot pass.

### 5.4 Verified forward-pass arithmetic (transformers 5.26.0.dev0)

Read from `modeling_qwen4_moe.py` / `configuration_qwen4_moe.py`, not inferred. Several items
differ from the v2.4 assumptions, which is why the cubin is not frozen yet:

| Item | Source truth | Consequence |
| --- | --- | --- |
| `Qwen4MoeTextRMSNorm` | `x * rsqrt(mean(x²)+eps) * (1 + w)`, weights init 0 | `rmsnorm_f32` is `(1+w)`; `q_norm`/`k_norm`/`hc_norm`/`norm_key`/`norm_query`/`norm_conv`/indexer norms all use it |
| GDN output norm | `Qwen4MoeTextRMSNormGated`: `w * rms(x) * act(z)`, `w` init 1, `act = output_gate_type = sigmoid` | not `(1+w)`; the current `gdn_step` omits this norm entirely |
| RoPE | HF `rotate_half`: dims `d` and `d+rot/2` pair; cos is duplicated (`cat(f,f)`) | **fixed**: `head_norm_rope_f32` and `indexer_append` use rotate_half over rot=64 (rot/2 cos entries), norm before RoPE |
| Router | no norm; `norm_topk_prob=True`; Q8_0 weights | internal RMSNorm and `eps` removed; Q8_0 dot added |
| Shared expert | `sigmoid(shared_expert_gate · x) * expert(x)` | new `qwen4_shared_expert_gate` |
| HC mix | equations at the top of `hc_mix_sm61.cu` | `hc_down`/`hc_up` now apply `/4`+silu and sigmoid; `hc_reduce`/`hc_inject`/`hc_post` added |
| PLE | 16 heads × 128 dims (72 B Q4_0 rows), not 4; gate `signed_sqrt(|k·q|/√2048)` then `sigmoid`; added to **all 4** streams; dilated depthwise conv (k=4, d=3) | **fixed**: `ple_gate`/`ple_conv` + 16-row batch in `engram_io`, 288 KiB state registered |
| Final output | `hyper_connection_mixer(hidden_states)` — `GatedResidual(use_combine=False)` | no final RMSNorm before the LM head; `model.v` must run the HC mix |
| GDN body | separate `in_proj_qkv/z/b/a`, conv+silu, `beta=sigmoid(b)`, `g=−exp(A_log)·softplus(a+dt_bias)`, l2norm(q,k), gated norm | **fixed**: `conv_step`+silu, `gdn_l2norm`, `gdn_gates`, rewritten `gdn_step` with the gated norm |

The kernel set is now source-faithful, the untied `embed_tokens` section and the PLE hash
metadata are in `repack.py`, and `arena.v` lays out the single slab (host-runnable plan below).
`model.v` now wires the full forward pass: token-embed broadcast, PLE injection at layer 1,
the HC pre/post blocks, GDN/QSA/overlapped-MoE layers, the final HC mixer and the LM head,
plus the chunked loader and `--load-check`. Two items are flagged for the GPU host:

* **KV append is CPU-quantised.** The KV region is sized Q8_0/Q4_0 and `qwen4_qsa_attend_*`
  reads quantised blocks, but the frozen `qwen4_qsa_append_kv` stores FP32. So K/V are
  DtoH'd after their GPU norm+RoPE, quantised to blocks on the host and copied back. This is
  correct but adds a stream sync per QSA layer; a quantising append kernel would remove it.
* **PLE row hash and RoPE base** are isolated in `ple_rows_for`/`rope_cs`. The on-disk
  metadata is derived, but the exact n-gram window/padding rule and `rope_theta` are
  config-driven and must be confirmed against the real `modeling_qwen4_moe.py`/`config.json`
  before trusting the injected PLE vector (`--gen` takes a `rope_theta` override).

---

## 6. Gates

| Gate | Command | Criterion | State |
| --- | --- | --- | --- |
| **G0.0** | `repack.py --check-params` | residual 0 vs 56,823,261,843 | **PASS** |
| **G0.1** | `make gate0` | 102 tests: layout, 4 KiB alignment, Q4_0/Q3_K codecs (gguf-exact), SoA packing, checkpoint + HF shard preflight, PLE hash, PRNG vectors, generated V + CUDA headers compile | **PASS** |
| **G0.2** | `make kernels` + `test_api.py` | `csrc/api.h` ↔ `src/kernels.v` in sync, every `__global__` declared, zero `[]voidptr` staging | **PASS** |
| **G0.6** | `test_avx2_moe --selftest` | pool vs scalar, cos 1.000000000, rel 2.9e-7 | **PASS** |
| **G0.7** | `pytest test_avx2_moe.py` | full expert FFN vs `q4format`, Q3_K refused | **PASS** |
| **G0.3** | `avx2_cold --selftest` | SIMD vs scalar, rel 3.7e-7, cos 0.999991 vs FP32 | **PASS** |
| **G0.4** | `avx2_cold --check` | C decoder bit-matches `q4format.dequantize` | **PASS** |
| **G0.5** | `avx2_cold --bench` | ≥ 5 GB/s floor; measured 15.1–16.1 | **PASS** |
| **G1.1** | `readelf -d bin/qwen4_gp107` | `libcuda.so.1` only; no `libcudart`/`libcublas`/RPATH | **PASS** |
| **G1.4** | `qwen4_gp107 --plan` | ladder 4096/Q4 → 8k → 16k → 32k, refuses < 1,445.1 MiB | **PASS** |
| **G1.5** | `qwen4_gp107 --mem-plan` | regions contiguous in the documented order, sizes equal the generated consts, `layout_total` == ladder slab | **PASS** |
| **G1.2** | `make bench-gemv` | ≥ 85 GB/s effective on GDDR5 | **PASS: 93.8 GB/s** (SoA + int4 + 4 rows/warp; parity cos 1.0) |
| **G1.3** | `pytest test_kernels.py` | 28 kernels, 0 spills, ≤ 96 regs (≤128 for `gdn_step`), ≤ 24 KiB smem, `dp4a` in PTX | **PASS** (compile) |
| **G2.1** | `make test-gdn` | 8-step conv+l2+gates+FP32 delta-rule parity | **PASS** (cos 1.0 on GTX 1050 Ti) |
| **G3.1** | `make test-engram` | Cached Δ < 8 MiB, RSS Δ < 8 MiB, 72 B rows byte-exact (incl. page straddle) | **PASS** (io_uring on NVMe; Cached Δ 0.18 MiB) |
| **G4.1a** | `make test-qsa` | full chain at N=2051 (bypass+tail) and N=2056 (top-512), Q8 and Q4 | **PASS** (cos 1.0) |
| **G4.1b** | `make test-moe` | router Q8_0 + SoA shared expert + AVX2 routed + add, packet round-trip | **PASS** (ids exact, cos 1.0) |
| **G4.1c** | `make test-hc-ple` | SoA hc_*, ple 12-step dil-3 conv, quant, argmax | **PASS** (cos 1.0) |
| **G4.4** | `make probe-vram` | peak < free − 32 MiB; `MAX_CTX` policy honoured | **PASS** on a Q3_K artifact: 1,000 tokens, 13.9 GB RSS, 0 swap |
| **G5.1** | `make parity` | argmax ≥ 99 %, cos ≥ 0.99 vs FP32, ppl Δ ≤ 3 % vs same-quant | needs the BF16 checkpoint + `oracle_dump.py --gen` |
| **G5.2** | `make determinism` | identical xoshiro256++ stream across runs | **PASS** on a Q3_K artifact (bit-identical) |

The Tier-A kernel parity harness (`csrc/gpu_parity.cu`, test-only — links cudart and
`<<<>>>`) runs the exact shipped kernel source on silicon. It caught three bugs that
compile-only gates could not: (1) `qwen4_qsa_attend_*` used `warp_sum()`'s lane-0-only
reduction as if broadcast — fixed with `__shfl_sync(...,0)`; (2) `qwen4_router_top8`'s Q8_0
`*(int*)` load is 2-byte misaligned at the 34-byte stride — assembles from bytes now; (3) that
byte assembly must use unsigned bytes or a negative lower byte corrupts higher bytes via OR.

Two-tier numerics are unchanged from v2: Tier A compares against a dequantise→FP32 reference
(cos ≥ 0.99999), Tier B against the FP32 oracle (loose). Q4_0 roundtrip measures 0.9966, so
the *format* gate is 0.995 plus bit-identical re-encode, not 0.9999.

---

## 7. Status

| Item | State |
| --- | --- |
| Checkpoint | exists; 56,823,261,843 params; inventory in `docs/` |
| V | 0.5.3 c53fad0 at `.toolchain/v/v/v` |
| nvcc | 12.4.131; `__dp4a` → `dp4a.s32.s32` / `IDP.4A`; 0 spills on a probe kernel |
| libcuda | linkable; no device from this shell |
| CUDA 12.8 | blocked: sudo denied, no root |
| Disk | 19 GB free / 98 % — sparse artifacts only |
| Repacker | `tools/{q4format,q3kformat,streader,repack}.py`, Gate 0.0 + 0.1 green; `--pack` emits GPU SoA (`dense`/`shared`/`lmhead`), AoS experts/embed, de-interleaved `q_proj` |
| HF packer | `--pack-hf <repo|dir>`: config/index/headers validated before download, one shard at a time, `.pack_progress.json` resume; local mode is byte-identical to `--pack` |
| Live loop | `tools/chat.py` (tokenizer.json ↔ engine); `--gen` prints steady-state tok/s + per-stage breakdown |
| Routed experts | Q4_0 (18.12 GB pool) and Q3_K (13.84 GB pool, gguf-bit-identical decoder, AVX2 kernel gated `cos=1.0`) |
| Artifacts | `make synthetic-full [EXPERT_QUANT=q3k]` writes the frozen layout (sparse, structural); real weights need the checkpoint + `make check-ckpt`/`make pack` |
| CPU cold path | `csrc/avx2_moe.c`: 16.18 GB/s, 34.99 ms/token on 6 threads **[M]** |
| Codec harness | `csrc/avx2_cold.c`: Q4_0 `--check` vs `q4format`, streaming ceiling **[M]** |
| Kernels | 17 kernels compile for `sm_61`: 0 spills, 16–79 regs, QSA attend 40 regs / 2 KiB smem **[M]** |
| V driver | `src/cuda_drv.v`: 22 `_v2` symbols, embedded cubin 188,896 B + PTX 94,975 B **[M]** |
| Link | `DT_NEEDED`: `libcuda.so.1` only, no `libcudart`, no RPATH **[M]** |
| Gate suite | 102 tests via `make gate0` |
| Engine | not started |

---

## Appendix A — derivation script

```python
MiB = 1024**2; ALIGN = 4096
def up(n): return (n + ALIGN - 1) // ALIGN * ALIGN
q4 = lambda p: (p + 31) // 32 * 18   # rounds up to whole blocks
q8 = lambda p: (p + 31) // 32 * 34

P = dict(engram=20_480_458_752, embed=508_559_360, lm_head=508_559_360,
         experts=32_212_254_720, shared=125_911_040, routers=20_971_520,
         hyper_connection=343_023_616, gdn=1_011_553_920, qsa=285_744_640,
         ple_aux=21_028_899, mtp=858_624_768, vision=446_571_248)
text = sum(v for k, v in P.items() if k not in ('mtp', 'vision'))
assert text == 55_518_065_827
assert text + P['mtp'] + P['vision'] == 56_823_261_843

expert_bytes = q4(P['experts'] // (40 * 256))
assert expert_bytes == 1_769_472 and expert_bytes % 4096 == 0

dense = up(q4(P['gdn'] + P['qsa'] + P['ple_aux']) + q4(P['hyper_connection'])
           + q8(P['routers']))
assert dense == 956_792_832

gdn_state = 30 * 32 * 128 * 128 * 4          # FP32, mamba_ssm_dtype
conv_state = 30 * 8192 * 3 * 4
ple_conv = 1 * 8192 * 9 * 4                  # k=4, dilation=3
kv = 10 * 8192 * 2 * 256 * 2 * 34 // 32      # 8k ctx, Q8_0
idx = 10 * (8192 // 4) * 128 * 4             # indexer: one key per group
fixed = dense + up(q4(P['shared'])) + up(q4(P['lm_head'])) + gdn_state + conv_state + ple_conv + kv + idx + 32*MiB
assert round(fixed / MiB, 1) == 1442.9

# expert path is measured, not modelled (csrc/avx2_cold.c)
fixed_b = (dense + up(q4(P['shared'])) + up(q4(P['lm_head']))
           + 2 * gdn_state + 10 * 2048 * 1024 * 34 // 32)
base_ms = fixed_b / 100e9 * 1e3
print(f"dense {base_ms:.1f} + experts 35.0 + 0.6 = {base_ms + 35.6:.1f} ms"
      f" -> {1000 / (base_ms + 35.6):.0f} tok/s")
```
