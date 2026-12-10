# GGUF Phase 1 — zero-copy IQ3_XXS loader (design + verified layouts)

Branch `feature/gguf-iq3-xxs`. Phase 0 established the metadata and budgets (see
`docs/GGUF_PHASE0.md`). Phase 1 adds the reader, validates the fused-tensor row
orders that the remap depends on, and makes the Engram reader dual-format. The
`.q4e` engine, its 24-symbol `libcuda` surface, and all 126 pre-existing gates
stay byte-for-byte intact.

## 0. Scope guardrail (v1)

* **GPU core types (7):** `F32`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`.
* **CPU routed-expert types (6):** `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`,
  `IQ2_XXS`, `IQ1_M`.
* **No** IQ dequantisation on GPU and **no** GGUF VRAM expert pinning in v1.
* `blk.40.*` (MTP head, 30 tensors) is parsed but never validated or loaded.

## 1. Verified fused-tensor row orders

Confirmed against `build/ref/qwen4_modeling.py` / `qwen4_config.py` (fetched from
the checkpoint) and the RCO `ne0/ne1` orientation (`nn.Linear` weights are stored
ggml-style, `ne0 = in_features`, `ne1 = out_features`).

### HyperConnection — `Qwen4MoeTextGatedResidual`
GGUF carries **one fused** down+inject tensor per sub-layer:
`hc_{attn,ffn}_down_inject [8192, 260]` where the **column stack is**
`[256 low-rank down | 4 inject]` along `ne1` (0..255 = down, 256..259 = inject).
Forward: `mix = sigmoid(up(silu(down(norm(x)) / hc_count)))`,
`inject = 2 * sigmoid(inject(norm(x)) / hc_count))`.
`hc_*_up [256, 8192]`, `hc_*_norm [8192]`. The final mixer is *separate*:
`output_hc_down [8192, 256]`, `output_hc_up [256, 8192]`, `output_hc_norm [8192]`.

Our `.q4e` splits these into separate `hc_*_down[256,8192]` + `hc_*_inject[4,8192]`
tensors; the GGUF load path slices the fused `[8192,260]` into `[:, 0:256]` and
`[:, 256:260]` (transposed into our row layout) and leaves the final mixer as-is.

### Gated DeltaNet — `ssm_*`
`attn_qkv_gate [2048, 12288]` is the fused `in_proj_qkv` + `in_proj_z`, laid out
**`[Q(2048) | K(2048) | V(4096) | Z(4096)]`** (HF does `torch.split` on the
concatenated projection; the gate `Z` is the trailing 4096 rows). So the GGUF
tensor = `Q4_K` rows `0:8192` for `[Q|K|V]` and rows `8192:12288` for `Z`.
Other params: `ssm_a[32]`, `ssm_beta_alpha [2048, 64]` (`in_proj_beta` +
`in_proj_alpha` interleaved as HF's `[beta, alpha]`), `ssm_conv1d [4, 8192]`
(**not** transposed vs `.q4e`), `ssm_dt.bias[32]`, `ssm_norm[128]`,
`ssm_out [4096, 2048]`. Dims: `key_dim=2048` (16 K-heads × 128),
`value_dim=4096` (32 V-heads × 128), `group_count=16`.

### QSA attention
`attn_q [2048, 8192]` is the fused q+gate projection, stored **per-head
interleaved** exactly like the checkpoint: `torch.chunk(q_proj(...)
.view(..., head_dim*2), 2, dim=-1)` ⇒
`[h0_q(256), h0_gate(256), h1_q(256), h1_gate(256), …]`.
`attn_k/v [2048, 512]`, `attn_output [4096, 2048]`, `attn_{q,k}_norm[256]`,
and per QSA layer `indexer.q_proj [2048, 512]`, `indexer.k_proj [2048, 128]`
(+ `indexer.{q,k}_norm`). This matches our repacker's de-interleave, so the GGUF
path reuses the same slicing.

### PLE (Engram) small tensors (layer `blk.1`)
`ple_key [2048, 8192]`, `ple_value [2048, 2048]`, `ple_conv1d [4, 8192]`,
`ple_norm_{key,query,conv}[8192]`. The big n-gram table lives in the separate
`ngram-Q8_0.gguf` (one Q8_0 `per_layer_token_embd.weight [128, 160003584]`,
136 B/row, data at byte 192).

## 2. `src/gguf.v` — streaming GGUF v3 reader

* Opens with a plain (non-`O_DIRECT`) fd and reads the header in 1 MiB chunks, so
  a 15.5 GB file never gets fully loaded to parse its metadata.
* Parses the metadata KV table, keeping only the keys the engine needs:
  `general.architecture`, `general.alignment` (default **32**),
  `qwen4exp.rope.freq_base`, `tokenizer.ggml.eos_token_id`,
  `qwen4exp.block_count`, and the three PLE arrays
  (`qwen4exp.ple.{layer_multipliers,head_offsets,head_vocab_sizes}`).
* `header_end` is the end of the **tensor-info table** (not the KV section);
  `data_start = align_up(header_end, alignment)`. Verified: shard 1 →
  `data_start = 11,006,752`; ngram → `192`.
* Builds a tensor table `(name, dims[4], ggml_type, rel_offset, abs_offset,
  nbytes)` using the ggml block size/elements table (`ggml_block_bytes` /
  `ggml_block_elems`), and a `by_name` index.
* `gguf_validate_qwen4` walks layers 0..39 plus the global tensors checking
  names and dims, ignores `blk.40.*`, and cross-checks the PLE hash constants
  against `src/consts.v` (`gguf_ple_matches`).
* Zero-copy access: `gguf_mmap_tensor` maps host tensors (`token_embd` BF16, the
  120 routed `ffn_{gate,up,down}_exps`) read-only; `GgufTensorMap` stores the
  raw mmap base separately so `munmap` unmaps the correct address.
  `gguf_stream_to_device` streams GPU tensors through a pinned staging buffer in
  chunks, calling `POSIX_FADV_DONTNEED` after each so Linux never double-caches
  the file.
* CLI: `--gguf-check <f> [--validate]` prints the header summary, type histogram,
  routed-expert byte count, and the PLE cross-check result.

## 3. Dual-format Engram reader (`src/engram_io.v`)

`engram_io_open` peeks the GGUF header via `gguf_open`:

| file | row bytes | data_start | unpack |
|---|---|---|---|
| `qwen4_engram.bin` (`.q4e`) | 72 (Q4_0) | 0 | 4 × (fp16 d + 16 nibble bytes) |
| `…-ngram-Q8_0.gguf` | 136 (Q8_0) | 192 | 4 × (fp16 d + 32 i8) |

`EngramIo` gains `row_bytes`, `data_start`, `q8_0`; all row addressing goes
through `engram_row_span_fmt(row, bpr, data_start)` (the legacy
`engram_row_span(row)` is a `72 B / offset 0` wrapper, preserving `.q4e`
behaviour exactly). `gather_q8_1` branches on `q8_0` to unpack Q8_0 blocks but
emits the identical `int8 q8[2048] | f32 d8[64] | f32 s8[64]` packet. Both row
sizes fit inside the 8 KiB `O_DIRECT` + `io_uring` slot, and `lba` is rounded to
a page boundary so `O_DIRECT` alignment holds even with `data_start = 192`.

CLI `--gguf-engram-test <f> [--dump <bin>]` opens the Q8_0 file, gathers one
token's 16 rows, checks the `s8 = d8·sum` invariant, dumps the 2,560 B packet,
and asserts the 10,000-lookup page-cache/RSS delta stays under 8 MiB.

## 4. `GgufModel` dispatch table (implemented — `src/gguf_model.v`)

Per tensor the forward pass needs `(device_ptr, n_in, n_out, ggml_type)` so a
single launcher can pick the right GEMV kernel and byte stride:

```
GpuTensor { name, d_ptr: u64, n_in: int, n_out: int, gtype: GgmlType, nbytes: u64 }
GgufModel {
    slab: u64                       // one cuMemAlloc of plan.total_bytes
    plan: ArenaPlan                 // weights + KV/indexer ladder + state + scratch
    tensors: []GpuTensor            // streamed GPU weights (7 core types)
    embed: GgufTensorMap            // host BF16 token_embd (mmap, zero-copy)
    routed: []GgufTensorMap         // host routed experts (mmap)
}
```

* `gguf_gemv(drv, kt, t, x_f32, x_q8, d8, s8, y, stream)` dispatches across the 7
  GPU types (Q6_K uses 56 rows/block, the rest 32).
* `gguf_model_open` sizes the Arena-v2 slab from the parsed header
  (`gguf_plan_arena`): weights + `kv_size/idx_k_size` at the largest context in
  `[32768,16384,8192,4096]` that fits with 64 MiB headroom, degrading cleanly.
  GPU tensors stream in with `POSIX_FADV_DONTNEED`; `token_embd` + routed experts
  are mmap'd; `blk.40.*` is skipped. `embed_row` does the BF16→F32 row lookup.
* `--gguf-load <f> [--dump-dir <d>]` loads a file and (optionally) dumps each
  tensor's activation + GEMV output for parity against `gguf.quants.dequantize`.

Arena v2 budget on the GTX 1050 Ti is the Phase 0 estimate (weights ≈ 1825 MiB +
32k KV + state + 32 MiB scratch ≈ 2.3 GiB).

## 5. Tests (`tools/tests/test_gguf.py`)

* Hand-rolled GGUF v3 writer emits one tensor of every referenced ggml type,
  an MTP `blk.40.*`, a routed `_exps.` tensor, and the real PLE hash constants →
  `--gguf-check` reports the right counts, default alignment 32, routed bytes,
  and `consts_match=true`.
* Explicit `general.alignment=64` file → `data_start` is 64-aligned.
* PLE-mismatch file → `--validate` fails with the PLE cross-check message.
* Structurally valid header → `--validate` stops at the first missing map tensor
  (`output.weight`), proving `blk.40.*` is skipped.
* `gguf.GGUFWriter`-produced Q8_0 ngram table → `--gguf-engram-test` detects
  `Q8_0 row_bytes=136`, and the dumped Q8_1 packet matches an independent NumPy
  decode byte-for-byte (q8/d8/s8 exact).
* A plain `.q4e` blob is rejected by `--gguf-engram-test` (format detection).
