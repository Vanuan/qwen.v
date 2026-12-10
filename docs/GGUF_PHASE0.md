# GGUF Phase 0 — metadata & feasibility audit

Target: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, RCO mixed types), loaded
**zero-copy** (no `.q4e` repack). Audit only — no `src/` changes, no multi-GB downloads.

## 1. Disk budget
- `/home` (`/dev/nvme0n1p9`, 691 G): **9.7 GB free** (646 G used, 99%).
- Existing `/home/john/qwen4` footprint: **26 GB** (`.q4e` core 15.45 GB + engram 11.52 GB).
- Artifacts needed to actually run this GGUF:
  | file | size |
  |---|---|
  | `…-00001-of-00002.gguf` (whole model) | 15,537,914,144 B (15.54 GB) |
  | `…-00002-of-00002.gguf` | 15 B (empty) |
  | `ngram/…-ngram-Q8_0.gguf` | 21,760,487,616 B (21.76 GB) |
  | **total** | **~37.30 GB** |
- **Conclusion:** does not fit beside the 26 GB we already have on `/home`; a working
  copy needs an external/second NVMe (~37 GB) or freeing the `.q4e` artifacts.
  Note the GGUF ngram table is **Q8_0 (136 B/row)** = 21.76 GB vs our Q4_0 engram
  (72 B/row) 11.52 GB — ~2× larger.

## 2. RCO allocation manifest (`docs/gguf/rco-allocation.txt`, 30,231 B)
`<tensor name>: <ggml_type>`; source marks 911 entries, GGUF v3, 68 KVs, bpw 3.249.

| tier | tensors | size |
|---|---|---|
| GPU dense/attn/GDN/QSA/HC/shared/router (`blk.0..39` minus routed) | 756 | 1419.5 MiB |
| GPU `output.weight` (lm_head) | 1 | 397.9 MiB |
| GPU final-HC (`output_hc_down/up/norm`) | 3 | 8.0 MiB |
| CPU routed experts (`ffn_{gate,up,down}_exps`, `blk.0..39`) | 120 | 12.109 GB |
| Host `token_embd.weight` (BF16) | 1 | 970.0 MiB |
| Skipped MTP head (`blk.40.*`) | 30 | 464.2 MiB |
| **total** | **911** | **15.527 GB** |

## 3. GGUF v3 header probe (HTTP Range, ~10.6 MB of header+tokenizer only)

### Shard 1 (all 911 tensor infos live here)
- magic `GGUF`, **version 3**, `n_tensors=911`, `n_kv=68`, `block_count=41` (40 + MTP).
- **`general.alignment` absent → default 32.** `header_end=11,006,722`,
  **`data_start = align32 = 11,006,752`** (verified: last tensor `blk.40.nextn.hnorm`
  F32[8192]=32,768 B lands exactly at EOF). `x-linked-size = 15,537,914,144`.
- Tensor `offset` is relative to `data_start`, in listed (increasing) order.

### `ngram/…-ngram-Q8_0.gguf`
- version 3, **`n_tensors=1`**, 3 KVs (`split.*` only).
- Tensor **`per_layer_token_embd.weight`, type Q8_0, ne0=128, ne1=160003584** — one
  **contiguous** `[160003584, 128]` table, 4 Q8_0 blocks/row = **136 B/row**.
- `alignment` absent → 32; `data_start = align32(173) = 192` (confirmed: file
  21,760,487,616 − tensor 21,760,487,424 = 192). **Tensor data at byte offset 192.**

### Metadata (confirms every engine constant; all reusable/cross-checkable)
`qwen4exp.architecture=qwen4exp`, `embedding_length=2048`, `attention.head_count=16`,
`head_count_kv=2`, `rope.dimension_count=64`, `rope.dimension_sections=[11,11,10,0]`,
**`rope.freq_base=1e7`**, `rms_eps=1e-6`, `expert_count=256`, `expert_used_count=8`,
`expert_ff=512`, `ssm.group_count=16`, `hyper_connection.count=4`,
`hyper_connection.low_rank=256`, `indexer.head_count=4`, `indexer.key_length=128`,
`indexer.top_k=2048`, `ple.layers=[1]`, `ple.ngram_size=3`, `ple.heads_per_ngram=8`,
`ple.conv_kernel=4`, `ple.image_token_id=248056`,
**`tokenizer.ggml.eos_token_id=248046`**, `padding_token_id=248044`,
**`ple.eos_token_id=248044`**, `embedding_length_per_layer_input=128`.
PLE hash tables are present **and identical to `src/consts.v`**:
`layer_multipliers=[23703573157769,20109073645365,8052911324071]`,
`head_offsets=[0,10000019,…]`, `head_vocab_sizes=[10000019,…,10000339]`
(sum = 160,003,584 = `engram_rows`). `context_length=1,048,576`.

## 4. Minimal `ggml_type` set

**GPU core (7 types, 760 tensors, 1825.4 MiB):**
| type | tensors | MiB |
|---|---|---|
| Q8_0 | 280 | 470.2 |
| Q5_K | 37 | 374.0 |
| IQ4_XS | 20 | 195.5 |
| Q4_K | 14 (GPU dense; the other 17 are MTP, skipped) | 121.5 |
| BF16 | 73 (+2 final-HC) | 120.6 |
| F32 | 323 (+1 final-HC) | 86.7 |
| Q6_K | 9 (+1 lm_head) | 457.0 |

**CPU routed experts (6 types, 120 tensors, 12.109 GB):**
IQ3_S 66 → 7.09 GB · IQ2_S 22 → 1.76 GB · IQ3_XXS 10 → 0.96 GB ·
IQ2_XXS 11 → 0.71 GB · IQ2_XS 9 → 0.65 GB · IQ1_M 2 → 0.11 GB.

If routed experts are also **VRAM-pinned**, the GPU side additionally needs
IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S (→ 13 types total).

Effective bpw validated against ggml block sizes: IQ1_M 1.75, IQ2_XXS 2.0625,
IQ2_XS 2.3125, IQ2_S 2.5625, IQ3_XXS 3.0625, IQ3_S 3.4375, IQ4_XS 4.25,
Q4_K 4.5, Q5_K 5.5, Q6_K 6.5625, Q8_0 8.5, BF16 16, F32 32.

## 5. VRAM budget (GTX 1050 Ti, 4 GB; `--probe` free ≈ 3982 MiB post-context)
```
GPU weights (GGUF, mixed)           1825.4 MiB
32k Q8_0 KV @32k                     340.0
indexer K (FP32, 32k)                 40.0
GDN FP32 state                        60.0
GDN conv rings                         2.8
PLE conv state                         0.3
HC persistent state                    0.03
scratch slab                          32.0
------------------------------------------
used (weights + KV/state/scratch)    2300.5 MiB
remaining free ≈ 3982 − 2300.5       1681.5 MiB
→ pin budget @384 MiB headroom       1297.4 MiB  (~1150 experts, avg 1.13 MiB)
→ pin budget @64  MiB headroom       1617.4 MiB  (~1433 experts)
```
The GGUF dense is ~570 MiB larger than our `.q4e` dense (Q8_0/Q5_K/IQ4_XS vs Q4_0),
so less is left for pinning, but 32k KV still fits comfortably.

## 6. Layout differences vs the current `.q4e` assumptions (loader work items)
1. **Routed experts are split** `ffn_gate_exps` + `ffn_up_exps` (`[256,512,2048]`,
   ne0=d_model) and `ffn_down_exps` (`[256,2048,512]`), **not fused**, and the
   **ggml_type varies per layer** (IQ1_M…IQ3_S; down mostly IQ3_S). Our `.q4e` uses
   one uniform Q3_K expert stride (1,351,680 B); GGUF experts are variable size
   (avg ≈ 1.183 MB). Pinning/streaming must be per-layer, per-type.
2. **Router is F32** `ffn_gate_inp [256,2048]` (our engine permutes Q8_0); shared
   gate `ffn_gate_inp_shexp` F32[2048].
3. **HC down+inject fused**: `hc_{attn,ffn}_down_inject [260,8192]` (256 low-rank +
   4 inject) vs our separate `hc_*_down[256,8192]` + `hc_*_inject[4,8192]`.
   `hc_*_up [8192,256]`, `hc_*_norm[8192]`. Final mixer `output_hc_{down,up,norm}`
   separate (BF16/F32).
4. **GDN params are `ssm_*`**: `attn_qkv_gate [12288,2048]` (fused qkv+gate),
   `ssm_a[32]`, `ssm_beta_alpha[2048×64]`, `ssm_conv1d[4×8192]`, `ssm_dt.bias[32]`,
   `ssm_norm[128]`, `ssm_out[4096×2048]` — differs from our separate
   qkv/z/a/b/conv/dt/norm/out dense offsets.
5. **QSA `attn_q [8192,2048]` is the fused `[q|gate]`** as in HF (our repacker
   de-interleaves per head); `attn_k/attn_v[512,2048]`, `attn_output[2048,4096]`,
   `attn_{q,k}_norm[256]`, `indexer.{q,k}_proj` + `{q,k}_norm` per QSA layer.
6. **PLE small tensors in the main GGUF** (`ple_key[8192,2048]`, `ple_value[2048,2048]`,
   `ple_conv1d[4×8192]`, `ple_norm_*[8192]`, layer 1); the big n-gram table is the
   separate one-tensor Q8_0 GGUF.
7. `token_embd` BF16 [248320,2048] (970 MiB, host) vs our Q4_0 272.8 MiB;
   `output.weight` Q6_K 397.9 MiB vs Q4_0 272.8 MiB.
8. Quantized tensors all have `ne0 ∈ {512,2048,4096,8192}` (256-multiple → IQ/QK_K
   safe, Q8_0 32-multiple safe). Odd rows (`conv1d[4×…]`, `ssm_a[32]`, `hc_*_inject`
   ne1=260) are F32/BF16 only, so no block-alignment hazard.
9. `blk.40.*` MTP head (30 tensors, 464 MiB) is present and must be skipped.

## Artifacts
- Manifest: `docs/gguf/rco-allocation.txt`.
- Raw probe dumps (gitignored): `build/ref/shard1.json(+.tensors)`, `build/ref/ngram.json(+.tensors)`.
