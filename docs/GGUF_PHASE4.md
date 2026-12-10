# GGUF Phase 4 — 40-layer forward pass: convention audit & plan

Branch `feature/gguf-iq3-xxs`. This is the Phase 4a **audit** (Step 1). It pins
every silent-divergence point against the real tensor table
(`build/ref/shard1.json.tensors`) and `build/ref/qwen4_modeling.py`, before any
forward-pass code is written. `.q4e` paths and the 24-symbol libcuda surface are
untouched; no artifacts are deleted or downloaded.

## 1. RMSNorm `+1.0` folding — EMPIRICALLY PROBED (HTTP Range, real GGUF floats)

Probed via `data_start=11,006,752` + `shard1.json.tensors` offsets (tiny Range
GETs). The GGUF floats do **not** always match `qwen4_modeling.py` — the
converter pre-transforms values.

| tensor | min | mean | max | evidence | use |
|---|---|---|---|---|---|
| `blk.0.ssm_a` | −237.2 | −26.4 | −0.005 | **all < 0** | already **`-exp(A_log)`** |
| `blk.0.hc_attn_norm` | **−0.59** | 0.91 | 2.32 | has negatives | **folded w (1+w_hf<0)** |
| `blk.0.hc_ffn_norm` | **−0.26** | 0.28 | 0.71 | has negatives | **folded w (1+w_hf<0)** |
| `blk.0.ssm_norm` | 0.86 | 0.95 | 1.04 | init-1 gated | **raw w (no +1)** |
| `blk.3.attn_q_norm` | **+0.85** | 1.30 | 1.73 | min>0, ≈1 | **folded w** |
| `blk.3.attn_k_norm` | **+0.18** | 1.29 | 3.02 | min>0, ≈1 | **folded w** |
| `blk.3.indexer.q_norm` | **+0.28** | 1.14 | 1.46 | min>0, ≈1 | **folded w** |
| `blk.3.indexer.k_norm` | **+0.04** | 1.12 | 1.53 | min>0, ≈1 | **folded w** |
| `blk.1.ple_norm_key` | **+0.97** | 1.06 | 2.09 | min>0, ≈1 | **folded w** |
| `blk.1.ple_norm_query` | **+0.97** | 1.06 | 2.09 | min>0, ≈1 | **folded w** |
| `output_hc_norm` | +1.83 | 4.33 | 6.28 | folded | **folded w (~3.33+1)** |
| `blk.0.ssm_conv1d` | −0.069 | 0.003 | 0.144 | [conv_dim][k] | k4 depthwise, no bias |

**Conclusion (confirmed against upstream `conversion/qwen4exp.py` + `src/models/qwen4exp.cpp`):**
**EVERY GGUF norm is stored as the already-folded `w` and must be applied
directly with NO runtime `+1`.** The converter adds `+1` to the zero-centered
norms (`hc_attn_norm`, `hc_ffn_norm`, `output_hc_norm`, `attn_{q,k}_norm`) via
the inherited `Qwen3NextModel` rule, and explicitly to
`.ple.norm_{key,query,conv}` and `.indexer.{q,k}_layernorm`; `build_hc_mix` in
`qwen4exp.cpp` runs `ggml_mul(ggml_rms_norm(x), w_norm)` with zero runtime `+1`.
The negative `hc_*_norm` values (min −0.59/−0.26) are just trained channels with
`1 + w_hf < 0`; `output_hc_norm` mean 4.33 ≈ `3.33 + 1` (normal for the final
pre-`lm_head` norm). `ssm_norm` is the init-1 `RMSNormGated` weight, also used
directly. So the GGUF rule is uniformly **`out = rms(x) * w`** for all norms.

**Local cross-check (mean):** `qwen4_core.q4e` `blk0.hc_attn_norm` has
mean ≈ −0.060 (raw `w_hf`); GGUF probe mean ≈ +0.909 → Δ ≈ 0.97 ≈ 1.0,
consistent with GGUF = `1 + w_hf` and `.q4e` = raw `w_hf`. (Extreme values at a
naive dense offset didn't line up, so only the mean statistic is used here; the
upstream converter is authoritative for the rule.)

(The `.q4e` path is different: it stores raw `w_hf` and applies `1+w`; only the
GGUF loader uses the folded weights directly.)

Note: there is **no separate `output_norm`** — the final pre-head norm is
`output_hc_norm` inside the final HC mixer; `output.weight` (Q6_K) follows
directly.

## 1b. GDN (corrected)

- **`ssm_a` is stored as `-exp(A_log)` (verified all-negative).** The kernel must
  compute `g = ssm_a * softplus(a + dt_bias)` — i.e. use `ssm_a` directly and
  **not** apply `-exp` again. (The `.q4e` path stores raw `A_log`; only the GGUF
  path skips the exp.)
- `ssm_dt.bias` is `dt_bias` added to `a` inside softplus (init 1).
- `ssm_conv1d [conv_dim=8192][k=4]` depthwise, **no bias**, + SiLU, applied to
  `[Q|K|V]` only; `attn_qkv_gate = [Q(2048)|K(2048)|V(4096)|Z(4096)]` (Z trailing,
  not convolved). `beta = sigmoid(b)`.
- Output `RMSNormGated`: `w * rms(o) * sigmoid(z)` (raw `w`, no +1; the
  qwen4exp gate is **sigmoid**, not silu — see `qwen4exp.cpp build_norm_gated`).
- **`ssm_beta_alpha.weight [2048, 64]` is fused, not separate `ssm_alpha`/`ssm_beta`.**
  It is `[beta(32) | alpha(32)]` along the output dim (verified against
  `qwen4exp.cpp build_layer_attn_linear`, which views `beta` at row 0 and
  `alpha` at row `num_v_heads`). `ssm_a` is used directly.
- **V-head reorder (`_LinearAttentionVReorderBase`):** the converter reorders
  GDN V-heads from HF grouped `(HK, HV/HK)` to ggml tiled `(HV/HK, HK)` across
  `attn_qkv_gate` (V & Z rows), `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt`,
  `ssm_conv1d` (V channels), and `ssm_out` (columns). So a GGUF V-head `hv`
  pairs with K-head **`hv % 16`** (not `hv / 2`). Verify locally against
  `qwen4_core.q4e` `blk.0.ssm_a` head 1 vs head 16 in 4a-3.

## 1d. Norm convention divergence — resolved by boot-time unfold (4a-2)

Our existing norm kernels are `.q4e`-convention and apply `(1.0f + w)`:
- `qwen4_rmsnorm_f32` and `qwen4_rmsnorm_grouped_f32` (`csrc/aux_sm61.cu`)
  compute `y = x*rms_scale*(1.0f + w)`.
- `qwen4_head_norm_rope_f32` likewise applies `(1+w)`.

GGUF weights are **already folded** (`w` = `1 + w_hf`), so reusing these kernels
would add `+1` a second time and corrupt every norm. **Resolution: unfold at load
(no new norm kernels).** During `gguf_model_open`'s streaming loop, every folded
1D F32 norm (`hc_{attn,ffn}_norm`, `output_hc_norm`, `attn_{q,k}_norm`,
`indexer.{q,k}_norm`, `ple_norm_{key,query,conv}`; **not** `ssm_norm`) is read
into pinned staging and has `1.0f` subtracted before `cuMemcpyHtoD`. The existing
`(1+w)` kernels then reconstruct the exact GGUF `w`. `ssm_a` (stored
`-exp(A_log)`, all-negative) is transformed to `A_log = logf(-ssm_a)` on the same
path, so `qwen4_gdn_gates`'s `-exp(a_log)` works verbatim in 4a-3. Error is
`~1e-7` (`cos = 1.0000000`). The cubin is untouched; `.q4e` keeps `(1+w)`.

Two small elementwise post-ops were added (`qwen4_silu_scale`,
`qwen4_sigmoid_scale`) so the fused GGUF `hc_*_down_inject` (`[256 down | 4
inject]`) can reuse `gguf_gemv` instead of the Q4_0-specific `qwen4_hc_down/up`.


| tensor(s) | class | forward | apply |
|---|---|---|---|
| `attn_{q,k}_norm`, `ssm_norm`? | — | — | see gated row |
| `hc_{attn,ffn}_norm`, `output_hc_norm` | `Qwen4MoeTextRMSNorm` | `out * (1.0 + w)` | **1 + w** |
| `indexer.{q,k}_norm`, `ple_{key,query,conv}_norm` | `Qwen4MoeTextRMSNorm` | `out * (1.0 + w)` | **1 + w** |
| `ssm_norm` (GDN output) | `Qwen4MoeTextRMSNormGated` | `w * rms(o) * silu(gate)` | **raw w (no +1)**, weight init 1 |

All are stored **raw** in GGUF (F32, type 0); the `+1` is applied at runtime.
`eps = 1e-6`. HC norms use `group_size = hidden_size (2048)` → **grouped**
RMSNorm over `hc_count*hidden = 8192` (4 independent 2048 groups) — use
`qwen4_rmsnorm_grouped_f32`. Everything else is a plain per-vector RMSNorm.
Our existing QSA/`head_norm_rope_f32` already applies `(1+w)`; `gdn_step` applies
raw `norm_w * rms(o) * sigmoid(z)` — both match.

## 2. Gated DeltaNet (`blk.*` where `l%4 != 3`)

From `Qwen4MoeTextGatedDeltaNet.forward`:
- `in_proj_qkv(hidden) -> [Q(2048) | K(2048) | V(4096)]` (conv_dim 8192);
  `in_proj_z -> Z(4096)`; `in_proj_b/a -> 32`. GGUF `attn_qkv_gate [2048,12288]`
  is the fused `[Q|K|V|Z]` — conv applies to the first 8192, **Z is the trailing
  4096 and is not convolved**.
- `conv1d` weight shape `[conv_dim, 1, k=4]` (depthwise, groups=conv_dim);
  GGUF `ssm_conv1d.weight [4, 8192]` ⇒ stored `[conv_dim][k]` with k contiguous
  (matches our `qwen4_conv_step` `[nch][k]`). `ssm_conv1d` has **no bias**
  (`bias=False`), then SiLU (`activation`).
- `beta = sigmoid(b)`; `g = -exp(A_log) * softplus(a + dt_bias)`.
  **`ssm_a` stores raw `A_log`** (not pre-transformed). `ssm_dt.bias` is the
  `dt_bias` added to `a` **inside** softplus (init ones).
- Output: `RMSNormGated(head_v_dim=128)`: `w * rms(o) * silu(z)` (raw w, +no 1),
  then `ssm_out(4096x2048)`.
- `q/sqrt(128)` post-L2 scaling; QK→V heads via `repeat_interleave(2)` — already
  in `qwen4_gdn_step`.

## 3. HyperConnection (`Qwen4MoeTextGatedResidual`)

- `hc_norm` = grouped RMSNorm (4x2048), `(1+w)`.
- `down = input_mix_weight_down(normed)` → `[hc_lowrank=256]`;
  `mix = sigmoid(input_mix_weight_up(silu(down / hc_count)))` → `[4*2048]`.
- `mixed_input = mean_{streams}(mix * normed)` (`.mean(dim=-2)` over 4 streams).
- `injection_weights = 2 * sigmoid(block_inject_weight(normed) / hc_count)` →
  `[4]`.
- **Fused GGUF tensor:** `hc_{attn,ffn}_down_inject.weight [8192, 260]` is the
  column stack `[256 down | 4 inject]` along `ne1` (`nn.Linear(8192, 260)`).
  `gguf_gemv` on all 8192 inputs must produce **all 260 outputs**; then
  `[0:256]` is the low-rank `down` (÷4 → SiLU → `hc_up` → sigmoid = mix) and
  `[256:260]` is the inject logits (÷4 → 2·sigmoid). `hc_*_up [256,8192]`.
- Final mixer is **separate** `output_hc_down [8192,256]`/`output_hc_up
  [256,8192]`/`output_hc_norm [8192]` (BF16 down/up, F32 norm).

## 4. QSA / indexer / router

- `attn_q [2048,8192]` fused per-head `[h0_q(256), h0_gate(256), …]` →
  `qwen4_qsa_deinterleave_qg` → contiguous `q[4096]` + `gate[4096]`.
  `attn_k/v [2048,512]` (BF16, 2 KV heads × 256), `attn_output [4096,2048]`
  (IQ4_XS/Q4_K/Q5_K/Q6_K per layer), `attn_{q,k}_norm [256]` (folded).
- Indexer tensors in GGUF are the **split** form: `indexer.q_proj [2048,512]`
  (4 heads × 128), `indexer.k_proj [2048,128]`, `indexer.q_norm [128]`,
  `indexer.k_norm [128]` (both folded). **There is no `indexer.w` tensor** —
  `build_qsa_sel` uses the constant head weight `1/sqrt(128)`, which
  `qwen4_qsa_index` already folds in (`tot * rsqrtf(128)`).
- **RoPE** is HF rotate_half over the first **64** dims of every head, including
  the 128-dim indexer heads (rot = 0.25·256 = 64). `theta` comes from
  `qwen4exp.rope.freq_base`. The `.q4e` `qwen4_head_norm_rope_f32` / indexer
  kernels reproduce this verbatim, so no weight permutation is needed.
- Compression = mean-pool → `k_norm` → grouped RoPE at the group start; scores
  `sum_h relu(q_h·k_g) / sqrt(128)`; top-`budget=2048` groups — already in
  `qwen4_qsa_index`/`indexer_append`. Below the budget all groups are active and
  the ≤3 incomplete trailing tokens are attended as a tail.
- Router: GGUF `ffn_gate_inp [2048,256]` is **F32**. `gguf_gemv_f32` yields 256
  logits; `router_top8` does softmax-over-256 → top-8 → renormalize
  (`norm_topk_prob`), matching `Qwen4MoeTextSparseMoeBlock` exactly.

## 4b. PLE / Engram (Layer 1) — audited

- `blk.1.ple_key.weight [2048,8192]` and `ple_value.weight [2048,2048]` are
  **BF16**; `ple_norm_{key,query,conv}.weight [8192]` are F32 and folded (covered
  by the boot unfold); `ple_conv1d.weight [4,8192]` is **BF16** depthwise conv,
  k=4, dilation 3, no bias. There is **no separate PLE output/gate tensor** — the
  gate is derived from `key·query`.
- Forward: 16 gathered n-gram rows (8 bigram + 8 trigram, 128 dims each ⟶ a
  2048-vector) feed `ple_key`/`ple_value`; `key` is grouped-RMSNormed, the query
  is grouped-RMSNormed from the current `H[4,2048]`; `gate = signed_sqrt(|key·query|
  / sqrt(2048))`; `gated = sigmoid(gate)·value`; then grouped-RMSNorm(`ple_norm_conv`)
  → dilated depthwise conv (cache 9/channel) + SiLU; the result is added to all
  four HC streams. `qwen4_ple_gate` / `qwen4_ple_conv` match this exactly.
- Hashing: the engine uses the GGUF `qwen4exp.ple.{layer_multipliers,head_offsets,
  head_vocab_sizes}` metadata (constants are the fallback, and match the real
  file) and restarts a segment when `t1` is the EOS/pad token.
- Engram storage: `engram_io.gather_q8_1` handles both the Q4_0 `.bin` (72 B/row)
  and the Q8_0 `ngram-Q8_0.gguf` (136 B/row, data_start 192). The GGUF path
  dequantises the Q8_1 packet to f32 for the BF16 projections; no Engram file
  is a clean no-op.

## 4c. MoE — audited

- Per layer: `ffn_gate_inp.weight [2048,256]` **F32** and
  `ffn_gate_inp_shexp.weight [2048]` **F32**; shared expert
  `ffn_{gate,up}_shexp [2048,512]` and `ffn_down_shexp [512,2048]` at Q8_0 or
  Q4_K; routed `ffn_{gate,up}_exps [2048,512,256]` and
  `ffn_down_exps [512,2048,256]` at Q4_K / IQ2_XXS / IQ2_XS / IQ3_XXS / IQ3_S /
  IQ2_S (gate/up also IQ1_M).
- `qwen4_router_top8` takes 256 FP32 logits directly (softmax-over-top8 with the
  denominator canceling equals softmax-over-256 → top-8 → renormalise). The
  packet's Q8_1 activation is pre-filled by `qwen4_quant_q8_1` into
  `pkt.x_q8 / pkt.d8 / pkt.s8` (same offsets), so the F32 router GEMV and the
  split IQ path agree on the activation.
- `qwen4_shared_expert_gate` is Q4_0-SoA specific; GGUF's gate weight is F32, so
  a new `qwen4_shared_expert_gate_f32(w, x, y, n)` does `y *= sigmoid(w·x)`
  (matching `ggml_mul(ffn_shexp, sigmoid(build_lora_mm(gate_inp_shexp, cur)))`).
- Routed experts run through `avx2_moe_layer_gguf(pool, pkt, gate,gt, up,ut,
  down,dt, y)` over the host mmaps; each projection carries its own ggml_type.

## 5. Remaining tensor map facts (from the table)

- All norm weights, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, `ffn_gate_inp`,
  `ffn_gate_inp_shexp`, indexer norms = F32. `hc_*_down_inject`/`up` mixed
  Q4_K/Q8_0; `output_hc_down/up` BF16.
- Routed experts are **split**: `ffn_gate_exps`/`ffn_up_exps` `[2048,512,256]`,
  `ffn_down_exps` `[512,2048,256]`, per-layer `ggml_type` (IQ*). Handled by
  `avx2_moe_layer_gguf(pool, pkt, gate,gt, up,ut, down,dt, y)`.
- `blk.40.*` (MTP) skipped.

## 6. Implementation plan (`src/gguf_model.v`)

`gguf_forward_token(tok)` reusing `.q4e` stateful kernels:
1. `embed_row` (BF16) → H[4,2048] broadcast.
2. Layer 0 runs; Layer-1 PLE prefetched via `engram_io` (dual Q4_0/Q8_0),
   injected at `l==1`: `gguf_gemv(ple_key/value)` → `ple_gate`+`ple_conv`.
3. Per layer: HC pre (`down_inject` slice → SiLU → `up` → `hc_reduce`; inject
   slice → `hc_post`) → 30 GDN (`attn_qkv_gate` → `conv_step`/`gdn_gates`/
   `gdn_step` → `ssm_out`) or 10 QSA (`attn_q` → deinterleave → head_norm_rope /
   append_kv / index / attend / reduce_gate → `attn_output`) → HC post → MoE
   (F32 router → top8 → GPU shared expert ∥ `avx2_moe_layer_gguf`) → residual.
4. Final HC mixer → `output_norm` → `quant_q8_1` → `gguf_gemv(output.weight)`
   (Q6_K) → argmax/sampler.
CLI: `--gguf-gen`, `--gguf-serve`, `--gguf-profile`; VmSwap from
`/proc/self/status`.

## 7. Status

Phase 4a **Step 1 (this audit) is complete and committed.**

**4a-2 (HC pre/post + BF16 embed + final HC + Q6_K head) is implemented:**
- Boot-time norm unfold + `ssm_a` re-log in `gguf_model_open` (section 1d).
- `src/gguf_model.v`: `GgufScratch`, `embed_row_broadcast` (repeat, not tile),
  `gguf_hc_pre`, `gguf_hc_post`, `gguf_hc_final`, `gguf_head`, plus the
  `--gguf-hc <file.gguf> <token> <out_dir>` diagnostic.
- Fused `hc_*_down_inject` is projected once to 260 rows; `[0:256]` gets
  `silu(·/4)`, `[256:260]` gets `2*sigmoid(·/4)` — matching
  `Qwen4MoeTextGatedResidual.forward`.
- Gate: `tools/tests/test_gguf.py::test_gguf_hc_head_forward` builds a synthetic
  GGUF (BF16 embed, folded F32 norms, Q8_0 down_inject/up, BF16 final down/up,
  Q6_K head) and verifies `hc_out` and `logits` against an independent NumPy
  replay (`cos = 1.0000000`), plus bit-identical repeat-run determinism.

The remaining 4a increments (GDN-only → QSA-only → PLE → MoE → full 40-layer)
still build incrementally with per-stage parity. No artifacts were deleted or
downloaded.

**4a-3 (GDN) is implemented:**
- `src/gguf_model.v`: `GgufGdn`, `gguf_gdn_reset`, `gguf_gdn_step`, and the
  `--gguf-gdn <file.gguf> <t0,t1,...> <out_dir>` diagnostic. Projects
  `attn_qkv_gate` to `[Q|K|V|Z]`, splits the fused `ssm_beta_alpha` into
  `beta=[0:32]` / `alpha=[32:64]`, runs the depthwise conv+SiLU on `[Q|K|V]`,
  L2-norms q/k, gates, steps the recurrent state, and projects `ssm_out`.
- `csrc/gdn_sm61.cu`: `qwen4_gdn_step` body factored into a `__device__` helper;
  new `qwen4_gdn_step_tiled` pairs V-head `hv` with K-head `hv & 15` (GGUF
  `_LinearAttentionVReorderBase` tiled `(2,16)` order). `gpu_parity gdn` asserts
  the tiled ref matches (`cos=1.0`) while the grouped `hv>>1` ref differs.
- Gate: `test_gguf_gdn_forward` runs 5 consecutive tokens from a zero state with
  a non-zero conv ring and recurrent state, matching an independent NumPy replay
  step-by-step (`min cos = 0.999999`) and asserting the grouped V-order does not
  match. Caught a host-staging reuse race: overwriting the pinned embed row while
  its async HtoD was in flight — fixed with one pinned row per token.

**4a-4 (QSA) is implemented:**
- `src/gguf_model.v`: `GgufQsa`, `gguf_qsa_reset` (zeroes KV + indexer-K +
  rolling pool), `gguf_qsa_step`, and `--gguf-qsa`. Chain: `attn_q` →
  `deinterleave_qg` → `attn_k`/`attn_v` → `head_norm_rope` → host Q8_0 KV
  append → `indexer.q_proj`/`k_proj` → indexer norm/RoPE/append/score →
  `qsa_attend_q8` + `qsa_reduce_gate` → `attn_output`.
- Gate: `test_gguf_qsa_forward` runs 8 consecutive tokens (two completed indexer
  groups) with interleaved `attn_q`, asymmetric heads, non-zero RoPE positions,
  Q8_0 KV, 16:2 GQA, and sigmoid output gating; matches an independent NumPy
  replay (`cos = 1.000000` every step, indexer cache and scores `cos = 1.0`),
  asserts a concatenated `[Q|Gate]` reference fails (proving deinterleave), and
  checks bit-identical replay.

**4a-5 (PLE) is implemented:**
- `src/gguf_model.v`: `GgufPle`, `reset` (token ring + conv state), `submit`
  (pre-Layer 0 n-gram row submission), `inject` (Layer 1), and `--gguf-ple`.
  Dual-format `engram_io` (Q4_0 `.bin` or Q8_0 `.gguf`), hashing from GGUF PLE
  metadata with an EOS segment reset, `ple_conv1d` BF16→f32 at setup, and the
  existing `ple_gate`/`ple_conv` kernels. No Engram file is a clean no-op.
- Gate: `test_gguf_ple_forward` runs 7 tokens (with EOS resets) over **both** a
  synthetic Q4_0 `.bin` and a synthetic Q8_0 `.gguf`, matching an independent
  NumPy replay (`cos ≈ 0.99999` for Q4_0, `1.000000` for Q8_0) and verifying the
  no-Engram path leaves `H` unchanged. Caught the same async staging-reuse race
  (reused `h_x` while its HtoD was in flight), fixed with a stream drain.

**4a-6 (MoE) is implemented:**
- `src/gguf_model.v`: `GgufMoe`, `gguf_moe_step`, `--gguf-moe`, plus routed-mmap
  name/type lookup (`routed_ptr` / `routed_gtype`). The F32 router → packet Q8_1
  → `router_top8`, then the GPU shared expert (Q8_0/Q4_K + `swiglu_f32` +
  `shared_expert_gate_f32`) overlaps the 6-thread `avx2_moe_layer_gguf` over the
  routed `_exps.` mmaps; 8 KiB `y` HtoD + residual add.
- Gate: `test_gguf_moe_forward` runs 5 tokens with mixed `gate=IQ2_S` /
  `up=IQ3_XXS` / `down=IQ3_S` and a second `gate=IQ1_M` / `up=IQ2_S` /
  `down=IQ3_S` case against a NumPy replay (`cos = 1.000000` every step),
  asserts top-8 ids/weights match the packet, that 1-thread and 6-thread pools
  are bit-identical, and that repeats are deterministic. (The synthetic model
  uses 8 routed experts so the router's top-8 stays in range; the kernels are
  expert-count agnostic and the real file has 256.)

**4a-7 (full 40-layer composition + CLI/serve) is implemented:**
- `src/gguf_model.v`: `GgufProf`, `GgufLayer`, `GgufRuntime`, and `forward_token`.
  `gguf_runtime_open` binds every per-layer tensor (auto-detecting GDN vs QSA by
  the presence of `attn_qkv_gate`), allocates per-layer GDN state / conv rings and
  QSA KV+cache slices, and seeds the sampler. `reset` zeroes all 30 GDN states,
  10 QSA caches, and the PLE token ring/conv state; `forward_token` runs with zero
  hot-path heap allocations:
  1. `ple.submit` → BF16 `embed_row_broadcast` into the 4 HC streams.
  2. Per layer: PLE inject at `l==1`, `hc_pre(attn)` → GDN/QSA → `hc_post`,
     `hc_pre(ffn)` → MoE → `hc_post`.
  3. Final HC → `output_norm`/`output_hc_*` → `quant_q8_1` → Q6_K `output.weight`
     → greedy argmax or temperature sampler; `VmSwap` read from `/proc/self/status`.
- CLI: `--gguf-logits` (dumps per-step logits twice — pass 0 then reset + replay),
  `--gguf-gen`, `--gguf-profile` (hc/gdn/qsa/ple/moe_cpu/moe_gpu/head ms/token),
  and `--gguf-serve` (the same `READY`/`GEN`/`RESET`/`TOK`/`DONE` line protocol as
  `--serve`, so `tools/chat.py` drives it unchanged).
- Gate: `test_gguf_full_forward` builds a 3-layer synthetic model (l0 GDN,
  l1 GDN+PLE, l2 QSA) with fused `hc_*_down_inject`, mixed `IQ2_XXS`/`IQ2_S`
  routed experts, BF16 `token_embd`, Q6_K `output.weight`, and a skipped
  `blk.40.*`, then runs 5 autoregressive tokens (with an EOS segment reset) over
  **both** a Q4_0 `.bin` and a Q8_0 `.gguf` Engram plus the no-Engram path. Every
  step's logits match the independent NumPy full-stack replay (`cos >= 0.9999`
  with margin) and the reset+replay is bit-identical. `test_gguf_cli_smoke`
  checks `--gguf-gen` determinism and the `--gguf-serve` protocol.
- Two reference-parity findings baked into the synthetic model: (1) the router
  uses an all-zero `ffn_gate_inp`, so `router_top8` deterministically picks
  experts 0..7 by its lowest-id tie-break regardless of the activation; (2) the
  synthetic quant scales are exact powers of two, so the f32 kernel dequant and
  the NumPy reference agree bit-for-bit (the residual error is only the intrinsic
  f64-reference vs f32-pipeline rounding through quantization boundaries).
- Verification on the clean `7808213` worktree: `test_gguf.py` 16/16, `make gate0`
  157 passed, `make driver` G1.1 clean, `./build/gpu_parity all` PASS, and the
  `.q4e` `make determinism` bit-identical. No artifacts were deleted or
  downloaded; `.q4e` decode/prefill and the 24-symbol `libcuda` surface are
  untouched.
