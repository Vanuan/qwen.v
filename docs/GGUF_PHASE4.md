# GGUF Phase 4 — 40-layer forward pass: convention audit & plan

Branch `feature/gguf-iq3-xxs`. This is the Phase 4a **audit** (Step 1). It pins
every silent-divergence point against the real tensor table
(`build/ref/shard1.json.tensors`) and `build/ref/qwen4_modeling.py`, before any
forward-pass code is written. `.q4e` paths and the 24-symbol libcuda surface are
untouched; no artifacts are deleted or downloaded.

## 1. RMSNorm `+1.0` folding

Two norm classes exist and they diverge:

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
  `attn_k/v [2048,512]`, `attn_output [4096,2048]`, `attn_{q,k}_norm [256]`.
- Indexer tensor names in GGUF are the **split** form (the checkpoint's
  `index_qk_proj` is converted): `indexer.q_proj [2048,512]`,
  `indexer.k_proj [2048,128]`, `indexer.q_norm [128]`, `indexer.k_norm [128]`
  (all `(1+w)`). Compression = mean-pool → `k_norm` → grouped RoPE; scores
  `relu().sum / sqrt(128)`; top-`budget=2048` groups — already in
  `qwen4_qsa_index`/`indexer_append`.
- Router: GGUF `ffn_gate_inp [2048,256]` is **F32**. `gguf_gemv_f32` yields 256
  logits; `router_top8` does softmax-over-256 → top-8 → renormalize
  (`norm_topk_prob`), matching `Qwen4MoeTextSparseMoeBlock` exactly.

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

Phase 4a **Step 1 (this audit) is complete and committed.** The forward-pass
code (Step 2) and the synthetic NumPy end-to-end parity gate (Step 3) are the
next increment: they are a multi-stage wiring effort across all five layer
types and must be built incrementally (GDN-only → QSA-only → PLE → MoE → full)
with per-stage parity before the full 40-layer gate, rather than one large
unverified commit. No artifacts were deleted or downloaded.
