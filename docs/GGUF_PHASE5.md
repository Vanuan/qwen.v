# Phase 5a — GGUF GPU bandwidth & small-dimension pass

Scope: the GGUF `sm_61` GEMV kernels in `csrc/gguf_sm61.cu`. `.q4e` decode/prefill
and the 24-symbol `libcuda` surface are untouched.

## Tooling: `--gguf-bench`

`qwen4_gp107 --gguf-bench <model.gguf> [iters]` opens the real shard, groups every
GPU tensor by `(ggml_type, n_in, n_out)`, times one representative with `iters`
back-to-back launches on one stream, and reports GB/s plus a weight-weighted
`ms/token`. This is the diagnostic that drives the optimizations below.

## Real `IQ3_XXS` shard — isolated GEMV bandwidth

Measured on the GTX 1050 Ti (GDDR5). `ms/tok` is the per-token cost of that
signature; the TOTAL is the per-token GPU weight-read budget (≈ `hc+gdn+qsa+head`).

| Signature | tensors | MiB | before GB/s | after GB/s | before ms | after ms |
|---|---|---|---|---|---|---|
| Q6_K `[248320,2048]` (lm_head) | 1 | 397.9 | 50.1 | 48.5 | 8.33 | 8.60 |
| Q8_0 `[8192,260]` (hc_down_inject) | 80 | 172.7 | 44.2 | 43.9 | 4.10 | 4.12 |
| Q8_0 `[256,8192]` (hc_up) | 80 | 170.0 | **23.3** | **72.5** | 7.65 | **2.49** |
| Q8_0 `[2048,512]` (attn_k/v) | 80 | 85.0 | 53.4 | 53.5 | 1.67 | 1.67 |
| Q5_K `[2048,12288]` (qkv) | 14 | 231.0 | 49.8 | 47.5 | 4.87 | 5.10 |
| IQ4_XS `[2048,12288]` | 10 | 127.5 | **12.6** | **28.6** | 10.65 | **4.67** |
| Q5_K `[4096,2048]` (ssm_out) | 20 | 110.0 | 44.5 | 42.5 | 2.71 | 2.71 |
| Q4_K `[2048,12288]` (qkv, GDN) | 6 | 81.0 | 56.8 | 57.0 | 1.50 | 1.49 |
| F32 `[2048,256]` (router) | 40 | 80.0 | 88.8 | 88.9 | 0.95 | 0.94 |
| Q6_K `[4096,2048]` (ssm_out) | 9 | 59.1 | 47.4 | 47.2 | 1.31 | 1.31 |
| IQ4_XS `[2048,8192]` | 6 | 51.0 | 11.8 | 27.7 | 4.52 | **1.93** |
| BF16 `[2048,512]` | 30 | 60.0 | 84.1 | 84.1 | 0.75 | 0.75 |
| Q8_0 `[512,2048]` (ssm_out) | 40 | 42.5 | 40.3 | 40.5 | 1.11 | 1.10 |
| IQ4_XS `[4096,2048]` | 4 | 17.0 | 11.4 | 25.6 | 1.56 | **0.70** |
| **TOTAL** | | 1822 | **35.4** | — | **53.9** | **40.4** |

The two shipped wins cut the per-token GPU weight-read budget **53.9 → 40.4 ms
(−25%)**; the real `--gguf-profile` shows `hc 14.4→9.5`, `gdn 23.9→17.4`,
`qsa 7.8→5.5`, `head ~7.6` (GPU total **53.7 → 39.9 ms, −26%**), and warm
`--gguf-serve`/`--gguf-gen` rises from ~8.9 to ~11.0 tok/s.

## What changed

1. **Q8_0 short-`n_in` path (hc_up).** For `n_in ≤ 256` (`nb ≤ 8`) the general
   kernel leaves 24 of 32 lanes idle (one lane per 32-weight sub-block). A
   dedicated branch maps **8 lanes per row × 4 rows per warp** (0 idle lanes) with
   a 3-step width-8 `__shfl_down_sync` reduce. `[256,8192]`: **23.3 → 72.5 GB/s**.
2. **IQ4_XS LUT de-serialization.** `k_iq4nl[16]` was `__constant__`; real
   data-dependent nibble indices serialise the constant cache up to 32-way per
   warp (the parity harness's uniform `0x11` weights hid this, benching ~49 GB/s).
   Moving the 16-byte table to cached `__device__` memory recovered
   **~12 → ~28 GB/s** on every IQ4_XS tensor.

## Gates

- `gpu_parity ggufk` — 11/11 cases `cos = 1.0000000`, now including the required
  `n_in=256` (hc_up), `n_out=260` (hc_down_inject) and `n_out=64` (ssm_beta_alpha)
  shapes, plus a second Q6_K `[4096,2048]` case (2-byte-aligned offset).
- ptxas: **0 spills / 0 local** on all `gguf` kernels; registers Q8_0 61,
  IQ4_XS 64, Q5_K 64, Q4_K 56, BF16 48, F32 46, Q6_K 96.
- Clean-worktree: `test_gguf.py` 16/16, `make gate0` 157 passed, `make driver`
  G1.1 clean, `./build/gpu_parity all` PASS, `.q4e make determinism` bit-identical.
  `--gguf-gen` repeats are deterministic and the token stream is unchanged from
  Phase 4b (`126,234,…`).

## Remaining targets (not in this pass)

The coalesced warp-cooperative rewrites for the still-~45-50 GB/s types
(Q6_K lm_head, Q5_K, Q4_K, general Q8_0) and their `n_out ≤ 512` / split-K
dispatch geometry were profiled here but left for a follow-up; they are the next
~8-10 ms/token on the GPU. `moe_cpu` (~48 ms warm) is the decode bottleneck, not
the GPU.
