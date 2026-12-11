/*
 * api.h — the single source of truth for the kernel ABI.
 *
 * Every .cu in this directory includes this header, so nvcc rejects a kernel
 * whose definition drifts from its prototype (wrong arity, wrong pointer depth,
 * a pointer where a float belongs, ...).
 *
 * tools/gen_kernels.py parses the prototypes below and generates
 * src/kernels.v: a KernelTable of cuModuleGetFunction handles plus one launch
 * method per kernel that stages kernelParams in a fixed [N]voidptr stack array.
 * Adding or changing a kernel means editing exactly this file and re-running
 * `make kernels`; the Python gate fails if src/kernels.v is stale.
 *
 * Type mapping used by the generator (keep prototypes in this vocabulary):
 *   <anything> *        -> u64   (a CUdeviceptr; never a host pointer)
 *   int                 -> i32
 *   unsigned            -> u32
 *   float               -> f32
 * By-value structs are deliberately unsupported: cuLaunchKernel takes an array
 * of pointers, and a struct copy would need an owner the ABI does not define.
 *
 * QSA note: qwen4_qsa_append_kv applies partial RoPE to dims [0, rope_dims)
 * (rope_dims = 64 = 0.25 * head_dim) and qwen4_qsa_indexer_append applies it to
 * the pooled group key. q_norm/k_norm are NOT yet in this ABI; they land with
 * the QSA prep kernel, before model.v binds these wrappers.
 */

#ifndef QWEN4_API_H
#define QWEN4_API_H

#include <stdint.h>

#include "moe_packet.cuh"

#ifdef __cplusplus
#define QW4_KERNEL extern "C" __global__
#else
#error "api.h declares __global__ kernels and is CUDA C++ only"
#endif

/* ---- dense GEMV (Q4_0 weights x Q8_1 activations) ---------------------- */

QW4_KERNEL void qwen4_gemv_q4_0(const uint8_t *w, const int8_t *q8,
                                const float *d8, int n_in, int n_out,
                                float *y);

/* ---- HyperConnection low-rank mix -------------------------------------- */

QW4_KERNEL void qwen4_hc_down(const uint8_t *w, const int8_t *q8,
                              const float *d8, int n_in, int n_out,
                              float *bn);

QW4_KERNEL void qwen4_hc_up(const uint8_t *w, const int8_t *q8,
                            const float *d8, int n_in, int n_out,
                            float *y);

QW4_KERNEL void qwen4_hc_reduce(const float *u, const float *xn,
                                float *mixed, int d, int streams);

QW4_KERNEL void qwen4_hc_inject(const uint8_t *w, const int8_t *q8,
                                const float *d8, float *inj, int n,
                                int streams);

QW4_KERNEL void qwen4_hc_post(float *h, const float *inj, const float *y,
                              int d);

/* ---- router: Q8_1 + 256-way scorer -> top-8 -> MoeDispatchPacket -------- */

// Stage 1: quantise x to Q8_1, publish it in the packet and score all 256
// experts from the SoA Q8_0 router weights. grid.x = 8, block = 256.
QW4_KERNEL void qwen4_router_score(const float *x, const uint8_t *w_router,
                                  float *logits, MoeDispatchPacket *pkt);

// Stage 2: top-8 + norm_topk_prob softmax over the 256 scores. grid = 1.
QW4_KERNEL void qwen4_router_top8(const float *logits, MoeDispatchPacket *pkt);

/* ---- QSA (sparse attention) -------------------------------------------- */

// (1 + w) RMSNorm per head, then HF rotate_half over the first `rot` dims:
// dims d and d + rot/2 pair, so `cos`/`sin` hold rot/2 entries. Used for the
// attention q (16 x 256, rot 64), attention k (2 x 256, rot 64) and the
// indexer q (4 x 128, rot 64). In-place x == y is safe.
QW4_KERNEL void qwen4_head_norm_rope_f32(const float *x, const float *w,
                                         const float *cos, const float *sin,
                                         float *y, int n_heads, int head_dim,
                                         int rot, float eps);

// Store one token's already normed+roped K and raw V. The cache is laid out
// [ctx][H_KV][head_dim]; grid.x picks the KV head.
QW4_KERNEL void qwen4_qsa_append_kv(float *k_cache, float *v_cache,
                                    const float *k_new, const float *v_new,
                                    int pos);

// Accumulate one token's indexer k into the rolling sum; when the group
// completes (pos % ratio == ratio-1): mean-pool -> (1+w) RMSNorm -> RoPE at the
// group's first position. `cos`/`sin` must be indexed at that first position
// (pos - ratio + 1) and hold rot/2 entries.
QW4_KERNEL void qwen4_qsa_indexer_append(float *idx_cache, float *roll_sum,
                                         const float *k_tok,
                                         const float *k_norm_w,
                                         const float *cos, const float *sin,
                                         float eps, int pos, int rot);

QW4_KERNEL void qwen4_qsa_index(const float *q_idx, const float *idx_cache,
                                int n_valid, int bypass, float *scores,
                                uint16_t *active_groups, int *n_active);

QW4_KERNEL void qwen4_qsa_attend_q8(const float *q, const uint8_t *k,
                                    const uint8_t *v, const uint16_t *active,
                                    int n_active, int tail_from, int n_tail,
                                    float *pO, float *pm, float *pl);

QW4_KERNEL void qwen4_qsa_attend_q4(const float *q, const uint8_t *k,
                                    const uint8_t *v, const uint16_t *active,
                                    int n_active, int tail_from, int n_tail,
                                    float *pO, float *pm, float *pl);

QW4_KERNEL void qwen4_qsa_reduce_gate(const float *pO, const float *pm,
                                      const float *pl, const float *gate,
                                      float *y);

/* ---- PLE (per-layer embedding) ----------------------------------------- */

// gated[s][j] = sigmoid(signed_sqrt(|key[s] . query[s]| / sqrt(d))) * value[j]
QW4_KERNEL void qwen4_ple_gate(const float *key, const float *query,
                               const float *value, float *gated, int d);

// Depthwise causal conv, kernel 4, dilation 3, silu. `state` is 9 per channel.
QW4_KERNEL void qwen4_ple_conv(const float *x, const float *w, float *state,
                               float *y, int channels);

/* ---- Gated DeltaNet ---------------------------------------------------- */

QW4_KERNEL void qwen4_gdn_step(float *S, const float *q, const float *k,
                               const float *v, const float *decay,
                               const float *beta, const float *z,
                               const float *norm_w, float *y, float eps);

// GGUF tiled V-order: v-head hv pairs with q/k-head hv % 16 (not hv >> 1).
QW4_KERNEL void qwen4_gdn_step_tiled(float *S, const float *q, const float *k,
                                     const float *v, const float *decay,
                                     const float *beta, const float *z,
                                     const float *norm_w, float *y, float eps);

QW4_KERNEL void qwen4_gdn_l2norm(float *q, float *k, int n_heads,
                                 int head_dim, float eps);

QW4_KERNEL void qwen4_gdn_gates(const float *a, const float *b,
                                const float *a_log, const float *dt_bias,
                                float *decay, float *beta, int n);

QW4_KERNEL void qwen4_conv_step(float *ring, const float *w, const float *x,
                                float *y, int nch, int k);

/* ---- batched prefill (multi-token) ------------------------------------- */

// y[t][o] = x_q8_1[t] . W[o]. Weights are GPU Q4_0 SoA. PF_M_TILE tokens/warp.
// grid = (ceil(n_out / warps_per_block), ceil(n_tok / PF_M_TILE)), block = 256.
QW4_KERNEL void qwen4_gemm_q4_0_soa(const uint8_t *w, const int8_t *q8,
                                   const float *d8, int n_tok, int n_in,
                                   int n_out, float *y);

// fp32[t][n_in] -> block_q8_K[t][n_in/256]. grid = (n_in/256, n_tok).
QW4_KERNEL void qwen4_quant_q8k_batch(const float *x, uint8_t *out,
                                     int n_tok, int n_in);

// Q8_K from the Q8_1 dispatch packet (same quantisation the decode path uses).
QW4_KERNEL void qwen4_quant_q8k_from_pkt(const uint8_t *pkts, uint8_t *out,
                                        int n_tok, int n_in);

// Batched Q8_1 for the batched Q4_0 gemms. grid = (ceil(nb/256), n_tok).
QW4_KERNEL void qwen4_quant_q8_1_batch(const float *x, int8_t *q, float *d,
                                      int n_tok, int n);

// y[t] *= sigmoid(w . x_t) for the shared expert. grid = n_tok blocks.
QW4_KERNEL void qwen4_shared_expert_gate_batch(const uint8_t *w,
                                              const int8_t *q8,
                                              const float *d8, float *y,
                                              int n_tok, int n);

// Q3_K batched matmul. in_idx gathers activation rows (NULL == identity).
// scatter=0: y[t*n_out+r]=acc;  scatter=1: y[out_idx[t]*n_out+r]+=out_w[t]*acc.
QW4_KERNEL void qwen4_gemm_q3k(const uint8_t *w, const uint8_t *xq8k,
                              const int *in_idx, const int *out_idx,
                              const float *out_w, int n_tok, int n_in,
                              int n_out, float *y, int scatter);

// mid[t][j] = silu(g)*u then Q8_K. grid = (n_ff/256, n_tok).
QW4_KERNEL void qwen4_swiglu_quant_q8k(const float *g, const float *u,
                                      uint8_t *out, int n_tok, int n_ff);

// b-step Gated DeltaNet; S[hv][v][k] read/written once per chunk.
QW4_KERNEL void qwen4_gdn_step_batch(float *S, const float *q, const float *k,
                                    const float *v, const float *decay,
                                    const float *beta, const float *z,
                                    const float *norm_w, float *y, int b,
                                    float eps);

/* ---- GGUF AoS block GEMVs (Phase 2a) ----------------------------------- */
// Untouched on-disk GGUF block layouts against Q8_1 activations (q8/d8, and s8
// = d8*sum(q8) for the K-quants' min term). Same geometry as qwen4_gemv_q4_0:
// block = 256, 4 rows/warp, grid.x = ceil(n_out / 32).
QW4_KERNEL void qwen4_gemv_gguf_q8_0(const uint8_t *w, const int8_t *q8,
                                     const float *d8, int n_in, int n_out,
                                     float *y);
QW4_KERNEL void qwen4_gemv_gguf_q4_k(const uint8_t *w, const int8_t *q8,
                                     const float *d8, const float *s8,
                                     int n_in, int n_out, float *y);
QW4_KERNEL void qwen4_gemv_gguf_q5_k(const uint8_t *w, const int8_t *q8,
                                     const float *d8, const float *s8,
                                     int n_in, int n_out, float *y);
QW4_KERNEL void qwen4_gemv_gguf_q6_k(const uint8_t *w, const int8_t *q8,
                                     const float *d8, int n_in, int n_out,
                                     float *y);
QW4_KERNEL void qwen4_gemv_gguf_iq4_xs(const uint8_t *w, const int8_t *q8,
                                       const float *d8, int n_in, int n_out,
                                       float *y);
QW4_KERNEL void qwen4_gemv_gguf_iq3_s(const uint8_t *w, const int8_t *q8,
                                      const float *d8, int n_in, int n_out,
                                      float *y);
QW4_KERNEL void qwen4_gemv_gguf_f32(const float *w, const float *x, int n_in,
                                    int n_out, float *y);
QW4_KERNEL void qwen4_gemv_gguf_bf16(const uint16_t *w, const float *x,
                                     int n_in, int n_out, float *y);

// Split a fused per-head [q(HD) | gate(HD)] projection into contiguous q/gate.
QW4_KERNEL void qwen4_qsa_deinterleave_qg(const float *x, float *q, float *gate,
                                          int n_heads, int head_dim);

/* ---- activations / plumbing -------------------------------------------- */

QW4_KERNEL void qwen4_quant_q8_1(const float *x, int8_t *q, float *d,
                                 float *s, int n);

QW4_KERNEL void qwen4_rmsnorm_f32(const float *x, const float *w, float *y,
                                  int n, float eps);

QW4_KERNEL void qwen4_rmsnorm_grouped_f32(const float *x, const float *w,
                                          float *y, int n_groups, int group,
                                          float eps);

QW4_KERNEL void qwen4_shared_expert_gate(const uint8_t *w, const int8_t *q8,
                                         const float *d8, float *y, int n);

// y[i] *= sigmoid(w . x) for FP32 weights (GGUF ffn_gate_inp_shexp).
QW4_KERNEL void qwen4_shared_expert_gate_f32(const float *w, const float *x,
                                             float *y, int n);

QW4_KERNEL void qwen4_add_residual(const float *a, const float *b, float *y,
                                   int n);

QW4_KERNEL void qwen4_swiglu_f32(const float *g, const float *u, float *y,
                                 int n);

// y = silu(x * scale); y = out_scale * sigmoid(x * in_scale). GGUF HC post-ops.
QW4_KERNEL void qwen4_silu_scale(const float *x, float *y, int n, float scale);
QW4_KERNEL void qwen4_sigmoid_scale(const float *x, float *y, int n,
                                    float in_scale, float out_scale);

QW4_KERNEL void qwen4_argmax_f32(const float *x, int *out, int n);

// y[0..n) = 0 (used to clear the GPU MoE scatter accumulator).
QW4_KERNEL void qwen4_zero_f32(float *y, int n);

/* Read-only streaming ceiling for G1.2: xor-accumullates uint4 words so the
 * loads cannot be elided; the store is data-dependent and never taken. */
QW4_KERNEL void qwen4_stream_bw(const void *p, int n4, unsigned *sink);

#endif /* QWEN4_API_H */
