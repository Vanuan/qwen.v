/*
 * avx2_moe.h — CPU routed-expert path for the option (b) design.
 *
 * Under option (b) there is no VRAM expert cache: all TOP_K routed experts of
 * every layer run here, on pageable host memory, while the GPU computes the
 * shared expert. This file owns that path and nothing else.
 *
 * Design notes that matter:
 *   - Geometry comes from the generated qwen4_dims.cuh. There are deliberately
 *     no QWEN4_* defines in this header; duplicating them is how the constants
 *     drifted in v2.
 *   - Both Q4_0 and Q3_K weight blocks are *unsigned-offset* formats, so the
 *     maddubs path needs no abs/sign fixup.  Q3_K is validated against
 *     `gguf.quants.dequantize(..., GGMLQuantizationType.Q3_K)`: the AVX2
 *     decoder agrees bit-for-bit, and the C cross-language gate compares the
 *     full layer against a Python reconstruction of the same bytes.
 *
 * Build: gcc -O3 -mavx2 -mfma -mf16c -pthread
 */

#ifndef QWEN4_AVX2_MOE_H
#define QWEN4_AVX2_MOE_H

#include <stddef.h>
#include <stdint.h>

#include "qwen4_dims.cuh" /* generated: the only source of truth for shapes */
#include "moe_packet.cuh" /* the one definition of MoeDispatchPacket */

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_MOE_DEFAULT_THREADS 6 /* physical cores on the 8750H */
#define QWEN4_MOE_SPIN_TIMEOUT_MS 2000

/* ---------------------------------------------------------------- blocks */

/* ggml-compatible on-disk / host-RAM blocks */
typedef struct __attribute__((packed)) {
    uint16_t d;      /* fp16 scale */
    uint8_t qs[16];  /* element j in low nibble of qs[j], j+16 in high nibble */
} block_q4_0;

typedef struct __attribute__((packed)) {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
} block_q3_K;

/* activation blocks: ours, never written to disk */
typedef struct {
    float d;
    float s; /* d * sum(qs) — the -8 nibble-bias correction term */
    int8_t qs[32];
} block_q8_1;

typedef struct {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
} block_q8_K;

_Static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");
_Static_assert(sizeof(block_q3_K) == 110, "block_q3_K must be 110 bytes");
_Static_assert((QWEN4_EXPERT_BYTES % 4096u) == 0u,
               "Q4_0 expert must be page aligned");

/* Q3_K expert size, derived rather than hardcoded. */
#define QWEN4_EXPERT_Q3_K_BYTES (QWEN4_EXPERT_PARAMS / 256u * 110u)
_Static_assert((QWEN4_EXPERT_Q3_K_BYTES % 4096u) == 0u,
               "Q3_K expert must be page aligned");

/* Matrix strides inside one expert blob: [gate | up | down]. */
#define QWEN4_MOE_GU_BYTES ((size_t)QWEN4_D_FF * (QWEN4_D_MODEL / 32u) * sizeof(block_q4_0))
#define QWEN4_MOE_D_BYTES ((size_t)QWEN4_D_MODEL * (QWEN4_D_FF / 32u) * sizeof(block_q4_0))
_Static_assert(QWEN4_MOE_GU_BYTES * 2 + QWEN4_MOE_D_BYTES == QWEN4_EXPERT_BYTES,
               "expert layout must be gate|up|down");

/* The same for Q3_K (256-weight super-blocks, 110 B each). */
#define QWEN4_MOE_Q3K_GU_BYTES \
    ((size_t)QWEN4_D_FF * (QWEN4_D_MODEL / 256u) * sizeof(block_q3_K))
#define QWEN4_MOE_Q3K_D_BYTES \
    ((size_t)QWEN4_D_MODEL * (QWEN4_D_FF / 256u) * sizeof(block_q3_K))
_Static_assert(QWEN4_MOE_Q3K_GU_BYTES * 2 + QWEN4_MOE_Q3K_D_BYTES == QWEN4_EXPERT_Q3_K_BYTES,
               "Q3_K expert layout must be gate|up|down");

/*
 * The dispatch packet lives in moe_packet.cuh, shared with the CUDA kernels.
 * It carries Q8_1 activations already quantised by the GPU, so the CPU never
 * re-quantises them and the GPU/CPU rounding paths cannot disagree.
 */

/* ------------------------------------------------------------------ api */

typedef enum {
    QWEN4_QUANT_Q4_0 = 0,
    QWEN4_QUANT_Q3_K = 1
} qwen4_quant_t;

/* Negative returns from avx2_moe_layer */
#define QWEN4_MOE_OK 0
#define QWEN4_MOE_E_ARG (-1)
#define QWEN4_MOE_E_TIMEOUT (-2)
#define QWEN4_MOE_E_Q3K_UNVALIDATED (-3)
#define QWEN4_MOE_E_THREAD (-4)

typedef struct avx2_moe_pool avx2_moe_pool_t;

/* n_threads <= 0 selects QWEN4_MOE_DEFAULT_THREADS. Counts the caller. */
avx2_moe_pool_t *avx2_moe_pool_create(int n_threads);
void avx2_moe_pool_destroy(avx2_moe_pool_t *pool);
int avx2_moe_pool_threads(const avx2_moe_pool_t *pool);

/*
 * y_delta[j] = sum_e weight[e] * Down_e( SiLU(Gate_e(x)) * Up_e(x) )[j]
 *
 * layer_experts: base of the layer's expert array; expert_id[e] indexes it.
 * y_delta:       QWEN4_D_MODEL floats, overwritten.
 */
int avx2_moe_layer(avx2_moe_pool_t *pool,
                   qwen4_quant_t quant,
                   const void *layer_experts,
                   const MoeDispatchPacket *pkt,
                   float *y_delta);

/*
 * Same as avx2_moe_layer, but evaluates only pkt->expert_id[0 .. n_active-1]
 * and pkt->weight[0 .. n_active-1]. The pool still shards work over
 * (n_active * rows), so n_active = 1..7 keeps all worker threads busy; the time
 * scales ~linearly with n_active / QWEN4_TOP_K. n_active is clamped to [1, 8].
 * Used by the split GPU||CPU decode: the CPU evaluates only the routed experts
 * whose weights are not pinned in VRAM.
 */
int avx2_moe_layer_n(avx2_moe_pool_t *pool,
                     qwen4_quant_t quant,
                     const void *layer_experts,
                     const MoeDispatchPacket *pkt,
                     float *y_delta,
                     int n_active);

/*
 /**
 * Parallel pageable -> pinned staging copy. The pool is idle while the GPU runs
 * the prefill pass, so it doubles as a 4-6 thread copy engine: the single-thread
 * memcpy hop measured 5.2 GB/s in --bench-pcie against an 10.8 GB/s DMA ceiling.
 * `use_nt_stores` uses AVX2 non-temporal stores (no RFO read for the destination
 * lines). Slices are 64 B aligned so both variants are safe. `max_threads`
 * (<= 0 means all) caps the number of active slices: --bench-pcie measured 4
 * slices at 5.6 GB/s vs 6 at 4.2 GB/s on this 6-core part.
 */
int avx2_moe_copy(avx2_moe_pool_t *pool, void *dst, const void *src,
                  size_t n, int use_nt_stores, int max_threads);

/*
 * Batched prefill: y_out[t] = sum_e pkts[t].weight[e] * Down_e(SiLU(Gate_e(x_t))*Up_e(x_t)),
 * for n_tok tokens that each route to TOP_K experts. Tokens are bucketed by
 * expert (CSR) so an expert's Q3_K/Q4_0 weights are decoded once and applied to
 * every token routed to it, instead of once per token. y_out is [n_tok][D] and is
 * zeroed by the call. n_tok <= QWEN4_MOE_CHUNK_MAX.
 */
#define QWEN4_MOE_CHUNK_MAX 256
int avx2_moe_chunk(avx2_moe_pool_t *pool, qwen4_quant_t quant,
                   const void *layer_experts, const MoeDispatchPacket *pkts,
                   int n_tok, float *y_out);

/* Quantise FP32 activations into the packet (for tests and the CPU fallback). */
void avx2_moe_quantize_q8_1(const float *x, int n, int8_t *q, float *d, float *s);

void avx2_moe_pack_from_f32(const float *x,
                            const uint16_t *expert_id,
                            const float *weight,
                            MoeDispatchPacket *pkt);

/* Exposed for tests. */
void avx2_moe_dequant_q4_0(const block_q4_0 *b, float *out, int n);
void avx2_moe_dequant_q3_k(const block_q3_K *b, float *out, int n);

/* GGUF IQ routed-expert kernels (Phase 3). `type` is the ggml_type id:
 * 21 IQ3_S, 22 IQ2_S, 18 IQ3_XXS, 17 IQ2_XS, 16 IQ2_XXS, 29 IQ1_M.
 * Splits a 256-weight block against a Q8_K activation vector (nb blocks). */
float avx2_moe_dot_iq_pub(int type, const void *w, const block_q8_K *x, int nb);
int avx2_moe_iq_block_bytes(int type);

/* Split-projection GGUF MoE: three separate tensors, each its own ggml_type. */
int avx2_moe_layer_gguf(avx2_moe_pool_t *pool, const MoeDispatchPacket *pkt,
                        const void *gate, int gate_t,
                        const void *up, int up_t,
                        const void *down, int down_t, float *y);

/* Q8_K quantiser used by the Q3_K path (n a multiple of 256). */
void avx2_moe_quantize_q8_k(const float *x, int n, block_q8_K *out);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_AVX2_MOE_H */
