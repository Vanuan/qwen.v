// avx2_moe_ext.h — the three routed-expert entry points, self-contained.
//
// The real implementation lives in csrc/avx2_moe.c and is compiled to
// avx2_moe.o next to src/ (so both the repo build and the pytest harness, which
// copies src/ to a temp dir, can link it). V emits no C prototypes for `fn C.*`,
// so this header supplies them to the generated translation unit.
//
// `avx2_moe_layer`'s packet argument is declared `const void *` here; the
// definition in csrc uses `const MoeDispatchPacket *`. The representations are
// identical and the two never share a translation unit.

#ifndef QWEN4_AVX2_MOE_EXT_H
#define QWEN4_AVX2_MOE_EXT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct avx2_moe_pool avx2_moe_pool_t;

avx2_moe_pool_t *avx2_moe_pool_create(int n_threads);
void avx2_moe_pool_destroy(avx2_moe_pool_t *pool);
int avx2_moe_layer(avx2_moe_pool_t *pool, int quant, const void *layer_experts,
                   const void *pkt, float *y_delta);

int avx2_moe_layer_n(avx2_moe_pool_t *pool, int quant, const void *layer_experts,
                     const void *pkt, float *y_delta, int n_active);

// Split-projection GGUF MoE: gate/up/down are three separate tensors, each with
// its own ggml_type id (IQ* routed types).
int avx2_moe_layer_gguf(avx2_moe_pool_t *pool, const void *pkt,
                        const void *gate, int gate_t,
                        const void *up, int up_t,
                        const void *down, int down_t, float *y);

int avx2_moe_copy(avx2_moe_pool_t *pool, void *dst, const void *src,
                  size_t n, int use_nt_stores, int max_threads);

int avx2_moe_chunk(avx2_moe_pool_t *pool, int quant, const void *layer_experts,
                   const void *pkts, int n_tok, float *y_out);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_AVX2_MOE_EXT_H
