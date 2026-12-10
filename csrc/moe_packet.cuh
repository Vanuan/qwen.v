/*
 * moe_packet.cuh — the single definition of the GPU->CPU dispatch packet.
 *
 * Shared by nvcc (router_sm61.cu) and by the C host path (avx2_moe.h), so the
 * two sides cannot drift. Every offset is asserted, and the struct is padded to
 * a 64-byte boundary so a single DtoH copy is one PCIe transaction.
 *
 * HARD REQUIREMENT: s8[b] == d8[b] * sum(q8[b]) — the ggml Q8_1 convention.
 * A producer that ships the raw integer block sum is wrong by a factor of d8[b]
 * on every block, and nothing in the type system catches it.
 *
 * Q3_K is *not* part of this ABI. When it lands it converts Q8_1 -> Q8_K on the
 * CPU, so the GPU side never changes.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "qwen4_dims.cuh"

typedef struct __attribute__((aligned(64))) {
    int8_t x_q8[QWEN4_D_MODEL];        /* Q8_1 codes, produced on the GPU   */
    float d8[QWEN4_D_MODEL / 32u];     /* Q8_1 scale per 32-block           */
    float s8[QWEN4_D_MODEL / 32u];     /* d8 * sum(q8), NOT the raw sum     */
    float weight[QWEN4_TOP_K];         /* normalised routing weights        */
    uint16_t expert_id[QWEN4_TOP_K];   /* winning expert ids, 0..255        */
} MoeDispatchPacket;

/* 2048 + 256 + 256 + 32 + 16 = 2608, padded to 2624 by the 64B alignment. */
#define QWEN4_MOE_PACKET_BYTES 2624u

#if defined(__cplusplus)
#define QWEN4_PACKET_ASSERT(c, m) static_assert(c, m)
#else
#define QWEN4_PACKET_ASSERT(c, m) _Static_assert(c, m)
#endif

QWEN4_PACKET_ASSERT(offsetof(MoeDispatchPacket, d8) == 2048, "packet layout: d8");
QWEN4_PACKET_ASSERT(offsetof(MoeDispatchPacket, s8) == 2304, "packet layout: s8");
QWEN4_PACKET_ASSERT(offsetof(MoeDispatchPacket, weight) == 2560, "packet layout: weight");
QWEN4_PACKET_ASSERT(offsetof(MoeDispatchPacket, expert_id) == 2592, "packet layout: id");
QWEN4_PACKET_ASSERT(sizeof(MoeDispatchPacket) == QWEN4_MOE_PACKET_BYTES, "packet size");
QWEN4_PACKET_ASSERT((QWEN4_D_MODEL % 32u) == 0u, "Q8_1 needs whole 32-blocks");
QWEN4_PACKET_ASSERT(QWEN4_TOP_K == 8u, "top-k is fixed at 8 in the kernels");
