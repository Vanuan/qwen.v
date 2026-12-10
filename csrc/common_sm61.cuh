// common_sm61.cuh — shared device helpers for GP107 (sm_61).
//
// Everything here is register-only: no local arrays indexed by a runtime
// value, so ptxas cannot fall back to local memory. Q4_0 layout is the one
// in tools/q4format.py: fp16 scale, 16 nibble bytes, element j in the low
// nibble of qs[j], element j+16 in the high nibble, value (nibble-8)*d.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "qwen4_dims.cuh"

#define QWEN4_QK 32
#define QWEN4_Q4_BYTES 18
#define QWEN4_Q8_BYTES 34

__device__ __forceinline__ float q4_scale(const uint8_t *blk) {
    const uint16_t h = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    return __half2float(__ushort_as_half(h));
}

// Four unpacked signed weights starting at element `e` (e is a multiple of 4),
// packed little-endian into one int so a single dp4a consumes them.
__device__ __forceinline__ int q4_word(const uint8_t *qs, int e) {
    int w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = e + k;
        const int nib = (idx < 16) ? (qs[idx] & 0x0F) : (qs[idx - 16] >> 4);
        w |= ((nib - 8) & 0xFF) << (8 * k);
    }
    return w;
}

// 32 int8 activations are 4-byte aligned by construction (offset is b*32 + i*4).
__device__ __forceinline__ int q8_word(const int8_t *q8, int off) {
    return *reinterpret_cast<const int *>(q8 + off);
}

// One 32-weight Q4_0 block against 32 Q8_1 activations.
__device__ __forceinline__ int q4_dot32(const uint8_t *blk, const int8_t *q8) {
    const uint8_t *qs = blk + 2;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s = __dp4a(q4_word(qs, i * 4), q8_word(q8, i * 4), s);
    }
    return s;
}

// ---- GPU Q4_0 SoA layout -------------------------------------------------
//
// GPU-resident Q4_0 weights (dense spine, shared experts, LM head) are stored
// split into nibbles and scales, per tensor:
//   [ qs: n_out * nb * 16 B ]  lane b reads qs[row*nb*16 + b*16] -> 16B aligned
//   [ d:  n_out * nb *  2 B ]  fp16 scale at d[row*nb + b]
// Total is n_out*nb*18 B, identical to the AoS block_q4_0 stream, so section
// sizes and the VRAM ladder are unchanged. The CPU expert path keeps AoS.

// 16 aligned qs bytes (elements 0..15 low nibbles, 16..31 high) x one Q8_1 block.
// The int4 (LDG.128) load is essential: indexing the bytes directly makes the
// compiler emit 16 byte loads whose 16-B lane stride wastes ~75% of the sector,
// which is exactly what kept the AoS kernel at ~34 GB/s.
__device__ __forceinline__ int q4_dot32_soa(const uint8_t *qs16, const int8_t *q8) {
    const int4 v = __ldg(reinterpret_cast<const int4 *>(qs16));
    const uint32_t bb[4] = {(uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w};
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int w = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = i * 4 + k;
            const int j = idx & 15;
            const int byte = (int)((bb[j >> 2] >> ((j & 3) * 8)) & 0xFF);
            const int nib = (idx < 16) ? (byte & 0x0F) : (byte >> 4);
            w |= ((nib - 8) & 0xFF) << (8 * k);
        }
        s = __dp4a(w, q8_word(q8, i * 4), s);
    }
    return s;
}

__device__ __forceinline__ float q4_scale_soa(const uint16_t *dp) {
    return __half2float(__ushort_as_half(*dp));
}

// One 32-weight Q8_0 block (fp16 d + 32 i8, 34 B) against 32 Q8_1 activations.
// The 34-byte block stride leaves the i8 payload 2-byte (not 4-byte) aligned, so
// a plain *(int*) load faults with "misaligned address". Assemble the word from
// bytes instead (the activation q8 is block-aligned, so q8_word stays a u32).
__device__ __forceinline__ int q8_0_dot32(const uint8_t *blk, const int8_t *q8) {
    const int8_t *w = reinterpret_cast<const int8_t *>(blk + 2);
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(w + i * 4);
        const int wi = (int)p[0] | ((int)p[1] << 8) | ((int)p[2] << 16) | ((int)p[3] << 24);
        s = __dp4a(wi, q8_word(q8, i * 4), s);
    }
    return s;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));
}
