// gguf_sm61.cu — GGUF AoS block-format GEMV kernels (sm_61).
//
// These consume the untouched on-disk GGUF block layouts (no repack) and the
// engine's Q8_1 activations (q8 int8, d8 scale, s8 = d8*sum(q8), per 32 weights).
// Geometry matches gemv_sm61.cu: block = 256 (8 warps), 4 output rows per warp,
// grid.x = ceil(n_out / 32). Each lane owns one **32-weight sub-block** per
// iteration (`ab = lane, lane+32, …`); the K-quant block index is `ab>>3` and the
// sub-block within it is `ab&7`, so live state stays small and the same 100..210
// byte weight block is re-read from L1 across its sub-blocks.
//
// Block layouts (see gguf.quants / ggml-quants), bytes per 256 weights:
//   Q8_0   34  = fp16 d | 32 i8                      (32 wts/block)
//   Q4_K  144  = d,fp16 | dmin,fp16 | sc[12] | qs[128]
//   Q5_K  176  = d | dmin | sc[12] | qh[32] | qs[128]
//   Q6_K  210  = ql[128] | qh[64] | sc[16] i8 | d,fp16
//   IQ4_XS 136 = d,fp16 | sh:u16 | sl[4] | qs[128]
//
// Element→byte mappings were verified against gguf.quants.dequantize (see
// tools/gen_gguf_parity.py) before porting here.

#include "common_sm61.cuh"
#include "api.h"
#include "iq3s_gpu.h"

namespace {

__device__ __forceinline__ float h2f_u16(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// 4 consecutive bytes -> four nibbles (low or high), one per output byte.
__device__ __forceinline__ int nib4(const uint8_t *p, int high) {
    const int s = high ? 4 : 0;
    const int b0 = (p[0] >> s) & 0x0F;
    const int b1 = (p[1] >> s) & 0x0F;
    const int b2 = (p[2] >> s) & 0x0F;
    const int b3 = (p[3] >> s) & 0x0F;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Load 4 bytes as a word via two 2-aligned uint16 loads. GGUF block strides are
// all even (144/176/210/136) and rows start even, so a 4-byte group is always
// 2-byte aligned — never 4-byte aligned, so a plain uint32 load could fault.
__device__ __forceinline__ uint32_t ld4_u16(const uint8_t *p) {
    const uint32_t a = *reinterpret_cast<const uint16_t *>(p);
    const uint32_t b = *reinterpret_cast<const uint16_t *>(p + 2);
    return a | (b << 16);
}

// GGML get_scale_min_k4: 6-bit scale/min for sub-block s (0..7) from sc[12].
__device__ __forceinline__ void k4_scale_min(const uint8_t *sc, int s,
                                             int &scale, int &mn) {
    const int j = s & 3;
    const int d = sc[j], m = sc[4 + j], md = sc[8 + j];
    if (s < 4) {
        scale = d & 0x3F;
        mn = m & 0x3F;
    } else {
        scale = (md & 0x0F) | ((d >> 2) & 0x30);
        mn = (md >> 4) | ((m >> 2) & 0x30);
    }
}

// IQ4_NL / IQ4_XS signed lookup table. NOT __constant__: real nibble indices are
// data-dependent, and a __constant__ LUT serialises up to 32-way per warp. A
// __device__ array is served from L1 / the read-only cache instead.
__device__ const int8_t k_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ int dp4(const int8_t *xs, int w) {
    return __dp4a(w, *reinterpret_cast<const int *>(xs), 0);
}

__device__ __forceinline__ float row_scale(float d, int scv, float xd, int dot,
                                          float dmin, int mv, float sv) {
    return d * (float)scv * xd * (float)dot - dmin * (float)mv * sv;
}

} // namespace

// ------------------------------------------------------------------ Q8_0

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_q8_0(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                     const float *__restrict__ d8, int n_in, int n_out,
                     float *__restrict__ y) {
    const int nb = n_in >> 5;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const size_t rowb = (size_t)nb * 34;

    // Short-n_in path (n_in <= 256, e.g. hc_up [256,8192]): 8 lanes per row
    // (one lane per 32-weight sub-block), 4 rows per warp -> 0 idle lanes,
    // 3-step width-8 reduce. The general path below leaves 24 lanes idle here.
    if (nb <= 8) {
        const int g = lane >> 3, l = lane & 7;   // g = row within warp, l = sub-block
        const int row = r0 + g;
        float part = 0.0f;
        if (row < n_out && l < nb) {
            const uint8_t *p = w + (size_t)row * rowb + (size_t)l * 34;
            const int8_t *xb = q8 + ((size_t)l << 5);
            int s = 0;
            _Pragma("unroll")
            for (int i = 0; i < 8; ++i)
                s = __dp4a((int)ld4_u16(p + 2 + i * 4),
                           *reinterpret_cast<const int *>(xb + i * 4), s);
            part = (float)s * h2f_u16((uint16_t)p[0] | ((uint16_t)p[1] << 8)) *
                   __ldg(d8 + l);
        }
        part += __shfl_down_sync(0xffffffffu, part, 1, 8);
        part += __shfl_down_sync(0xffffffffu, part, 2, 8);
        part += __shfl_down_sync(0xffffffffu, part, 4, 8);
        if (l == 0 && row < n_out) y[row] = part;
        return;
    }
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int b = lane; b < nb; b += 32) {
        const int8_t *qb = q8 + ((size_t)b << 5);
        const float xd = __ldg(d8 + b);
        const size_t off = (size_t)b * 34;
#define Q80_ROW(ROW, ACC)                                                      \
        if (v##ROW) {                                                          \
            const uint8_t *p = w + (size_t)(r0 + ROW) * rowb + off;            \
            int s = 0;                                                         \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < 8; ++i) {                                      \
                const uint8_t *q = p + 2 + i * 4;                             \
                const int wi = (int)q[0] | ((int)q[1] << 8) | ((int)q[2] << 16) | ((int)q[3] << 24); \
                s = __dp4a(wi, *reinterpret_cast<const int *>(qb + i * 4), s); \
            }                                                                  \
            (ACC) += (float)s * h2f_u16((uint16_t)p[0] | ((uint16_t)p[1] << 8)) * xd; \
        }
        Q80_ROW(0, a0)
        Q80_ROW(1, a1)
        Q80_ROW(2, a2)
        Q80_ROW(3, a3)
#undef Q80_ROW
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

// ------------------------------------------------------------------ Q4_K

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_q4_k(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                     const float *__restrict__ d8, const float *__restrict__ s8,
                     int n_in, int n_out, float *__restrict__ y) {
    const int nb32 = n_in >> 5, nbK = n_in >> 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const size_t rowb = (size_t)nbK * 144;
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int ab = lane; ab < nb32; ab += 32) {
        const int8_t *xs = q8 + ((size_t)ab << 5);
        const float xd = __ldg(d8 + ab);
        const float sv = __ldg(s8 + ab);
        const int bk = ab >> 3, s = ab & 7, g = s >> 1, nib = s & 1;
        const size_t off = (size_t)bk * 144;
#define Q4K_ROW(ROW, ACC)                                                      \
        if (v##ROW) {                                                          \
            const uint8_t *blk = w + (size_t)(r0 + ROW) * rowb + off;          \
            int scv, mv;                                                       \
            k4_scale_min(blk + 4, s, scv, mv);                                 \
            const uint8_t *qs = blk + 16 + g * 32;                             \
            int dot = 0;                                                       \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < 8; ++i) {                                      \
                const uint32_t qw = ld4_u16(qs + i * 4);                       \
                const uint32_t L = nib ? ((qw >> 4) & 0x0F0F0F0Fu)            \
                                       : (qw & 0x0F0F0F0Fu);                   \
                dot = __dp4a((int)L, *reinterpret_cast<const int *>(xs + i * 4), dot); \
            }                                                                  \
            (ACC) += row_scale(h2f_u16((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)), \
                               scv, xd, dot,                                    \
                               h2f_u16((uint16_t)blk[2] | ((uint16_t)blk[3] << 8)), \
                               mv, sv);                                         \
        }
        Q4K_ROW(0, a0)
        Q4K_ROW(1, a1)
        Q4K_ROW(2, a2)
        Q4K_ROW(3, a3)
#undef Q4K_ROW
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

// ------------------------------------------------------------------ Q5_K

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_q5_k(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                     const float *__restrict__ d8, const float *__restrict__ s8,
                     int n_in, int n_out, float *__restrict__ y) {
    const int nb32 = n_in >> 5, nbK = n_in >> 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const size_t rowb = (size_t)nbK * 176;
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int ab = lane; ab < nb32; ab += 32) {
        const int8_t *xs = q8 + ((size_t)ab << 5);
        const float xd = __ldg(d8 + ab);
        const float sv = __ldg(s8 + ab);
        const int bk = ab >> 3, s = ab & 7, g = s >> 1, nib = s & 1;
        const size_t off = (size_t)bk * 176;
#define Q5K_ROW(ROW, ACC)                                                      \
        if (v##ROW) {                                                          \
            const uint8_t *blk = w + (size_t)(r0 + ROW) * rowb + off;          \
            int scv, mv;                                                       \
            k4_scale_min(blk + 4, s, scv, mv);                                 \
            const uint8_t *qh = blk + 16, *qs = blk + 48 + g * 32;             \
            int dot = 0;                                                       \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < 8; ++i) {                                      \
                const uint32_t qw = ld4_u16(qs + i * 4);                       \
                const uint32_t L = nib ? ((qw >> 4) & 0x0F0F0F0Fu)            \
                                       : (qw & 0x0F0F0F0Fu);                   \
                const uint32_t H = (ld4_u16(qh + i * 4) >> s) & 0x01010101u;   \
                dot = __dp4a((int)(L | (H << 4)), *reinterpret_cast<const int *>(xs + i * 4), dot); \
            }                                                                  \
            (ACC) += row_scale(h2f_u16((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)), \
                               scv, xd, dot,                                    \
                               h2f_u16((uint16_t)blk[2] | ((uint16_t)blk[3] << 8)), \
                               mv, sv);                                         \
        }
        Q5K_ROW(0, a0)
        Q5K_ROW(1, a1)
        Q5K_ROW(2, a2)
        Q5K_ROW(3, a3)
#undef Q5K_ROW
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

// ------------------------------------------------------------------ Q6_K
//
// For element e (0..255 within a 256-weight block):
//   g2=e>>7; r=e&127; nibble=r>>6; ql byte = ql[g2*64 + (r&63)];
//   qh group=(r>>5); qh byte = qh[g2*32 + (r&31)]; bits=2*(r>>5);
//   q = (ql_nibble | ((qh_byte>>bits)&3)<<4) - 32;  value = d*sc[e>>4]*q.

__device__ __forceinline__ int q6_w4(const uint8_t *ql, const uint8_t *qh, int e) {
    const int g2 = e >> 7;
    const int r = e & 127;
    const int nib = r >> 6;
    const int j2 = r & 63;
    const int sh = 2 * (r >> 5);
    const int j3 = r & 31;
    const uint32_t qw = ld4_u16(ql + g2 * 64 + j2);
    const uint32_t L = nib ? ((qw >> 4) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
    const uint32_t H = (ld4_u16(qh + g2 * 32 + j3) >> sh) & 0x03030303u;
    const uint32_t t = L | (H << 4);          // 0..63 per byte
    // (t - 32) per byte without cross-byte borrow: force the high bit, subtract,
    // then flip it back. Each byte >= 0x80, so no borrow propagates.
    return (int)(((t | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_q6_k(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                     const float *__restrict__ d8, int n_in, int n_out,
                     float *__restrict__ y) {
    const int nb32 = n_in >> 5, nbK = n_in >> 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const size_t rowb = (size_t)nbK * 210;
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int ab = lane; ab < nb32; ab += 32) {
        const int8_t *xb = q8 + ((size_t)ab << 5);
        const float xd = __ldg(d8 + ab);
        const int bk = ab >> 3, s32 = ab & 7;
        const size_t off = (size_t)bk * 210;
        const int ebase = s32 * 32;
        const int scl = ebase >> 4;
#define Q6K_ROW(ROW, ACC)                                                      \
        if (v##ROW) {                                                          \
            const uint8_t *blk = w + (size_t)(r0 + ROW) * rowb + off;          \
            const uint8_t *ql = blk, *qh = blk + 128;                          \
            const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);    \
            const float dR = h2f_u16((uint16_t)blk[208] | ((uint16_t)blk[209] << 8)) * xd; \
            int dot0 = 0, dot1 = 0;                                            \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < 4; ++t) dot0 += dp4(xb + t * 4, q6_w4(ql, qh, ebase + t * 4)); \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < 4; ++t) dot1 += dp4(xb + 16 + t * 4, q6_w4(ql, qh, ebase + 16 + t * 4)); \
            (ACC) += dR * ((float)sc[scl] * (float)dot0 + (float)sc[scl + 1] * (float)dot1); \
        }
        Q6K_ROW(0, a0)
        Q6K_ROW(1, a1)
        Q6K_ROW(2, a2)
        Q6K_ROW(3, a3)
#undef Q6K_ROW
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

// ------------------------------------------------------------------ IQ4_XS
//
// Per sub-block s (0..7, 32 wts): scale = ((sl nibble)|((sh>>2s)&3)<<4) - 32.
// Element e: s=e>>5; nibble=(e&31)>>4; k=e&15; qs byte = qs[s*16 + k];
// q = kvalues[nibble]; value = d*scale*q.

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_iq4_xs(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                       const float *__restrict__ d8, int n_in, int n_out,
                       float *__restrict__ y) {
    const int nb32 = n_in >> 5, nbK = n_in >> 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const size_t rowb = (size_t)nbK * 136;
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    // Warp-shuffle LUT: lane j holds k_iq4nl[j & 15]. The outer loop is
    // warp-uniform and inactive lanes still run the shuffle (their result is
    // masked at the end), so the collective stays converged even when nb32 < 32.
    const int qlut = k_iq4nl[lane & 15];
    const int iters = (nb32 + 31) >> 5;
    for (int it = 0; it < iters; ++it) {
        const int ab = lane + (it << 5);
        const bool act = ab < nb32;
        const int abv = act ? ab : 0;
        const int8_t *xs = q8 + ((size_t)abv << 5);
        const float xd = __ldg(d8 + abv);
        const int bk = abv >> 3, s = abv & 7;
        const size_t off = (size_t)bk * 136;
#define IQ4_ROW(ROW, ACC)                                                      \
        if (v##ROW) {                                                          \
            const uint8_t *blk = w + (size_t)(r0 + ROW) * rowb + off;          \
            const uint32_t sh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8);    \
            const uint8_t *sl = blk + 4, *qs = blk + 8 + s * 16;               \
            const int lo = (s & 1) ? ((sl[s >> 1] >> 4) & 0xF) : (sl[s >> 1] & 0xF); \
            const int scv = (lo | (((int)((sh >> (2 * s)) & 3)) << 4)) - 32;   \
            const uint32_t w0 = ld4_u16(qs), w1 = ld4_u16(qs + 4);             \
            const uint32_t w2 = ld4_u16(qs + 8), w3 = ld4_u16(qs + 12);        \
            const uint32_t wd[4] = {w0, w1, w2, w3};                           \
            int dot = 0;                                                       \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < 8; ++t) {                                      \
                const uint32_t word = wd[t & 3];                               \
                const int shift = (t & 4) ? 4 : 0;                             \
                int wv = 0;                                                    \
                _Pragma("unroll")                                              \
                for (int k = 0; k < 4; ++k) {                                  \
                    const int q4 = (int)((word >> (8 * k + shift)) & 0xF);     \
                    const int v = __shfl_sync(0xffffffffu, qlut, q4, 16);      \
                    wv |= (v & 0xFF) << (8 * k);                               \
                }                                                              \
                dot += dp4(xs + t * 4, wv);                                    \
            }                                                                  \
            if (act)                                                           \
                (ACC) += h2f_u16((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)) *  \
                         (float)scv * xd * (float)dot;                         \
        }
        IQ4_ROW(0, a0)
        IQ4_ROW(1, a1)
        IQ4_ROW(2, a2)
        IQ4_ROW(3, a3)
#undef IQ4_ROW
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

// ------------------------------------------------------------------ IQ3_S
//
// 110 B / 256 wts: d | qs[64] | qh[8] | signs[32] | scales[4].
// Per 32-weight sub-block c (0..7): idx_j = qs[8c+j] | ((qh[c]>>j & 1)<<8) for
// j=0..7; each iq3s_grid idx packs 4 unsigned weights (1..15); signs[4c..4c+3]
// hold 32 sign bits; scale = 1 + 2*((scales[c>>1] >> (4*(c&1))) & 0xF). The sign
// is applied to the Q8_1 activation (as the AVX2 dot1_iq3_s does) so the uint8
// grid stays the unsigned operand of __dp4a.

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_iq3_s(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                      const float *__restrict__ d8, int n_in, int n_out,
                      float *__restrict__ y) {
    const int nb32 = n_in >> 5, nbK = n_in >> 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const size_t rowb = (size_t)nbK * 110;
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int ab = lane; ab < nb32; ab += 32) {
        const int k = ab >> 3, c = ab & 7;
        const size_t off = (size_t)k * 110;
        const int8_t *xb = q8 + ((size_t)ab << 5);
        const float xd = __ldg(d8 + ab);
#define IQ3S_ROW(ROW, ACC)                                                     \
        if (v##ROW) {                                                          \
            const uint8_t *b = w + (size_t)(r0 + ROW) * rowb + off;            \
            const uint8_t *qs = b + 2, *qh = b + 66, *sgn = b + 74, *scb = b + 106; \
            const uint32_t shb = qh[c];                                        \
            const uint32_t sgnw = (uint32_t)sgn[4*c] | ((uint32_t)sgn[4*c+1] << 8) | \
                                  ((uint32_t)sgn[4*c+2] << 16) | ((uint32_t)sgn[4*c+3] << 24); \
            int dot = 0;                                                       \
            _Pragma("unroll")                                                  \
            for (int j = 0; j < 8; ++j) {                                      \
                const int idx = (int)qs[8*c + j] | (int)(((shb >> j) & 1u) << 8); \
                const uint32_t gw = __ldg(reinterpret_cast<const uint32_t *>(&g_iq3s_grid[idx][0])); \
                const uint32_t qw = *reinterpret_cast<const uint32_t *>(xb + 4*j); \
                const uint32_t sb = (sgnw >> (4*j)) & 0xFu;                    \
                const uint32_t m = ((sb & 1u) * 0xFFu) | (((sb >> 1) & 1u) * 0xFFu << 8) | \
                                   (((sb >> 2) & 1u) * 0xFFu << 16) | (((sb >> 3) & 1u) * 0xFFu << 24); \
                const uint32_t qneg = __vsub4(0u, qw);                         \
                const uint32_t qs2 = (qw & ~m) | (qneg & m);                   \
                dot = __dp4a((int)gw, (int)qs2, dot);                          \
            }                                                                  \
            const int scv = 1 + 2 * ((scb[c >> 1] >> (4 * (c & 1))) & 0xF);    \
            (ACC) += h2f_u16((uint16_t)b[0] | ((uint16_t)b[1] << 8)) *         \
                     (float)scv * xd * (float)dot;                             \
        }
        IQ3S_ROW(0, a0)
        IQ3S_ROW(1, a1)
        IQ3S_ROW(2, a2)
        IQ3S_ROW(3, a3)
#undef IQ3S_ROW
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

// ------------------------------------------------------------------ F32 / BF16

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_f32(const float *__restrict__ w, const float *__restrict__ x,
                    int n_in, int n_out, float *__restrict__ y) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = lane; i < n_in; i += 32) {
        const float xv = __ldg(x + i);
        if (v0) a0 += __ldg(w + (size_t)r0 * n_in + i) * xv;
        if (v1) a1 += __ldg(w + (size_t)(r0 + 1) * n_in + i) * xv;
        if (v2) a2 += __ldg(w + (size_t)(r0 + 2) * n_in + i) * xv;
        if (v3) a3 += __ldg(w + (size_t)(r0 + 3) * n_in + i) * xv;
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gemv_gguf_bf16(const uint16_t *__restrict__ w, const float *__restrict__ x,
                     int n_in, int n_out, float *__restrict__ y) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    const bool v0 = r0 < n_out, v1 = r0 + 1 < n_out, v2 = r0 + 2 < n_out,
               v3 = r0 + 3 < n_out;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = lane; i < n_in; i += 32) {
        const float xv = __ldg(x + i);
        if (v0) a0 += bf16_to_f32(__ldg(w + (size_t)r0 * n_in + i)) * xv;
        if (v1) a1 += bf16_to_f32(__ldg(w + (size_t)(r0 + 1) * n_in + i)) * xv;
        if (v2) a2 += bf16_to_f32(__ldg(w + (size_t)(r0 + 2) * n_in + i)) * xv;
        if (v3) a3 += bf16_to_f32(__ldg(w + (size_t)(r0 + 3) * n_in + i)) * xv;
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        if (v0) y[r0 + 0] = a0;
        if (v1) y[r0 + 1] = a1;
        if (v2) y[r0 + 2] = a2;
        if (v3) y[r0 + 3] = a3;
    }
}

// ------------------------------------------------------------------ QSA deinterleave
//
// Fused q+gate projection is stored per head as [h0_q(HD), h0_gate(HD), …]; split
// into contiguous q[n_heads*HD] and gate[n_heads*HD] so the existing QSA kernels
// (which expect two separate buffers) stay untouched.
extern "C" __global__ void __launch_bounds__(256)
qwen4_qsa_deinterleave_qg(const float *__restrict__ x, float *__restrict__ q,
                          float *__restrict__ gate, int n_heads, int head_dim) {
    const int total = n_heads * head_dim;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += blockDim.x * gridDim.x) {
        const int h = idx / head_dim;
        const int off = idx - h * head_dim;
        q[idx] = x[h * 2 * head_dim + off];
        gate[idx] = x[h * 2 * head_dim + head_dim + off];
    }
}
