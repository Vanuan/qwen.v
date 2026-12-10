// avx2_iq.h — non-VNNI AVX2 routed-expert dot kernels for the 6 IQ GGUF types
// used by ISTA-DASLab's Qwen4-35B-A3B-GSQ-RCO (IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/
// IQ2_XS/IQ1_M). Included by avx2_moe.c after fp16_to_f32/block_q8_K exist.
//
// Element->grid/sign/scale mappings were derived and verified bit-exact against
// gguf.quants.dequantize (0.0 max diff over random blocks) before this file.
//
// Fast five (IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/IQ2_XS, 99% of routed bytes): every one
// reduces to   value = d * {1,0.25,0.125} * (1 + 2*sc) * grid_u8 * sign * x,
// so one 256-weight super-block is an int32 accumulate of
//   madd_epi16( maddubs_epi16(grid_u8, signed_x), scale_i16 )
// with sign applied to x (maddubs needs an unsigned first operand) and the
// {1,0.25,0.125} power-of-two folded once into the final float multiply. IQ1_M
// (2 tensors, 1%) keeps its verified per-group path (grid + ±0.125 delta).

#pragma once
#include "iq_tables.h"

static inline uint16_t iq_ld16(const uint8_t *b, int o) { return (uint16_t)(b[o] | (b[o + 1] << 8)); }
static inline uint32_t iq_ld32(const uint8_t *b, int o) {
    return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8) | ((uint32_t)b[o + 2] << 16) | ((uint32_t)b[o + 3] << 24);
}
static inline uint32_t iq_lu32(const void *p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; }
static inline uint64_t iq_lu64(const void *p) { uint64_t v; __builtin_memcpy(&v, p, 8); return v; }

static const int8_t iq_ones8[8] = {1, 1, 1, 1, 1, 1, 1, 1};

static inline int32_t iq_hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}


/* 8 int8 x 8 int8 dot -> int32 (used by the IQ1_M path). */
static inline int32_t iq_dot8(const int8_t *w8, const int8_t *a8) {
    __m128i w = _mm_loadl_epi64((const __m128i *)w8);
    __m128i a = _mm_loadl_epi64((const __m128i *)a8);
    __m256i w16 = _mm256_cvtepi8_epi16(w);
    __m256i a16 = _mm256_cvtepi8_epi16(a);
    __m256i p = _mm256_madd_epi16(w16, a16);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* Assemble 32 unsigned grid bytes from 8 x 4-byte entries (IQ3 grids). */
static inline __m256i iq_grid8x4(const int8_t g[][4], const int idx[8]) {
    return _mm256_setr_epi32((int)iq_lu32(g[idx[0]]), (int)iq_lu32(g[idx[1]]),
                             (int)iq_lu32(g[idx[2]]), (int)iq_lu32(g[idx[3]]),
                             (int)iq_lu32(g[idx[4]]), (int)iq_lu32(g[idx[5]]),
                             (int)iq_lu32(g[idx[6]]), (int)iq_lu32(g[idx[7]]));
}
/* Assemble 32 unsigned grid bytes from 4 x 8-byte entries (IQ2 grids). */
static inline __m256i iq_grid4x8(const int8_t g[][8], const int idx[4]) {
    return _mm256_setr_epi64x((long long)iq_lu64(g[idx[0]]), (long long)iq_lu64(g[idx[1]]),
                              (long long)iq_lu64(g[idx[2]]), (long long)iq_lu64(g[idx[3]]));
}
/* Four sign bytes -> 32 int8 sign lanes (+1 / -1). */
static inline __m256i iq_signvec(uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3) {
    return _mm256_setr_epi64x((long long)iq_lu64(iq_sign_tab[s0]), (long long)iq_lu64(iq_sign_tab[s1]),
                              (long long)iq_lu64(iq_sign_tab[s2]), (long long)iq_lu64(iq_sign_tab[s3]));
}
/* sc0 repeated in the low 8 int16 lanes, sc1 in the high 8. */
static inline __m256i iq_scale16_vec(short s0, short s1) {
    return _mm256_setr_epi16(s0, s0, s0, s0, s0, s0, s0, s0,
                             s1, s1, s1, s1, s1, s1, s1, s1);
}

#define IQ_QK 256

/* ---------------------------------------------------------------- IQ3_S (110 B) */
static inline float dot1_iq3_s(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 110;
        const float d = fp16_to_f32(iq_ld16(b, 0));
        const uint8_t *qs = b + 2, *qh = b + 66, *sgn = b + 74, *scb = b + 106;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            int idx[8];
            for (int i = 0; i < 8; i++) idx[i] = qs[8 * c + i] | (((qh[c] >> i) & 1) << 8);
            const __m256i gv = iq_grid8x4(iq3s_grid, idx);
            const __m256i sv = iq_signvec(sgn[4 * c], sgn[4 * c + 1], sgn[4 * c + 2], sgn[4 * c + 3]);
            const __m256i xs = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), sv);
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const int sc = (scb[c >> 1] >> (4 * (c & 1))) & 0xF;
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)(1 + 2 * sc))));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_S (82 B) */
static inline float dot1_iq2_s(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 82;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.125f;
        const uint8_t *qs = b + 2, *sgn = b + 34, *qh = b + 66, *scb = b + 74;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            int idx[4];
            for (int i = 0; i < 4; i++) idx[i] = qs[4 * c + i] | (((qh[c] >> (2 * i)) & 3) << 8);
            const __m256i gv = iq_grid4x8(iq2s_grid, idx);
            const __m256i sv = iq_signvec(sgn[4 * c], sgn[4 * c + 1], sgn[4 * c + 2], sgn[4 * c + 3]);
            const __m256i xs = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), sv);
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const short lo = (short)(1 + 2 * (scb[c] & 0xF)), hi = (short)(1 + 2 * (scb[c] >> 4));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, iq_scale16_vec(lo, hi)));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ3_XXS (98 B) */
static inline float dot1_iq3_xxs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 98;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.25f;
        const uint8_t *qs = b + 2, *sc = b + 66;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            int idx[8];
            for (int i = 0; i < 8; i++) idx[i] = qs[8 * c + i];
            const __m256i gv = iq_grid8x4(iq3xxs_grid, idx);
            const uint32_t sw = iq_ld32(sc, 4 * c);
            const __m256i sv = iq_signvec(ksigns_iq2xs[(sw >> 0) & 0x7F], ksigns_iq2xs[(sw >> 7) & 0x7F],
                                          ksigns_iq2xs[(sw >> 14) & 0x7F], ksigns_iq2xs[(sw >> 21) & 0x7F]);
            const __m256i xs = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), sv);
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const int scl = (int)((sw >> 28) & 0xF);
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)(1 + 2 * scl))));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_XS (74 B) */
static inline float dot1_iq2_xs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 74;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.125f;
        const uint8_t *qs = b + 2, *scb = b + 66;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            uint16_t qw[4];
            int idx[4];
            for (int i = 0; i < 4; i++) { qw[i] = iq_ld16(qs, 2 * (4 * c + i)); idx[i] = qw[i] & 511; }
            const __m256i gv = iq_grid4x8(iq2xs_grid, idx);
            const __m256i sv = iq_signvec(ksigns_iq2xs[(qw[0] >> 9) & 0x7F], ksigns_iq2xs[(qw[1] >> 9) & 0x7F],
                                          ksigns_iq2xs[(qw[2] >> 9) & 0x7F], ksigns_iq2xs[(qw[3] >> 9) & 0x7F]);
            const __m256i xs = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), sv);
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const short lo = (short)(1 + 2 * (scb[c] & 0xF)), hi = (short)(1 + 2 * (scb[c] >> 4));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, iq_scale16_vec(lo, hi)));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_XXS (66 B) */
static inline float dot1_iq2_xxs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 66;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.125f;
        const uint8_t *qs = b + 2;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            const uint32_t even = iq_ld32(qs, 8 * c);
            const uint32_t odd = iq_ld32(qs, 8 * c + 4);
            int idx[4];
            for (int i = 0; i < 4; i++) idx[i] = (even >> (8 * i)) & 0xFF;
            const __m256i gv = iq_grid4x8(iq2xxs_grid, idx);
            const __m256i sv = iq_signvec(ksigns_iq2xs[(odd >> 0) & 0x7F], ksigns_iq2xs[(odd >> 7) & 0x7F],
                                          ksigns_iq2xs[(odd >> 14) & 0x7F], ksigns_iq2xs[(odd >> 21) & 0x7F]);
            const __m256i xs = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), sv);
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const int scl = (int)((odd >> 28) & 0xF);
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)(1 + 2 * scl))));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ1_M (56 B) */
static inline float dot1_iq1_m(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 56;
        const uint8_t *qs = b, *qh = b + 32;
        const uint8_t *sc = b + 48;
        const uint16_t s0 = iq_ld16(sc, 0), s1 = iq_ld16(sc, 2),
                       s2 = iq_ld16(sc, 4), s3 = iq_ld16(sc, 6);
        const uint16_t dbits = (uint16_t)(((s0 & 0xF000) >> 12) | ((s1 & 0xF000) >> 8) |
                                          ((s2 & 0xF000) >> 4) | (s3 & 0xF000));
        const float d = fp16_to_f32(dbits);
        float bacc = 0.0f;
        for (int g = 0; g < 32; g++) {
            const int qhv = (qh[g >> 1] >> (4 * (g & 1))) & 0xFF;
            const int idx = qs[g] | ((qhv & 0x07) << 8);
            const int8_t *gr = iq1s_grid[idx & 2047];
            const int dot = iq_dot8(gr, x[k].qs + g * 8);
            const int sum = iq_dot8(iq_ones8, x[k].qs + g * 8);
            const float delta = (qhv & 0x08) ? -0.125f : 0.125f;
            const int sidx = g >> 1;
            const int s3b = (iq_ld16(sc, 2 * (sidx >> 2)) >> (3 * (sidx & 3))) & 0x07;
            bacc += d * (float)(2 * s3b + 1) * ((float)dot + delta * (float)sum);
        }
        acc += bacc * x[k].d;
    }
    return acc;
}

/* ---------------------------------------------------------------- dispatch */

static inline float avx2_moe_dot_iq(int type, const void *w, const block_q8_K *x, int nb) {
    switch (type) {
        case 21: return dot1_iq3_s(w, x, nb);
        case 22: return dot1_iq2_s(w, x, nb);
        case 18: return dot1_iq3_xxs(w, x, nb);
        case 17: return dot1_iq2_xs(w, x, nb);
        case 16: return dot1_iq2_xxs(w, x, nb);
        case 29: return dot1_iq1_m(w, x, nb);
        default: return 0.0f;
    }
}

static inline int iq_block_bytes(int type) {
    switch (type) {
        case 21: return 110; case 22: return 82; case 18: return 98;
        case 17: return 74;  case 16: return 66; case 29: return 56;
        default: return 0;
    }
}
