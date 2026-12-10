// avx2_iq.h — non-VNNI AVX2 routed-expert dot kernels for the 6 IQ GGUF types
// used by ISTA-DASLab's Qwen4-35B-A3B-GSQ-RCO (IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/
// IQ2_XS/IQ1_M). Included by avx2_moe.c after fp16_to_f32/block_q8_K exist.
//
// Every element->grid/sign/scale mapping here was derived and verified bit-exact
// against gguf.quants.dequantize before this file was written (0.0 max diff over
// random blocks). Each type decodes one 8-element group into eight signed int8
// weights, then a shared AVX2 dot8 accumulates against the Q8_K int8 activations;
// the per-group float scale is applied once, and the Q8_K block scale x->d once
// per 256 weights.

#pragma once
#include "iq_tables.h"

static inline uint16_t iq_ld16(const uint8_t *b, int o) { return (uint16_t)(b[o] | (b[o + 1] << 8)); }
static inline uint32_t iq_ld32(const uint8_t *b, int o) {
    return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8) | ((uint32_t)b[o + 2] << 16) | ((uint32_t)b[o + 3] << 24);
}

static const int8_t iq_ones8[8] = {1, 1, 1, 1, 1, 1, 1, 1};

/* 8 int8 x 8 int8 dot -> int32 (widening; no VNNI). */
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

/* grid bytes (non-negative) x sign byte -> signed int8 into w8[8]. */
static inline void iq_signed8(int8_t out[8], const int8_t *grid8, uint8_t sign_bits) {
    __m128i g = _mm_loadl_epi64((const __m128i *)grid8);
    __m128i s = _mm_loadl_epi64((const __m128i *)iq_sign_tab[sign_bits]);
    _mm_storel_epi64((__m128i *)out, _mm_sign_epi8(g, s));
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
        float bacc = 0.0f;
        for (int g = 0; g < 32; g++) {
            int8_t g8[8], w8[8];
            for (int h = 0; h < 2; h++) {
                const int g4 = 2 * g + h;
                const int idx = qs[g4] | (((qh[g4 >> 3] >> (g4 & 7)) & 1) << 8);
                const int8_t *gr = iq3s_grid[idx & 511];
                g8[h * 4 + 0] = gr[0]; g8[h * 4 + 1] = gr[1];
                g8[h * 4 + 2] = gr[2]; g8[h * 4 + 3] = gr[3];
            }
            iq_signed8(w8, g8, sgn[g]);
            const int sc = (scb[(g >> 2) >> 1] >> (((g >> 2) & 1) * 4)) & 0xF; /* e/32 = g/4 */
            bacc += d * (float)(1 + 2 * sc) * (float)iq_dot8(w8, x[k].qs + g * 8);
        }
        acc += bacc * x[k].d;
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_S (82 B) */
static inline float dot1_iq2_s(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 82;
        const float d = fp16_to_f32(iq_ld16(b, 0));
        const uint8_t *qs = b + 2, *sgn = b + 34, *qh = b + 66, *scb = b + 74;
        float bacc = 0.0f;
        for (int g = 0; g < 32; g++) {
            const int idx = qs[g] | (((qh[g >> 2] >> (2 * (g & 3))) & 3) << 8);
            int8_t w8[8];
            iq_signed8(w8, iq2s_grid[idx & 1023], sgn[g]);
            const int sc = (scb[(g >> 1) >> 1] >> (((g >> 1) & 1) * 4)) & 0xF; /* e/16 = g/2 */
            bacc += d * (0.5f + (float)sc) * 0.25f * (float)iq_dot8(w8, x[k].qs + g * 8);
        }
        acc += bacc * x[k].d;
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ3_XXS (98 B) */
static inline float dot1_iq3_xxs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 98;
        const float d = fp16_to_f32(iq_ld16(b, 0));
        const uint8_t *qs = b + 2, *sc = b + 66;
        float bacc = 0.0f;
        for (int g = 0; g < 32; g++) {
            int8_t g8[8], w8[8];
            for (int h = 0; h < 2; h++) {
                const int8_t *gr = iq3xxs_grid[qs[2 * g + h]];
                g8[h * 4 + 0] = gr[0]; g8[h * 4 + 1] = gr[1];
                g8[h * 4 + 2] = gr[2]; g8[h * 4 + 3] = gr[3];
            }
            const uint32_t sw = iq_ld32(sc, 4 * (g >> 2));
            const uint8_t sb = ksigns_iq2xs[(sw >> (7 * (g & 3))) & 0x7F];
            iq_signed8(w8, g8, sb);
            const int scl = (int)((sw >> 28) & 0xF);
            bacc += d * (0.5f + (float)scl) * 0.5f * (float)iq_dot8(w8, x[k].qs + g * 8);
        }
        acc += bacc * x[k].d;
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_XS (74 B) */
static inline float dot1_iq2_xs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 74;
        const float d = fp16_to_f32(iq_ld16(b, 0));
        const uint8_t *qs = b + 2, *scb = b + 66;
        float bacc = 0.0f;
        for (int g = 0; g < 32; g++) {
            const uint16_t qsw = iq_ld16(qs, 2 * g);
            int8_t w8[8];
            iq_signed8(w8, iq2xs_grid[qsw & 511], ksigns_iq2xs[(qsw >> 9) & 0x7F]);
            const int sc = (scb[(g >> 1) >> 1] >> (((g >> 1) & 1) * 4)) & 0xF;
            bacc += d * (0.5f + (float)sc) * 0.25f * (float)iq_dot8(w8, x[k].qs + g * 8);
        }
        acc += bacc * x[k].d;
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_XXS (66 B) */
static inline float dot1_iq2_xxs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 66;
        const float d = fp16_to_f32(iq_ld16(b, 0));
        const uint8_t *qs = b + 2;
        float bacc = 0.0f;
        for (int g = 0; g < 32; g++) {
            const int j = g >> 2;
            const uint32_t even = iq_ld32(qs, 8 * j);           /* w[2j]   */
            const uint32_t odd = iq_ld32(qs, 8 * j + 4);        /* w[2j+1] */
            const int idx = (even >> (8 * (g & 3))) & 0xFF;
            int8_t w8[8];
            iq_signed8(w8, iq2xxs_grid[idx], ksigns_iq2xs[(odd >> (7 * (g & 3))) & 0x7F]);
            const int sc = (int)((odd >> 28) & 0xF);
            bacc += d * (0.5f + (float)sc) * 0.25f * (float)iq_dot8(w8, x[k].qs + g * 8);
        }
        acc += bacc * x[k].d;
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
        /* d is packed across the top nibble of the four uint16 scale words. */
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
            /* dl uses scale index e/16 = g/2 -> word (g/2)/4, shift 3*((g/2)%4) */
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
