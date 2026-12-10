// avx2_iq.h — non-VNNI AVX2 routed-expert dot kernels for the 6 IQ GGUF types
// used by ISTA-DASLab's Qwen4-35B-A3B-GSQ-RCO (IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/
// IQ2_XS/IQ1_M). Included by avx2_moe.c after fp16_to_f32/block_q8_K exist.
//
// Every element->grid/sign/scale mapping was derived and verified bit-exact
// against gguf.quants.dequantize (0.0 max diff over random blocks).
//
// Fast five (IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/IQ2_XS, 99% of routed bytes) reduce to
//   value = d * {1,0.25,0.125} * (1 + 2*sc) * grid_u8 * sign * x
// so a 256-weight super-block is an int32 accumulate of
//   madd_epi16( maddubs_epi16(grid_u8, sign_epi8(x, sign)), (1+2sc)_i16 )
// Index assembly and grid fetch are branchless: 9/10-bit indices via
// cvtepu8/sllv, 32 weights via one vpgatherdd (IQ3) or vpgatherdq (IQ2); signs
// expand from 4 bytes with pshufb+and+cmpeq+or (no table, no setr chains).
// The {1,0.25,0.125} factor is folded once into the final float multiply.

#pragma once
#include "iq_tables.h"

static inline uint16_t iq_ld16(const uint8_t *b, int o) { return (uint16_t)(b[o] | (b[o + 1] << 8)); }
static inline uint32_t iq_ld32(const uint8_t *b, int o) {
    return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8) | ((uint32_t)b[o + 2] << 16) | ((uint32_t)b[o + 3] << 24);
}

static const int8_t iq_ones8[8] = {1, 1, 1, 1, 1, 1, 1, 1};

static inline int32_t iq_dot8(const int8_t *w8, const int8_t *a8) {
    __m128i w = _mm_loadl_epi64((const __m128i *)w8);
    __m128i a = _mm_loadl_epi64((const __m128i *)a8);
    __m256i p = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w), _mm256_cvtepi8_epi16(a));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline int32_t iq_hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* 4 packed sign bytes (bit=1 -> -1) -> 32 int8 lanes of +1/-1 (pshufb/and/cmpeq/or). */
static inline __m256i iq_sign_vec4(uint32_t sb) {
    static const uint8_t shufm[32] = {
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const uint8_t bitsm[32] = {
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    __m256i b = _mm256_set1_epi32((int)sb);
    __m256i shuf = _mm256_shuffle_epi8(b, _mm256_loadu_si256((const __m256i *)shufm));
    __m256i bm = _mm256_loadu_si256((const __m256i *)bitsm);
    __m256i isneg = _mm256_cmpeq_epi8(_mm256_and_si256(shuf, bm), bm);
    return _mm256_or_si256(isneg, _mm256_set1_epi8(1));
}

/* 8 decoded grid indices -> 32 unsigned weight bytes (4 per entry). */
static inline __m256i iq_gather8x4(const int8_t g[][4], __m256i idx) {
    return _mm256_i32gather_epi32((const int *)g, idx, 4);
}
/* 4 decoded grid indices -> 32 unsigned weight bytes (8 per entry). */
static inline __m256i iq_gather4x8(const int8_t g[][8], __m128i idx) {
    return _mm256_i32gather_epi64((const long long *)g, idx, 8);
}

#define IQ_QK 256

/* ---------------------------------------------------------------- IQ3_S (110 B) */
static inline float dot1_iq3_s(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    const __m256i shifts = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i m256 = _mm256_set1_epi32(256);
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 110;
        const float d = fp16_to_f32(iq_ld16(b, 0));
        const uint8_t *qs = b + 2, *qh = b + 66, *sgn = b + 74, *scb = b + 106;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * c)));
            idx = _mm256_or_si256(idx, _mm256_and_si256(
                _mm256_sllv_epi32(_mm256_set1_epi32(qh[c]), shifts), m256));
            const __m256i gv = iq_gather8x4(iq3s_grid, idx);
            uint32_t sb; __builtin_memcpy(&sb, sgn + 4 * c, 4);
            const __m256i xs = _mm256_sign_epi8(
                _mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), iq_sign_vec4(sb));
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
    const __m128i shifts = _mm_setr_epi32(8, 6, 4, 2);
    const __m128i m300 = _mm_set1_epi32(0x300);
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 82;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.125f;
        const uint8_t *qs = b + 2, *sgn = b + 34, *qh = b + 66, *scb = b + 74;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            __m128i idx = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)iq_ld32(qs, 4 * c)));
            idx = _mm_or_si128(idx, _mm_and_si128(
                _mm_sllv_epi32(_mm_set1_epi32(qh[c]), shifts), m300));
            const __m256i gv = iq_gather4x8(iq2s_grid, idx);
            uint32_t sb; __builtin_memcpy(&sb, sgn + 4 * c, 4);
            const __m256i xs = _mm256_sign_epi8(
                _mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), iq_sign_vec4(sb));
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const short lo = (short)(1 + 2 * (scb[c] & 0xF)), hi = (short)(1 + 2 * (scb[c] >> 4));
            const __m256i svec = _mm256_setr_epi16(lo,lo,lo,lo,lo,lo,lo,lo, hi,hi,hi,hi,hi,hi,hi,hi);
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, svec));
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
            const __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * c)));
            const __m256i gv = iq_gather8x4(iq3xxs_grid, idx);
            const uint32_t sw = iq_ld32(sc, 4 * c);
            const uint32_t sb = (uint32_t)ksigns_iq2xs[(sw >> 0) & 0x7F]
                              | ((uint32_t)ksigns_iq2xs[(sw >> 7) & 0x7F] << 8)
                              | ((uint32_t)ksigns_iq2xs[(sw >> 14) & 0x7F] << 16)
                              | ((uint32_t)ksigns_iq2xs[(sw >> 21) & 0x7F] << 24);
            const __m256i xs = _mm256_sign_epi8(
                _mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), iq_sign_vec4(sb));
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
            __m128i idx = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(qs + 2 * 4 * c)));
            idx = _mm_and_si128(idx, _mm_set1_epi32(511));
            const __m256i gv = iq_gather4x8(iq2xs_grid, idx);
            uint16_t q0 = iq_ld16(qs, 8 * c + 0), q1 = iq_ld16(qs, 8 * c + 2),
                     q2 = iq_ld16(qs, 8 * c + 4), q3 = iq_ld16(qs, 8 * c + 6);
            const uint32_t sb = (uint32_t)ksigns_iq2xs[(q0 >> 9) & 0x7F]
                              | ((uint32_t)ksigns_iq2xs[(q1 >> 9) & 0x7F] << 8)
                              | ((uint32_t)ksigns_iq2xs[(q2 >> 9) & 0x7F] << 16)
                              | ((uint32_t)ksigns_iq2xs[(q3 >> 9) & 0x7F] << 24);
            const __m256i xs = _mm256_sign_epi8(
                _mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), iq_sign_vec4(sb));
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const short lo = (short)(1 + 2 * (scb[c] & 0xF)), hi = (short)(1 + 2 * (scb[c] >> 4));
            const __m256i svec = _mm256_setr_epi16(lo,lo,lo,lo,lo,lo,lo,lo, hi,hi,hi,hi,hi,hi,hi,hi);
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, svec));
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
            const __m128i idx = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)even));
            const __m256i gv = iq_gather4x8(iq2xxs_grid, idx);
            const uint32_t sb = (uint32_t)ksigns_iq2xs[(odd >> 0) & 0x7F]
                              | ((uint32_t)ksigns_iq2xs[(odd >> 7) & 0x7F] << 8)
                              | ((uint32_t)ksigns_iq2xs[(odd >> 14) & 0x7F] << 16)
                              | ((uint32_t)ksigns_iq2xs[(odd >> 21) & 0x7F] << 24);
            const __m256i xs = _mm256_sign_epi8(
                _mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c)), iq_sign_vec4(sb));
            const __m256i p16 = _mm256_maddubs_epi16(gv, xs);
            const int scl = (int)((odd >> 28) & 0xF);
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p16, _mm256_set1_epi16((short)(1 + 2 * scl))));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ1_M (56 B) */
// grid values are {-1,0,1}, so sign_epi8(x, grid) == grid*x; the +-0.125 delta is
// a second sign vector (0xFF per group when qh&8) scaled by 0.125. Both share the
// per-16 (1+2*sc) integer scale and one per-block d*x.d float multiply.
static inline float dot1_iq1_m(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    const __m256i ones = _mm256_set1_epi8(1);
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 56;
        const uint8_t *qs = b, *qh = b + 32, *sc = b + 48;
        const uint16_t s0 = iq_ld16(sc, 0), s1 = iq_ld16(sc, 2),
                       s2 = iq_ld16(sc, 4), s3 = iq_ld16(sc, 6);
        const uint16_t dbits = (uint16_t)(((s0 & 0xF000) >> 12) | ((s1 & 0xF000) >> 8) |
                                          ((s2 & 0xF000) >> 4) | (s3 & 0xF000));
        const float d = fp16_to_f32(dbits);
        __m256i ag = _mm256_setzero_si256(), ad = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            int idxv[4]; uint32_t sb = 0;
            for (int i = 0; i < 4; i++) {
                const int g = 4 * c + i;
                const int qhv = (qh[g >> 1] >> (4 * (g & 1))) & 0xFF;
                idxv[i] = qs[g] | ((qhv & 0x07) << 8);
                if (qhv & 0x08) sb |= 0xFFu << (8 * i);
            }
            const __m128i idx = _mm_setr_epi32(idxv[0], idxv[1], idxv[2], idxv[3]);
            const __m256i gv = _mm256_i32gather_epi64((const long long *)iq1s_grid, idx, 8);
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c));
            const int p0 = 2 * c, p1 = 2 * c + 1;
            const uint16_t w0 = iq_ld16(sc, 2 * (p0 >> 2)), w1 = iq_ld16(sc, 2 * (p1 >> 2));
            const short lo = (short)(2 * ((w0 >> (3 * (p0 & 3))) & 7) + 1);
            const short hi = (short)(2 * ((w1 >> (3 * (p1 & 3))) & 7) + 1);
            const __m256i svec = _mm256_setr_epi16(lo,lo,lo,lo,lo,lo,lo,lo, hi,hi,hi,hi,hi,hi,hi,hi);
            ag = _mm256_add_epi32(ag, _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones, _mm256_sign_epi8(xv, gv)), svec));
            ad = _mm256_add_epi32(ad, _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones, _mm256_sign_epi8(xv, iq_sign_vec4(sb))), svec));
        }
        acc += d * x[k].d * ((float)iq_hsum(ag) + 0.125f * (float)iq_hsum(ad));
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
