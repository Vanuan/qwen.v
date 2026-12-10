/*
 * avx2_moe.c — persistent AVX2 worker pool for the routed-expert path.
 *
 * One layer = 8 experts x {gate, up, down}. The pool does exactly that and
 * nothing else; there is no cache, no eviction and no expert selection here.
 *
 * Activations arrive already quantised to Q8_1 in the dispatch packet (planar:
 * xq[], d[], s[]), so the CPU never re-quantises them and the GPU/CPU rounding
 * paths cannot disagree. Only `mid` is quantised here, because only here does
 * it exist.
 *
 * Synchronisation is generation-tagged, so barriers never need resetting:
 *   p1_total counts every thread once per generation -> target gen * n
 *   p2_total counts every worker once per generation -> target gen * (n-1)
 * A late increment from generation N therefore cannot corrupt N+1.
 *
 * Barrier waits are bounded; a stall poisons the pool and returns E_TIMEOUT
 * instead of hanging. The idle wait between tokens is unbounded by design.
 */

#define _GNU_SOURCE
#include "avx2_moe.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_THREADS 32

/* ---- CPU affinity ------------------------------------------------------
 * Keep the workers on distinct physical cores: with SMT, CFS happily places
 * two of the six workers on the two threads of one core, which halves the
 * unpack throughput of that pair and shows up as a 20-40% spread between
 * runs. The map comes from each cpu's `thread_siblings_list`; containers with
 * a restricted cpuset simply leave entries unpinned.
 *
 * OFF by default: on a shared laptop with unrelated load, pinning measured
 * 6-10% slower than letting CFS migrate workers off busy cores. Set
 * QWEN4_MOE_AFFINITY=1 for dedicated benchmark runs. */
static int sibling_first_cpu(int cpu) {
    char path[160];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char buf[192];
    char *ok = fgets(buf, sizeof(buf), f);
    fclose(f);
    if (!ok) return -1;
    return (int)strtol(buf, NULL, 10);
}

static int physical_cpus(int *out, int max) {
    const int ncpu = (int)sysconf(_SC_NPROCESSORS_CONF);
    int n = 0;
    for (int cpu = 0; cpu < ncpu && n < max; cpu++)
        if (sibling_first_cpu(cpu) == cpu) out[n++] = cpu;
    return n;
}

static void pin_to_cpu(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

/* Phase timing for the Q3_K path. Compiled out of the shipped object; the
 * standalone bench builds with -DQWEN4_MOE_PROFILE to split the token into
 * activation conversion, the two dot phases and the barrier/quantise gap.
 * Each thread owns its row, so no atomics. */
#ifdef QWEN4_MOE_PROFILE
#include <stdio.h>
static uint64_t prof_ns[MAX_THREADS][4];
static inline uint64_t prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
#define PROF_T0()        uint64_t _p0 = prof_now()
#define PROF_ADD(t, b)   (prof_ns[(t)][(b)] += prof_now() - _p0)
void avx2_moe_profile_dump(int n_threads, int tokens) {
    static const char *names[4] = {"convert", "phase1", "barrier+quant", "phase2"};
    for (int b = 0; b < 4; b++) {
        uint64_t sum = 0;
        for (int t = 0; t < n_threads; t++) sum += prof_ns[t][b];
        /* bucket 0 is recorded by the caller only; 1..3 by every worker. */
        const double div = (b == 0) ? 1.0 : (double)n_threads;
        printf("PROF %-14s %7.2f ms/token\n", names[b],
               (double)sum / div / (double)tokens / 1e6);
    }
}
#else
#define PROF_T0()        ((void)0)
#define PROF_ADD(t, b)   ((void)0)
#endif

typedef struct {
    qwen4_quant_t quant;
    const uint8_t *layer_base;
    const MoeDispatchPacket *pkt;
    float *y_delta;
    int n_active; /* number of routed experts to evaluate (1..QWEN4_TOP_K) */
    /* GGUF split-projection (job_kind 3): three tensors with per-type strides. */
    const void *iq_gate; int iq_gt;
    const void *iq_up;   int iq_ut;
    const void *iq_down; int iq_dt;
} layer_job_t;

typedef struct {
    atomic_uint_fast64_t v;
    uint8_t _pad[56];
} ready_slot;

_Static_assert(sizeof(ready_slot) == 64, "ready slots must own a cache line");

struct avx2_moe_pool {
    int n_threads; /* includes the calling thread */
    pthread_t threads[MAX_THREADS];

    _Alignas(64) atomic_uint_fast64_t gen;
    _Alignas(64) atomic_int stop;
    _Alignas(64) atomic_int fatal;
    _Alignas(64) atomic_int poisoned;
    _Alignas(64) atomic_uint_fast64_t p1_total;
    _Alignas(64) atomic_uint_fast64_t p2_total;

    _Alignas(64) ready_slot ready[QWEN4_TOP_K];

    layer_job_t job;
    	int job_kind; /* 0 = MoE layer, 1 = staging copy */
    	void *copy_dst;
    	const void *copy_src;
    	size_t copy_n;
    	int copy_nt;
    	int copy_threads; /* active slices for a copy job (<= n_threads; 0 == all) */

    int cpu_of[MAX_THREADS]; /* -1 = leave the thread where CFS puts it */

    /* scratch; nothing is allocated once the pool exists */
    _Alignas(64) int8_t xq[QWEN4_D_MODEL];
    _Alignas(64) float xd[QWEN4_D_MODEL / 32u];
    _Alignas(64) float xs[QWEN4_D_MODEL / 32u];

    _Alignas(64) float mid[QWEN4_TOP_K][QWEN4_D_FF];
    _Alignas(64) int8_t midq[QWEN4_TOP_K][QWEN4_D_FF];
    _Alignas(64) float midd[QWEN4_TOP_K][QWEN4_D_FF / 32u];
    _Alignas(64) float mids[QWEN4_TOP_K][QWEN4_D_FF / 32u];

    /* Q3_K activations: one 256-weight super-block group each */
    _Alignas(64) block_q8_K xk[QWEN4_D_MODEL / 256u];
    _Alignas(64) block_q8_K midk[QWEN4_TOP_K][QWEN4_D_FF / 256u];

    /* FP32 staging for the Q8_1 -> Q8_K conversion (Q3_K path) */
    _Alignas(64) float xf[QWEN4_D_MODEL];

    /* ---- chunked prefill scratch (one expert's token bucket at a time) ---- */
    _Alignas(64) atomic_int bar_cnt;
    _Alignas(64) atomic_int bar_gen;
    const MoeDispatchPacket *ck_pkts;
    const uint8_t *ck_layer;
    float *ck_y;          /* [n_tok][D_MODEL] */
    int ck_n;
    int ck_count[QWEN4_N_EXPERTS];   /* tokens routed to each expert */
    int ck_start[QWEN4_N_EXPERTS + 1];
    int ck_tok[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K];
    int ck_rank[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K];
    float ck_tw[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K];
    _Alignas(64) int8_t ck_xq[QWEN4_MOE_CHUNK_MAX][QWEN4_D_MODEL];
    _Alignas(64) float ck_xd[QWEN4_MOE_CHUNK_MAX][QWEN4_D_MODEL / 32u];
    _Alignas(64) float ck_xs[QWEN4_MOE_CHUNK_MAX][QWEN4_D_MODEL / 32u];
    _Alignas(64) block_q8_K ck_xk[QWEN4_MOE_CHUNK_MAX][QWEN4_D_MODEL / 256u];
    /* per-(token, rank) mid and raw down, so the final reduction can rebuild
     * each token's sum in top-k rank order (bit-identical to the per-token
     * path, which fuses weight*down into y in rank order). */
    _Alignas(64) float ck_mid[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K][QWEN4_D_FF];
    _Alignas(64) block_q8_K ck_midk[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K][QWEN4_D_FF / 256u];
    _Alignas(64) int8_t ck_midq[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K][QWEN4_D_FF];
    _Alignas(64) float ck_midd[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K][QWEN4_D_FF / 32u];
    _Alignas(64) float ck_mids[QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K][QWEN4_D_FF / 32u];
    float *ck_partial; /* [chunk*TOP_K][D_MODEL] raw down, allocated once */
};

/* ---------------------------------------------------------------- helpers */

static inline float fp16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

static inline float silu_f32(float x) { return x / (1.0f + expf(-x)); }

#include "avx2_iq.h"

/* Public GBUF GGUF dispatch entry points (used by the model loader + tests). */
float avx2_moe_dot_iq_pub(int type, const void *w, const block_q8_K *x, int nb) {
    return avx2_moe_dot_iq(type, w, x, nb);
}

int avx2_moe_iq_block_bytes(int type) { return iq_block_bytes(type); }

/* Split-projection GGUF MoE layer: GGUF stores ffn_{gate,up}_exps [256,512,2048]
 * and ffn_down_exps [256,2048,512] as three separate 3D tensors, each with its
 * own ggml_type. Serial reference implementation over the pool's scratch (no
 * heap); the per-tensor stride is derived from the type's block size. */
static void run_slice(avx2_moe_pool_t *p, int tid, uint64_t gen);
static int wait_ge(atomic_uint_fast64_t *a, uint64_t target, atomic_int *fatal);

int avx2_moe_layer_gguf(avx2_moe_pool_t *pool, const MoeDispatchPacket *pkt,
                        const void *gate, int gate_t,
                        const void *up, int up_t,
                        const void *down, int down_t, float *y) {
    avx2_moe_pool_t *p = pool;
    if (!p) return QWEN4_MOE_E_ARG;
    if (iq_block_bytes(gate_t) <= 0 || iq_block_bytes(up_t) <= 0 || iq_block_bytes(down_t) <= 0)
        return QWEN4_MOE_E_ARG;

    if (atomic_load_explicit(&p->poisoned, memory_order_relaxed)) return QWEN4_MOE_E_TIMEOUT;

    for (int i = 0; i < QWEN4_D_MODEL; i++) p->xf[i] = pkt->d8[i >> 5] * (float)pkt->x_q8[i];
    avx2_moe_quantize_q8_k(p->xf, QWEN4_D_MODEL, p->xk);

    p->job_kind = 3;
    p->job.pkt = pkt;
    p->job.y_delta = y;
    p->job.n_active = QWEN4_TOP_K;
    p->job.iq_gate = gate; p->job.iq_gt = gate_t;
    p->job.iq_up = up;     p->job.iq_ut = up_t;
    p->job.iq_down = down; p->job.iq_dt = down_t;

    atomic_store_explicit(&p->fatal, 0, memory_order_relaxed);
    const uint64_t gen = atomic_load_explicit(&p->gen, memory_order_relaxed) + 1;
    atomic_store_explicit(&p->gen, gen, memory_order_release);

    run_slice(p, 0, gen);

    if (atomic_load_explicit(&p->fatal, memory_order_relaxed)) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    if (wait_ge(&p->p2_total, gen * (uint64_t)(p->n_threads - 1), &p->fatal) != 0) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    return QWEN4_MOE_OK;
}

static inline int32_t hsum_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float hmax_ps_256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline __m128i pack_16x_i32_to_i8(__m256i i0, __m256i i1) {
    __m256i p = _mm256_packs_epi32(i0, i1);
    p = _mm256_permute4x64_epi64(p, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm_packs_epi16(_mm256_castsi256_si128(p),
                           _mm256_extracti128_si256(p, 1));
}

/* Bounded acquire-wait on a monotonic counter. */
static int wait_ge(atomic_uint_fast64_t *a, uint64_t target, atomic_int *fatal) {
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t spins = 0;

    for (;;) {
        if (atomic_load_explicit(a, memory_order_acquire) >= target) return 0;
        if (atomic_load_explicit(fatal, memory_order_relaxed)) return -1;
        if ((spins & 0xFF) == 0) {
            clock_gettime(CLOCK_MONOTONIC, &t);
            long ms = (t.tv_sec - t0.tv_sec) * 1000L +
                      (t.tv_nsec - t0.tv_nsec) / 1000000L;
            if (ms > QWEN4_MOE_SPIN_TIMEOUT_MS) {
                atomic_store_explicit(fatal, 1, memory_order_relaxed);
                return -1;
            }
        }
        _mm_pause();
        if (++spins > 4096) sched_yield();
    }
}

static inline void tile_range(int tiles, int n, int tid, int *t0, int *t1) {
    const int base = tiles / n, rem = tiles % n;
    *t0 = tid * base + (tid < rem ? tid : rem);
    *t1 = *t0 + base + (tid < rem ? 1 : 0);
}

/* ------------------------------------------------------------- quantisers */

void avx2_moe_quantize_q8_1(const float *restrict x, int n,
                            int8_t *restrict q, float *restrict d,
                            float *restrict s) {
    const int nb = n / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);

    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32;
        __m256 v0 = _mm256_loadu_ps(xb + 0);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0),
                                   _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2),
                                   _mm256_andnot_ps(sign_mask, v3));
        const float amax = hmax_ps_256(_mm256_max_ps(m01, m23));

        if (amax == 0.0f) {
            d[b] = 0.0f;
            s[b] = 0.0f;
            memset(q + (size_t)b * 32, 0, 32);
            continue;
        }

        const float db = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);

        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

        const int32_t sum = hsum_epi32_256(_mm256_add_epi32(
            _mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));

        d[b] = db;
        s[b] = db * (float)sum; /* ggml Q8_1 convention: d * sum(q) */
        _mm_storeu_si128((__m128i *)(q + (size_t)b * 32), pack_16x_i32_to_i8(i0, i1));
        _mm_storeu_si128((__m128i *)(q + (size_t)b * 32 + 16), pack_16x_i32_to_i8(i2, i3));
    }
}

void avx2_moe_pack_from_f32(const float *x, const uint16_t *expert_id,
                            const float *weight, MoeDispatchPacket *pkt) {
    avx2_moe_quantize_q8_1(x, QWEN4_D_MODEL, pkt->x_q8, pkt->d8, pkt->s8);
    memcpy(pkt->expert_id, expert_id, sizeof(pkt->expert_id));
    memcpy(pkt->weight, weight, sizeof(pkt->weight));
}

void avx2_moe_dequant_q4_0(const block_q4_0 *b, float *out, int n) {
    for (int i = 0; i < n / 32; i++) {
        const float d = fp16_to_f32(b[i].d);
        for (int j = 0; j < 16; j++) {
            out[i * 32 + j] = d * (float)((int)(b[i].qs[j] & 0x0Fu) - 8);
            out[i * 32 + j + 16] = d * (float)((int)(b[i].qs[j] >> 4) - 8);
        }
    }
}

/* ggml dequantize_row_q3_K, byte for byte. */
static inline void unpack_q3k_scales(const uint8_t scales[12], int8_t out[16]) {
    uint32_t aux[4];
    memcpy(aux, scales, 12);
    const uint32_t tmp = aux[2];
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;

    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

    const uint8_t *b = (const uint8_t *)aux;
    for (int i = 0; i < 16; i++) out[i] = (int8_t)((int)b[i] - 32);
}

void avx2_moe_dequant_q3_k(const block_q3_K *w, float *out, int n) {
    const int nb = n / 256;
    for (int k = 0; k < nb; k++) {
        const block_q3_K *b = &w[k];
        int8_t sc[16];
        unpack_q3k_scales(b->scales, sc);
        const float d = fp16_to_f32(b->d);
        for (int c = 0; c < 8; c++) {
            const int g = c >> 2, j = c & 3, shift = 2 * j;
            for (int lane = 0; lane < 2; lane++) {
                const int s = 2 * c + lane;
                const float dl = d * (float)sc[s];
                for (int l = 0; l < 16; l++) {
                    const int u = ((b->qs[g * 32 + lane * 16 + l] >> shift) & 3) |
                                  (((b->hmask[lane * 16 + l] >> c) & 1) << 2);
                    out[k * 256 + c * 32 + lane * 16 + l] = dl * (float)(u - 4);
                }
            }
        }
    }
}

/* Q8_K from FP32: one scale per 256 weights plus 16 sub-block sums. */
void avx2_moe_quantize_q8_k(const float *restrict x, int n, block_q8_K *restrict out) {
    const int nb = n / 256;
    for (int k = 0; k < nb; k++) {
        const float *xb = x + (size_t)k * 256;
        float amax = 0.0f;
        for (int i = 0; i < 256; i++) {
            const float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        block_q8_K *o = &out[k];
        if (amax == 0.0f) {
            memset(o, 0, sizeof(*o));
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        o->d = d;
        for (int s = 0; s < 16; s++) {
            int sum = 0;
            for (int i = 0; i < 16; i++) {
                int v = (int)nearbyintf(xb[s * 16 + i] * id);
                v = v > 127 ? 127 : (v < -128 ? -128 : v);
                o->qs[s * 16 + i] = (int8_t)v;
                sum += v;
            }
            o->bsums[s] = (int16_t)sum;
        }
    }
}

/* ---------------------------------------------------------------- kernel */

/* Four output rows per pass. Q4_0 nibbles are unsigned [0,15] and activations
 * are signed, so maddubs needs no abs/sign fixup; the +8 bias is removed once
 * per block through the precomputed s8. */
static inline __m128 dot4_q4_0(const block_q4_0 *restrict w0,
                               const block_q4_0 *restrict w1,
                               const block_q4_0 *restrict w2,
                               const block_q4_0 *restrict w3,
                               const int8_t *restrict xq,
                               const float *restrict xd,
                               const float *restrict xs,
                               int nb) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i ones_16 = _mm256_set1_epi16(1);
    __m128 acc4 = _mm_setzero_ps();

    for (int k = 0; k < nb; k++) {
        const __m256i vx = _mm256_loadu_si256((const __m256i *)(xq + (size_t)k * 32));

        __m128i r0 = _mm_loadu_si128((const __m128i *)w0[k].qs);
        __m128i r1 = _mm_loadu_si128((const __m128i *)w1[k].qs);
        __m128i r2 = _mm_loadu_si128((const __m128i *)w2[k].qs);
        __m128i r3 = _mm_loadu_si128((const __m128i *)w3[k].qs);

        __m256i u0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), mask_0f);
        __m256i u1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), mask_0f);
        __m256i u2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), mask_0f);
        __m256i u3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), mask_0f);

        /* |pair| <= 2*15*127 = 3810, safely inside int16 */
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, vx), ones_16);
        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, vx), ones_16);
        __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, vx), ones_16);
        __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, vx), ones_16);

        __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1),
                                          _mm256_hadd_epi32(p2, p3));
        __m128i dots4 = _mm_add_epi32(_mm256_castsi256_si128(h0123),
                                      _mm256_extracti128_si256(h0123, 1));

        __m128i dw_h = _mm_set_epi16(0, 0, 0, 0,
                                     (short)w3[k].d, (short)w2[k].d,
                                     (short)w1[k].d, (short)w0[k].d);
        __m128 dw = _mm_cvtph_ps(dw_h);
        __m128 term = _mm_fmsub_ps(_mm_cvtepi32_ps(dots4),
                                   _mm_set1_ps(xd[k]),
                                   _mm_set1_ps(8.0f * xs[k]));
        acc4 = _mm_fmadd_ps(dw, term, acc4);
    }
    return acc4;
}

static inline int32_t hsum_epi32_128(__m128i v) {
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

/* Byte masks for `_mm256_shuffle_epi8` over a 128-bit lane holding 8 int16
 * scales: chunk c needs sc[2c'] on the low eight int16 lanes and sc[2c'+1] on
 * the high eight, where c' = c & 3 picks the half of the super-block. The two
 * 16-byte halves of the mask select from the low and high lanes of the source.
 * Widening to int16 first is what makes negative scales work: replicating
 * bytes would build 0xFBFB instead of -5. */
static const uint8_t q3k_svec_mask[4][32] = {
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3}, /* c'=0 */
    {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7}, /* c'=1 */
    {8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
     10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11}, /* c'=2 */
    {12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
     14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15}, /* c'=3 */
};

/* The 16 sub-block scales as int16, in sub-block order. */
static inline __m256i q3k_scales16(const uint8_t scales[12]) {
    uint32_t aux[4];
    memcpy(aux, scales, 12);
    const uint32_t tmp = aux[2];
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;

    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

    const __m128i v =
        _mm_sub_epi8(_mm_loadu_si128((const __m128i *)aux), _mm_set1_epi8(32));
    return _mm256_cvtepi8_epi16(v);
}

/* One 256-weight super-block, fully in int32:
 *   total = sum_s sc[s] * dot16(x, u_s)  -  4 * sum_s sc[s] * bsum_s
 * The sub-block scales enter as 16-bit multipliers (madd_epi16), so a block is
 * one horizontal sum and one float multiply instead of eight float vector
 * builds (`_mm256_set_ps` of eight scalars each) per block. */
static inline int32_t q3k_block_i32(const block_q3_K *restrict w,
                                    const block_q8_K *restrict x) {
    const __m256i sv16 = q3k_scales16(w->scales);
    const __m256i svA = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(sv16));
    const __m256i svB = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(sv16, 1));
    const __m256i hm = _mm256_loadu_si256((const __m256i *)w->hmask);
    const __m256i q0 = _mm256_loadu_si256((const __m256i *)w->qs);
    const __m256i q1 = _mm256_loadu_si256((const __m256i *)(w->qs + 32));
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m04 = _mm256_set1_epi8(0x04);
    __m256i acc = _mm256_setzero_si256();

#pragma GCC unroll 8
    for (int c = 0; c < 8; c++) {
        const __m256i qb = (c < 4) ? q0 : q1;
        const __m256i vx = _mm256_loadu_si256((const __m256i *)(x->qs + c * 32));
        /* low 2 bits: byte-wise shift, then mask */
        const __m256i low2 = _mm256_and_si256(_mm256_srli_epi16(qb, (c & 3) * 2), m03);
        /* bit c of hmask -> bit 2 of each byte (2 ops; the 0x04 mask wipes the
         * bits a 16-bit shift carries across the byte boundary) */
        const __m256i hb = (c >= 2) ? _mm256_srli_epi16(hm, c - 2)
                                    : _mm256_slli_epi16(hm, 2 - c);
        const __m256i u = _mm256_or_si256(low2, _mm256_and_si256(hb, m04));
        const __m256i p16 = _mm256_maddubs_epi16(u, vx);
        const __m256i src = (c < 4) ? svA : svB;
        const __m256i svec = _mm256_shuffle_epi8(
            src, _mm256_loadu_si256((const __m256i *)q3k_svec_mask[c & 3]));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, svec));
    }

    /* -4 * sum_s sc[s]*bsum_s folded into the same lane sum. |sc| <= 32, so
     * 4*|sc| <= 128 and the int16 multiply stays exact. */
    const __m256i bs = _mm256_loadu_si256((const __m256i *)x->bsums);
    const __m256i corr = _mm256_madd_epi16(bs, _mm256_slli_epi16(sv16, 2));

    return hsum_epi32_256(_mm256_sub_epi32(acc, corr));
}

/* One Q3_K output row: integer super-block accumulation, one float multiply per
 * 256 weights. */
static inline float dot1_q3_k(const block_q3_K *restrict w,
                              const block_q8_K *restrict x, int nb) {
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const float scale = fp16_to_f32(w[k].d) * x[k].d;
        acc += (float)q3k_block_i32(&w[k], &x[k]) * scale;
    }
    return acc;
}

/* ---------------------------------------------------------------- workers */

static void run_slice_q4_0(avx2_moe_pool_t *p, int tid, uint64_t gen) {
    const layer_job_t *job = &p->job;
    const int nth = p->n_threads;
    const int topk = job->n_active;
    const int nb_in = QWEN4_D_MODEL / 32;
    const int nb_ff = QWEN4_D_FF / 32;
    int t0, t1;

    /* ---- phase 1: gate + up + SiLU ---- */
    tile_range((topk * QWEN4_D_FF) / 4, nth, tid, &t0, &t1);

    for (int t = t0; t < t1; t++) {
        const int row = t * 4;
        const int e = row / QWEN4_D_FF;
        const int r = row % QWEN4_D_FF;
        const uint8_t *eb =
            job->layer_base + (size_t)job->pkt->expert_id[e] * QWEN4_EXPERT_BYTES;

        const block_q4_0 *wg = (const block_q4_0 *)eb + (size_t)r * nb_in;
        const block_q4_0 *wu =
            (const block_q4_0 *)(eb + QWEN4_MOE_GU_BYTES) + (size_t)r * nb_in;

        __m128 g4 = dot4_q4_0(wg, wg + nb_in, wg + 2 * nb_in, wg + 3 * nb_in,
                              p->xq, p->xd, p->xs, nb_in);
        __m128 u4 = dot4_q4_0(wu, wu + nb_in, wu + 2 * nb_in, wu + 3 * nb_in,
                              p->xq, p->xd, p->xs, nb_in);

        float gf[4], uf[4];
        _mm_storeu_ps(gf, g4);
        _mm_storeu_ps(uf, u4);
        float *dst = &p->mid[e][r];
        dst[0] = silu_f32(gf[0]) * uf[0];
        dst[1] = silu_f32(gf[1]) * uf[1];
        dst[2] = silu_f32(gf[2]) * uf[2];
        dst[3] = silu_f32(gf[3]) * uf[3];
    }

    atomic_fetch_add_explicit(&p->p1_total, 1, memory_order_acq_rel);
    if (wait_ge(&p->p1_total, gen * (uint64_t)nth, &p->fatal) != 0) return;

    /* ---- per-expert mid quantisation, released individually so phase 2 can
     *      start on expert 0 without waiting for expert 7 ---- */
    for (int e = tid; e < topk; e += nth) {
        avx2_moe_quantize_q8_1(p->mid[e], QWEN4_D_FF,
                               p->midq[e], p->midd[e], p->mids[e]);
        atomic_store_explicit(&p->ready[e].v, gen, memory_order_release);
    }

    /* ---- phase 2: down + weighted sum ---- */
    tile_range(QWEN4_D_MODEL / 4, nth, tid, &t0, &t1);

    for (int t = t0; t < t1; t++) {
        _mm_storeu_ps(job->y_delta + (size_t)t * 4, _mm_setzero_ps());
    }

    for (int e = 0; e < topk; e++) {
        if (wait_ge(&p->ready[e].v, gen, &p->fatal) != 0) return;

        const __m128 wv = _mm_set1_ps(job->pkt->weight[e]);
        const uint8_t *eb =
            job->layer_base + (size_t)job->pkt->expert_id[e] * QWEN4_EXPERT_BYTES;
        const block_q4_0 *wd_base =
            (const block_q4_0 *)(eb + 2 * QWEN4_MOE_GU_BYTES);

        for (int t = t0; t < t1; t++) {
            const int r = t * 4;
            const block_q4_0 *wd = wd_base + (size_t)r * nb_ff;
            __m128 d4 = dot4_q4_0(wd, wd + nb_ff, wd + 2 * nb_ff, wd + 3 * nb_ff,
                                  p->midq[e], p->midd[e], p->mids[e], nb_ff);
            __m128 y4 = _mm_loadu_ps(job->y_delta + (size_t)r);
            _mm_storeu_ps(job->y_delta + (size_t)r, _mm_fmadd_ps(wv, d4, y4));
        }
    }
}

static void run_slice_q3_k(avx2_moe_pool_t *p, int tid, uint64_t gen) {
    const layer_job_t *job = &p->job;
    const int nth = p->n_threads;
    const int topk = job->n_active;
    const int nb_in = QWEN4_D_MODEL / 256;
    const int nb_ff = QWEN4_D_FF / 256;
    int t0, t1;

    /* ---- phase 1: gate + up + SiLU ---- */
    tile_range((topk * QWEN4_D_FF) / 4, nth, tid, &t0, &t1);
    {
        PROF_T0();
        for (int t = t0; t < t1; t++) {
            const int row = t * 4;
            const int e = row / QWEN4_D_FF;
            const int r = row % QWEN4_D_FF;
            const uint8_t *eb =
                job->layer_base + (size_t)job->pkt->expert_id[e] * QWEN4_EXPERT_Q3_K_BYTES;
            const block_q3_K *wg = (const block_q3_K *)eb + (size_t)r * nb_in;
            const block_q3_K *wu =
                (const block_q3_K *)(eb + QWEN4_MOE_Q3K_GU_BYTES) + (size_t)r * nb_in;
            float *dst = &p->mid[e][r];

            for (int j = 0; j < 4; j++) {
                const float g = dot1_q3_k(wg + (size_t)j * nb_in, p->xk, nb_in);
                const float u = dot1_q3_k(wu + (size_t)j * nb_in, p->xk, nb_in);
                dst[j] = silu_f32(g) * u;
            }
        }
        PROF_ADD(tid, 1);
    }

    atomic_fetch_add_explicit(&p->p1_total, 1, memory_order_acq_rel);
    if (wait_ge(&p->p1_total, gen * (uint64_t)nth, &p->fatal) != 0) return;

    {
        PROF_T0();
        for (int e = tid; e < topk; e += nth) {
            avx2_moe_quantize_q8_k(p->mid[e], QWEN4_D_FF, p->midk[e]);
            atomic_store_explicit(&p->ready[e].v, gen, memory_order_release);
        }
        PROF_ADD(tid, 2);
    }

    /* ---- phase 2: down + weighted sum ---- */
    tile_range(QWEN4_D_MODEL / 4, nth, tid, &t0, &t1);
    for (int t = t0; t < t1; t++) {
        _mm_storeu_ps(job->y_delta + (size_t)t * 4, _mm_setzero_ps());
    }

    {
        PROF_T0();
        for (int e = 0; e < topk; e++) {
            if (wait_ge(&p->ready[e].v, gen, &p->fatal) != 0) return;

            const __m128 wv = _mm_set1_ps(job->pkt->weight[e]);
            const uint8_t *eb =
                job->layer_base + (size_t)job->pkt->expert_id[e] * QWEN4_EXPERT_Q3_K_BYTES;
            const block_q3_K *wd_base =
                (const block_q3_K *)(eb + 2 * QWEN4_MOE_Q3K_GU_BYTES);

            for (int t = t0; t < t1; t++) {
                const int r = t * 4;
                float a[4];
                for (int j = 0; j < 4; j++)
                    a[j] = dot1_q3_k(wd_base + (size_t)(r + j) * nb_ff, p->midk[e], nb_ff);
                const __m128 y4 = _mm_loadu_ps(job->y_delta + (size_t)r);
                const __m128 d4 = _mm_set_ps(a[3], a[2], a[1], a[0]);
                _mm_storeu_ps(job->y_delta + (size_t)r, _mm_fmadd_ps(wv, d4, y4));
            }
        }
        PROF_ADD(tid, 3);
    }
}

/* GGUF split-projection layer, 6-thread pool (job_kind 3). Same phase1/2 shape
 * as run_slice_q3_k; the only differences are the three per-type tensor bases
 * and the avx2_moe_dot_iq dispatcher. */
static void run_slice_iq(avx2_moe_pool_t *p, int tid, uint64_t gen) {
    const layer_job_t *job = &p->job;
    const int nth = p->n_threads;
    const int topk = job->n_active;
    const int nbi = QWEN4_D_MODEL / 256, nbf = QWEN4_D_FF / 256;
    const int bbg = iq_block_bytes(job->iq_gt), bbu = iq_block_bytes(job->iq_ut), bbd = iq_block_bytes(job->iq_dt);
    const size_t gstride = (size_t)QWEN4_D_FF * nbi * bbg;
    const size_t ustride = (size_t)QWEN4_D_FF * nbi * bbu;
    const size_t dstride = (size_t)QWEN4_D_MODEL * nbf * bbd;
    int t0, t1;

    tile_range((topk * QWEN4_D_FF) / 4, nth, tid, &t0, &t1);
    for (int t = t0; t < t1; t++) {
        const int row = t * 4;
        const int e = row / QWEN4_D_FF;
        const int r = row % QWEN4_D_FF;
        const uint8_t *gb = (const uint8_t *)job->iq_gate + (size_t)job->pkt->expert_id[e] * gstride;
        const uint8_t *ub = (const uint8_t *)job->iq_up + (size_t)job->pkt->expert_id[e] * ustride;
        float *dst = &p->mid[e][r];
        for (int j = 0; j < 4; j++) {
            const float g = avx2_moe_dot_iq(job->iq_gt, gb + (size_t)(r + j) * nbi * bbg, p->xk, nbi);
            const float u = avx2_moe_dot_iq(job->iq_ut, ub + (size_t)(r + j) * nbi * bbu, p->xk, nbi);
            dst[j] = silu_f32(g) * u;
        }
    }

    atomic_fetch_add_explicit(&p->p1_total, 1, memory_order_acq_rel);
    if (wait_ge(&p->p1_total, gen * (uint64_t)nth, &p->fatal) != 0) return;

    for (int e = tid; e < topk; e += nth) {
        avx2_moe_quantize_q8_k(p->mid[e], QWEN4_D_FF, p->midk[e]);
        atomic_store_explicit(&p->ready[e].v, gen, memory_order_release);
    }

    tile_range(QWEN4_D_MODEL / 4, nth, tid, &t0, &t1);
    for (int t = t0; t < t1; t++) _mm_storeu_ps(job->y_delta + (size_t)t * 4, _mm_setzero_ps());

    for (int e = 0; e < topk; e++) {
        if (wait_ge(&p->ready[e].v, gen, &p->fatal) != 0) return;
        const __m128 wv = _mm_set1_ps(job->pkt->weight[e]);
        const uint8_t *db = (const uint8_t *)job->iq_down + (size_t)job->pkt->expert_id[e] * dstride;
        for (int t = t0; t < t1; t++) {
            const int r = t * 4;
            float a[4];
            for (int j = 0; j < 4; j++)
                a[j] = avx2_moe_dot_iq(job->iq_dt, db + (size_t)(r + j) * nbf * bbd, p->midk[e], nbf);
            const __m128 y4 = _mm_loadu_ps(job->y_delta + (size_t)r);
            _mm_storeu_ps(job->y_delta + (size_t)r, _mm_fmadd_ps(wv, _mm_set_ps(a[3], a[2], a[1], a[0]), y4));
        }
    }
}

/* 64 B-aligned slice of the staging copy: `len` bytes at `tid * per`. */
static void copy_slice(avx2_moe_pool_t *p, int tid) {
    const size_t n = p->copy_n;
    /* Only the first `copy_threads` slices move data; the remaining pool
     * threads still take part in the generation counters, so this cannot
     * desynchronise the per-token layer path. */
    const int nth = p->copy_threads > 0 ? p->copy_threads : p->n_threads;
    if (tid >= nth) return;
    const size_t per = (((n + (size_t)nth - 1) / (size_t)nth) + 63u) & ~(size_t)63u;
    const size_t off = (size_t)tid * per;
    if (off >= n) return;
    size_t len = n - off;
    if (len > per) len = per;

    uint8_t *d = (uint8_t *)p->copy_dst + off;
    const uint8_t *s = (const uint8_t *)p->copy_src + off;
    if (!p->copy_nt) {
        memcpy(d, s, len);
        return;
    }
    /* Non-temporal stores skip the destination read-for-ownership, which is the
     * point on a pinned buffer that is about to be DMA-read and never touched
     * by the CPU again. */
    size_t i = 0;
    for (; i + 32 <= len; i += 32)
        _mm256_stream_si256((__m256i *)(d + i), _mm256_loadu_si256((const __m256i *)(s + i)));
    for (; i < len; i++) d[i] = s[i];
    _mm_sfence();
}

/* Sense-reversing barrier over all pool threads (including the caller).
 * Used only by the chunked path, where one expert is processed by the whole
 * pool at a time. */
static inline void pool_barrier(avx2_moe_pool_t *p) {
    const int n = p->n_threads;
    const int g = atomic_load_explicit(&p->bar_gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&p->bar_cnt, 1, memory_order_acq_rel) == n - 1) {
        atomic_store_explicit(&p->bar_cnt, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&p->bar_gen, 1, memory_order_release);
    } else {
        while (atomic_load_explicit(&p->bar_gen, memory_order_acquire) == g) _mm_pause();
    }
}

/*
 * Chunked MoE: experts are walked in id order; for each expert the whole pool
 * computes gate/up -> SiLU -> Q8_K for every token in that expert's bucket
 * (weights decoded once), then the down projection accumulates weighted into
 * y_out[token]. Expert order is ascending id, so a token's per-expert sums are
 * added in a fixed order (matching nothing else, but stable across runs).
 */
static void run_slice_chunk(avx2_moe_pool_t *p, int tid, uint64_t gen) {
    (void)gen;
    const int nth = p->n_threads;
    const int n = p->ck_n;
    const int nb_in32 = QWEN4_D_MODEL / 32, nb_ff32 = QWEN4_D_FF / 32;
    const int nb_in256 = QWEN4_D_MODEL / 256, nb_ff256 = QWEN4_D_FF / 256;
    const int q3k = (p->job.quant == QWEN4_QUANT_Q3_K);
    const int TK = (int)QWEN4_TOP_K;

    for (int e = 0; e < (int)QWEN4_N_EXPERTS; e++) {
        const int cnt = p->ck_count[e];
        if (cnt == 0) continue; /* uniform across threads: safe to skip barriers */
        const int base = p->ck_start[e];
        const uint8_t *eb = p->ck_layer +
            (size_t)e * (q3k ? QWEN4_EXPERT_Q3_K_BYTES : QWEN4_EXPERT_BYTES);
        int a, b;

        /* phase 1: gate + up + SiLU, parallel over (bucket token, ff row/4) */
        tile_range(cnt * (QWEN4_D_FF / 4), nth, tid, &a, &b);
        for (int t = a; t < b; t++) {
            const int lt = t / (QWEN4_D_FF / 4);
            const int row = (t % (QWEN4_D_FF / 4)) * 4;
            const int slot = p->ck_tok[base + lt] * TK + p->ck_rank[base + lt];
            const int tok = p->ck_tok[base + lt];
            float *dst = &p->ck_mid[slot][row];
            if (q3k) {
                const block_q3_K *wg = (const block_q3_K *)eb + (size_t)row * nb_in256;
                const block_q3_K *wu =
                    (const block_q3_K *)(eb + QWEN4_MOE_Q3K_GU_BYTES) + (size_t)row * nb_in256;
                for (int j = 0; j < 4; j++) {
                    const float g = dot1_q3_k(wg + (size_t)j * nb_in256, p->ck_xk[tok], nb_in256);
                    const float u = dot1_q3_k(wu + (size_t)j * nb_in256, p->ck_xk[tok], nb_in256);
                    dst[j] = silu_f32(g) * u;
                }
            } else {
                const block_q4_0 *wg = (const block_q4_0 *)eb + (size_t)row * nb_in32;
                const block_q4_0 *wu =
                    (const block_q4_0 *)(eb + QWEN4_MOE_GU_BYTES) + (size_t)row * nb_in32;
                __m128 g4 = dot4_q4_0(wg, wg + nb_in32, wg + 2 * nb_in32, wg + 3 * nb_in32,
                                      p->ck_xq[tok], p->ck_xd[tok], p->ck_xs[tok], nb_in32);
                __m128 u4 = dot4_q4_0(wu, wu + nb_in32, wu + 2 * nb_in32, wu + 3 * nb_in32,
                                      p->ck_xq[tok], p->ck_xd[tok], p->ck_xs[tok], nb_in32);
                float gf[4], uf[4];
                _mm_storeu_ps(gf, g4);
                _mm_storeu_ps(uf, u4);
                for (int j = 0; j < 4; j++) dst[j] = silu_f32(gf[j]) * uf[j];
            }
        }
        pool_barrier(p);

        /* quantise each (bucket token, rank) mid */
        if (q3k) {
            for (int lt = tid; lt < cnt; lt += nth) {
                const int slot = p->ck_tok[base + lt] * TK + p->ck_rank[base + lt];
                avx2_moe_quantize_q8_k(p->ck_mid[slot], QWEN4_D_FF, p->ck_midk[slot]);
            }
        } else {
            for (int lt = tid; lt < cnt; lt += nth) {
                const int slot = p->ck_tok[base + lt] * TK + p->ck_rank[base + lt];
                avx2_moe_quantize_q8_1(p->ck_mid[slot], QWEN4_D_FF,
                                       p->ck_midq[slot], p->ck_midd[slot], p->ck_mids[slot]);
            }
        }
        pool_barrier(p);

        /* phase 2: raw down into partial[(token,rank)], no accumulation */
        tile_range(cnt * (QWEN4_D_MODEL / 4), nth, tid, &a, &b);
        for (int t = a; t < b; t++) {
            const int lt = t / (QWEN4_D_MODEL / 4);
            const int row = (t % (QWEN4_D_MODEL / 4)) * 4;
            const int slot = p->ck_tok[base + lt] * TK + p->ck_rank[base + lt];
            float *dst = p->ck_partial + (size_t)slot * QWEN4_D_MODEL + row;
            if (q3k) {
                const block_q3_K *wd =
                    (const block_q3_K *)(eb + 2 * QWEN4_MOE_Q3K_GU_BYTES) + (size_t)row * nb_ff256;
                for (int j = 0; j < 4; j++)
                    dst[j] = dot1_q3_k(wd + (size_t)j * nb_ff256, p->ck_midk[slot], nb_ff256);
            } else {
                const block_q4_0 *wd =
                    (const block_q4_0 *)(eb + 2 * QWEN4_MOE_GU_BYTES) + (size_t)row * nb_ff32;
                __m128 d4 = dot4_q4_0(wd, wd + nb_ff32, wd + 2 * nb_ff32, wd + 3 * nb_ff32,
                                      p->ck_midq[slot], p->ck_midd[slot], p->ck_mids[slot], nb_ff32);
                _mm_storeu_ps(dst, d4);
            }
        }
        pool_barrier(p); /* all partials for this expert written */
    }

    /* final reduction: y[t][r] = fma chain over ranks in top-k order, exactly
     * the order the per-token path uses (acc = w*d + acc, rank 0..7). */
    for (size_t i = (size_t)tid; i < (size_t)n * QWEN4_D_MODEL; i += (size_t)nth) {
        const int tok = (int)(i / QWEN4_D_MODEL);
        const int r = (int)(i % QWEN4_D_MODEL);
        float acc = 0.0f;
        for (int rank = 0; rank < TK; rank++) {
            const float w = p->ck_pkts[tok].weight[rank];
            acc = fmaf(w, p->ck_partial[((size_t)tok * TK + rank) * QWEN4_D_MODEL + r], acc);
        }
        p->ck_y[(size_t)tok * QWEN4_D_MODEL + r] = acc;
    }
	    (void)nb_in256;
	}

static void run_slice(avx2_moe_pool_t *p, int tid, uint64_t gen) {
    (void)gen;
    if (p->job_kind == 1) {
        /* Non-per-token jobs advance p1_total so the per-token path's
         * wait_ge(p1_total, gen*nth) invariant still holds after a mixed
         * sequence of chunk/copy and layer jobs. */
        atomic_fetch_add_explicit(&p->p1_total, 1, memory_order_acq_rel);
        copy_slice(p, tid);
        return;
    }
    if (p->job_kind == 2) {
        atomic_fetch_add_explicit(&p->p1_total, 1, memory_order_acq_rel);
        run_slice_chunk(p, tid, gen);
        return;
    }
    if (p->job_kind == 3) {
        run_slice_iq(p, tid, gen);
        return;
    }
    if (p->job.quant == QWEN4_QUANT_Q3_K)
        run_slice_q3_k(p, tid, gen);
    else
        run_slice_q4_0(p, tid, gen);
}

typedef struct {
    avx2_moe_pool_t *pool;
    int tid;
} worker_arg_t;

static void *worker_entry(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    avx2_moe_pool_t *p = wa->pool;
    const int tid = wa->tid;
    free(wa);

    pin_to_cpu(p->cpu_of[tid]);

    uint64_t seen = 0;
    for (;;) {
        uint64_t g;
        /* idle wait: unbounded, broken only by shutdown */
        for (;;) {
            g = atomic_load_explicit(&p->gen, memory_order_acquire);
            if (g != seen) break;
            if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
            _mm_pause();
            sched_yield();
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;

        seen = g;
        run_slice(p, tid, g);
        atomic_fetch_add_explicit(&p->p2_total, 1, memory_order_acq_rel);
    }
}

/* ------------------------------------------------------------------- api */

int avx2_moe_pool_threads(const avx2_moe_pool_t *p) { return p ? p->n_threads : 0; }

avx2_moe_pool_t *avx2_moe_pool_create(int n_threads) {
    if (n_threads <= 0) n_threads = QWEN4_MOE_DEFAULT_THREADS;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;

    avx2_moe_pool_t *p = NULL;
    if (posix_memalign((void **)&p, 64, sizeof(*p)) != 0) return NULL;
    memset(p, 0, sizeof(*p));
    p->n_threads = n_threads;
    if (posix_memalign((void **)&p->ck_partial, 64,
                       (size_t)QWEN4_MOE_CHUNK_MAX * QWEN4_TOP_K * QWEN4_D_MODEL *
                           sizeof(float)) != 0) {
        free(p);
        return NULL;
    }

    int cpus[MAX_THREADS];
    const int nphys = physical_cpus(cpus, MAX_THREADS);
    const int no_aff = getenv("QWEN4_MOE_AFFINITY") == NULL;
    for (int i = 0; i < MAX_THREADS; i++)
        p->cpu_of[i] = (no_aff || i >= nphys) ? -1 : cpus[i];
    pin_to_cpu(p->cpu_of[0]);

    for (int t = 1; t < n_threads; t++) {
        worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) {
            p->n_threads = t;
            avx2_moe_pool_destroy(p);
            return NULL;
        }
        wa->pool = p;
        wa->tid = t;
        if (pthread_create(&p->threads[t], NULL, worker_entry, wa) != 0) {
            free(wa);
            p->n_threads = t;
            avx2_moe_pool_destroy(p);
            return NULL;
        }
    }
    return p;
}

void avx2_moe_pool_destroy(avx2_moe_pool_t *p) {
    if (!p) return;
    atomic_store_explicit(&p->stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_acq_rel);
    for (int t = 1; t < p->n_threads; t++) pthread_join(p->threads[t], NULL);
    free(p->ck_partial);
    free(p);
}

int avx2_moe_copy(avx2_moe_pool_t *p, void *dst, const void *src,
                  size_t n, int use_nt_stores, int max_threads) {
    if (!p || !dst || !src) return QWEN4_MOE_E_ARG;
    if (atomic_load_explicit(&p->poisoned, memory_order_relaxed))
        return QWEN4_MOE_E_TIMEOUT;

    p->job_kind = 1;
    p->copy_dst = dst;
    p->copy_src = src;
    p->copy_n = n;
    p->copy_nt = use_nt_stores;
    p->copy_threads = (max_threads > 0 && max_threads < p->n_threads) ? max_threads : p->n_threads;
    atomic_store_explicit(&p->fatal, 0, memory_order_relaxed);

    const uint64_t gen = atomic_load_explicit(&p->gen, memory_order_relaxed) + 1;
    atomic_store_explicit(&p->gen, gen, memory_order_release);

    	/* Go through run_slice so the caller also advances p1_total (job_kind 1
    	 * bumps it by 1). Calling copy_slice directly would make a copy generation
    	 * add only n_threads-1, permanently desynchronising the per-token layer
    	 * path's wait_ge(p1_total, gen*n_threads) invariant. */
    	run_slice(p, 0, gen);

    if (atomic_load_explicit(&p->fatal, memory_order_relaxed)) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    if (wait_ge(&p->p2_total, gen * (uint64_t)(p->n_threads - 1), &p->fatal) != 0) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    return QWEN4_MOE_OK;
}

int avx2_moe_chunk(avx2_moe_pool_t *p, qwen4_quant_t quant,
                   const void *layer_experts, const MoeDispatchPacket *pkts,
                   int n_tok, float *y_out) {
    if (!p || !layer_experts || !pkts || !y_out) return QWEN4_MOE_E_ARG;
    if (n_tok <= 0 || n_tok > QWEN4_MOE_CHUNK_MAX) return QWEN4_MOE_E_ARG;
    if (quant != QWEN4_QUANT_Q4_0 && quant != QWEN4_QUANT_Q3_K) return QWEN4_MOE_E_ARG;
    if (atomic_load_explicit(&p->poisoned, memory_order_relaxed)) return QWEN4_MOE_E_TIMEOUT;

    p->job_kind = 2;
    p->job.quant = quant;
    p->ck_layer = (const uint8_t *)layer_experts;
    p->ck_pkts = pkts;
    p->ck_y = y_out;
    p->ck_n = n_tok;
    memset(y_out, 0, (size_t)n_tok * QWEN4_D_MODEL * sizeof(float));

    /* CSR: bucket tokens by expert id (top-k ids are distinct, so each token is
     * one entry per expert it uses). */
    int cur[QWEN4_N_EXPERTS];
    memset(p->ck_count, 0, sizeof(p->ck_count));
    for (int t = 0; t < n_tok; t++)
        for (int e = 0; e < (int)QWEN4_TOP_K; e++) p->ck_count[pkts[t].expert_id[e]]++;
    int acc = 0;
    for (int e = 0; e < (int)QWEN4_N_EXPERTS; e++) {
        p->ck_start[e] = acc;
        cur[e] = acc;
        acc += p->ck_count[e];
    }
    p->ck_start[QWEN4_N_EXPERTS] = acc;
    for (int t = 0; t < n_tok; t++)
        for (int e = 0; e < (int)QWEN4_TOP_K; e++) {
            const int id = pkts[t].expert_id[e];
            const int pos = cur[id]++;
            p->ck_tok[pos] = t;
            p->ck_rank[pos] = e;
            p->ck_tw[pos] = pkts[t].weight[e];
        }

    /* per-token activation blocks */
    if (quant == QWEN4_QUANT_Q3_K) {
        for (int t = 0; t < n_tok; t++) {
            for (int i = 0; i < (int)QWEN4_D_MODEL; i++)
                p->xf[i] = pkts[t].d8[i >> 5] * (float)pkts[t].x_q8[i];
            avx2_moe_quantize_q8_k(p->xf, QWEN4_D_MODEL, p->ck_xk[t]);
        }
    } else {
        for (int t = 0; t < n_tok; t++) {
            memcpy(p->ck_xq[t], pkts[t].x_q8, QWEN4_D_MODEL);
            memcpy(p->ck_xd[t], pkts[t].d8, QWEN4_D_MODEL / 32u * sizeof(float));
            memcpy(p->ck_xs[t], pkts[t].s8, QWEN4_D_MODEL / 32u * sizeof(float));
        }
    }

    atomic_store_explicit(&p->fatal, 0, memory_order_relaxed);
    const uint64_t gen = atomic_load_explicit(&p->gen, memory_order_relaxed) + 1;
    atomic_store_explicit(&p->gen, gen, memory_order_release);

    run_slice(p, 0, gen); /* whole pool cooperates inside run_slice_chunk */

    if (atomic_load_explicit(&p->fatal, memory_order_relaxed)) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    if (wait_ge(&p->p2_total, gen * (uint64_t)(p->n_threads - 1), &p->fatal) != 0) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    return QWEN4_MOE_OK;
}

int avx2_moe_layer_n(avx2_moe_pool_t *p, qwen4_quant_t quant,
                     const void *layer_experts, const MoeDispatchPacket *pkt,
                     float *y_delta, int n_active) {
    if (!p || !layer_experts || !pkt || !y_delta) return QWEN4_MOE_E_ARG;
    if (atomic_load_explicit(&p->poisoned, memory_order_relaxed))
        return QWEN4_MOE_E_TIMEOUT;
    if (quant != QWEN4_QUANT_Q4_0 && quant != QWEN4_QUANT_Q3_K) return QWEN4_MOE_E_ARG;
    if (n_active < 1) n_active = 1;
    if (n_active > (int)QWEN4_TOP_K) n_active = (int)QWEN4_TOP_K;

    if (quant == QWEN4_QUANT_Q3_K) {
        /* The packet carries Q8_1 (the GPU ABI); Q3_K needs Q8_K.  Converting
         * here is ~2k multiplies and keeps the shared ABI untouched. */
        PROF_T0();
        for (int i = 0; i < (int)QWEN4_D_MODEL; i++)
            p->xf[i] = pkt->d8[i >> 5] * (float)pkt->x_q8[i];
        avx2_moe_quantize_q8_k(p->xf, QWEN4_D_MODEL, p->xk);
        PROF_ADD(0, 0);
    } else {
        /* The packet already carries Q8_1 activations: copy, never re-quantise. */
        memcpy(p->xq, pkt->x_q8, sizeof(p->xq));
        memcpy(p->xd, pkt->d8, sizeof(p->xd));
        memcpy(p->xs, pkt->s8, sizeof(p->xs));
    }

    p->job_kind = 0;
    p->job.quant = quant;
    p->job.layer_base = (const uint8_t *)layer_experts;
    p->job.pkt = pkt;
    p->job.y_delta = y_delta;
    p->job.n_active = n_active;

    atomic_store_explicit(&p->fatal, 0, memory_order_relaxed);

    const uint64_t gen = atomic_load_explicit(&p->gen, memory_order_relaxed) + 1;
    atomic_store_explicit(&p->gen, gen, memory_order_release);

    run_slice(p, 0, gen);

    if (atomic_load_explicit(&p->fatal, memory_order_relaxed)) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    if (wait_ge(&p->p2_total, gen * (uint64_t)(p->n_threads - 1), &p->fatal) != 0) {
        atomic_store_explicit(&p->poisoned, 1, memory_order_relaxed);
        return QWEN4_MOE_E_TIMEOUT;
    }
    return QWEN4_MOE_OK;
}

int avx2_moe_layer(avx2_moe_pool_t *p, qwen4_quant_t quant,
                   const void *layer_experts, const MoeDispatchPacket *pkt,
                   float *y_delta) {
    return avx2_moe_layer_n(p, quant, layer_experts, pkt, y_delta,
                            (int)QWEN4_TOP_K);
}
