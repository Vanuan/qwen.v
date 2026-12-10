/*
 * avx2_cold.c — Q4_0 expert GEMV for the CPU cold path (no VRAM cache).
 *
 * With the cache deleted, every routed expert runs here: 320 expert
 * instances per token (8 x 40 layers), 1,769,472 B each, 540 MiB of DDR4
 * traffic. This file answers the only question that matters for the
 * roofline: is that path bandwidth-bound on this host?
 *
 *   --selftest   SIMD vs scalar integer reference, plus FP32 cosine
 *   --bench      one synthetic token: 320 experts x {gate, up, down}
 *   --ceiling    raw parallel read bandwidth over the same buffer
 *
 * Q4_0 blocks are 18 B: fp16 scale + 16 B nibbles, element j in the low
 * nibble of qs[j], element j+16 in the high nibble, value (nibble-8)*d.
 * The dot product therefore needs -8*sum(q8) per block, which the
 * quantiser precomputes.
 *
 * Build: gcc -O3 -mavx2 -mfma -mf16c -pthread -o avx2_cold csrc/avx2_cold.c
 */

#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define QK 32
#define Q4_BYTES 18
#define D_MODEL 2048
#define D_FF 512
#define N_EXPERTS 320                 /* 8 per layer x 40 layers = one token */

#define GATE_BYTES ((size_t)D_FF * (D_MODEL / QK) * Q4_BYTES)
#define DOWN_BYTES ((size_t)D_MODEL * (D_FF / QK) * Q4_BYTES)
#define EXPERT_BYTES (2 * GATE_BYTES + DOWN_BYTES)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static long rss_mib(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    long pages = 0, rss = 0;
    if (f) { if (fscanf(f, "%ld %ld", &pages, &rss) != 2) rss = 0; fclose(f); }
    return (long)(rss * (long)sysconf(_SC_PAGESIZE) / (1 << 20));
}

/* ---------------------------------------------------------------- helpers */

static inline int hsum_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }

/* Quantise one row of activations to Q8_0, tracking per-block sums so the
 * Q4_0 dot can undo the +8 nibble bias without a second pass. */
static void quantize_q8_0(const float *x, int n, int8_t *q, float *d, int32_t *s) {
    for (int b = 0; b < n / QK; b++) {
        const float *xb = x + (size_t)b * QK;
        float amax = 0.f;
        for (int j = 0; j < QK; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float dd = amax / 127.0f;
        float id = dd != 0.f ? 1.0f / dd : 0.f;
        int32_t sum = 0;
        for (int j = 0; j < QK; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            q[(size_t)b * QK + j] = (int8_t)v;
            sum += v;
        }
        d[b] = dd;
        s[b] = sum;
    }
}

/* -------------------------------------------------------------- kernels */

static void gemv_q4_0(const uint8_t *w, const int8_t *q8, const float *d8,
                      const int32_t *s8, int n_in, int n_out, float *y) {
    const int nb = n_in / QK;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < n_out; r++) {
        const uint8_t *row = w + (size_t)r * nb * Q4_BYTES;
        __m256 acc = _mm256_setzero_ps();
        float corr = 0.f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = row + (size_t)b * Q4_BYTES;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            const float d4 = f16_to_f32(dh);

            __m128i v = _mm_loadu_si128((const __m128i *)(blk + 2));
            __m128i lo = _mm_and_si128(v, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8(0x0F));
            __m256i bx = _mm256_set_m128i(hi, lo);

            __m256i qv = _mm256_loadu_si256((const __m256i *)(q8 + (size_t)b * QK));
            __m256i p = _mm256_maddubs_epi16(bx, qv);
            __m256i dot = _mm256_madd_epi16(p, ones);

            const float scale = d4 * d8[b];
            acc = _mm256_fmadd_ps(_mm256_set1_ps(scale),
                                  _mm256_cvtepi32_ps(dot), acc);
            /* the +8 nibble bias must be undone exactly once per block */
            corr -= 8.f * (float)s8[b] * scale;
        }
        y[r] = hsum_ps(acc) + corr;
    }
}

/* Same arithmetic, scalar: the parity oracle for the SIMD path. */
static float gemv_q4_0_ref(const uint8_t *w, const int8_t *q8, const float *d8,
                           const int32_t *s8, int n_in) {
    const int nb = n_in / QK;
    float acc = 0.f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * Q4_BYTES;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d4 = f16_to_f32(dh);
        int32_t dot = 0;
        for (int j = 0; j < QK; j++) {
            int nib = (j < 16) ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
            dot += (nib - 8) * (int32_t)q8[(size_t)b * QK + j];
        }
        (void)s8;
        acc += (float)dot * d4 * d8[b];
    }
    return acc;
}

/* Reference with exact FP32 activations, for the quantisation-quality check. */
static float gemv_q4_0_f32(const uint8_t *w, const float *x, int n_in) {
    const int nb = n_in / QK;
    float acc = 0.f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * Q4_BYTES;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d4 = f16_to_f32(dh);
        for (int j = 0; j < QK; j++) {
            int nib = (j < 16) ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
            acc += (float)(nib - 8) * d4 * x[(size_t)b * QK + j];
        }
    }
    return acc;
}

/* --------------------------------------------------------------- workers */

typedef struct {
    const uint8_t *pool;
    const float *x;
    int e0, e1;
    double sink;
} job_t;

static void expert_ffn(const uint8_t *base, const float *x, float *out) {
    static __thread int8_t q8[D_MODEL];
    static __thread float d8[D_MODEL / QK];
    static __thread int32_t s8[D_MODEL / QK];
    float yg[D_FF], yu[D_FF], h[D_FF];

    quantize_q8_0(x, D_MODEL, q8, d8, s8);
    gemv_q4_0(base, q8, d8, s8, D_MODEL, D_FF, yg);
    gemv_q4_0(base + GATE_BYTES, q8, d8, s8, D_MODEL, D_FF, yu);

    for (int i = 0; i < D_FF; i++) {            /* SwiGLU */
        float s = yg[i];
        h[i] = (s / (1.f + expf(-s))) * yu[i];
    }

    quantize_q8_0(h, D_FF, q8, d8, s8);
    gemv_q4_0(base + 2 * GATE_BYTES, q8, d8, s8, D_FF, D_MODEL, out);
}

static void *worker(void *arg) {
    job_t *j = arg;
    static __thread float out[D_MODEL];
    double acc = 0.0;
    for (int e = j->e0; e < j->e1; e++) {
        expert_ffn(j->pool + (size_t)e * EXPERT_BYTES, j->x, out);
        acc += out[0] + out[D_MODEL - 1];
    }
    j->sink = acc;
    return NULL;
}

static void *reader(void *arg) {
    job_t *j = arg;
    const uint8_t *p = j->pool + (size_t)j->e0 * EXPERT_BYTES;
    size_t n = (size_t)(j->e1 - j->e0) * EXPERT_BYTES;
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        acc = _mm256_add_epi8(acc, _mm256_loadu_si256((const __m256i *)(p + i)));
    j->sink = (double)hsum_i32(acc);
    return NULL;
}

static double run_parallel(void *(*fn)(void *), job_t *jobs, int nt, int units) {
    pthread_t th[64];
    int per = (units + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        jobs[t].e0 = t * per;
        jobs[t].e1 = (t + 1) * per < units ? (t + 1) * per : units;
        pthread_create(&th[t], NULL, fn, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    double s = 0;
    for (int t = 0; t < nt; t++) s += jobs[t].sink;
    return s;
}

/* ---------------------------------------------------------------- modes */

static int selftest(void) {
    const int n = D_MODEL, n_out = 64;
    uint8_t *w = malloc((size_t)n_out * (n / QK) * Q4_BYTES);
    float *x = malloc(sizeof(float) * n);
    float y_simd[64], y_ref[64], y_f32[64];
    int8_t q8[D_MODEL];
    float d8[D_MODEL / QK];
    int32_t s8[D_MODEL / QK];

    srand(1234);
    for (size_t i = 0; i < (size_t)n_out * (n / QK) * Q4_BYTES; i++) w[i] = rand() & 0xFF;
    /* keep fp16 scales finite: rewrite every block scale to a small value */
    for (int r = 0; r < n_out; r++)
        for (int b = 0; b < n / QK; b++) {
            uint16_t h = 0x1C00 | (uint16_t)(rand() & 0x3FF);   /* ~0.02..0.06 */
            memcpy(w + ((size_t)r * (n / QK) + b) * Q4_BYTES, &h, 2);
        }
    for (int i = 0; i < n; i++) x[i] = ((rand() / (float)RAND_MAX) - 0.5f) * 4.f;

    quantize_q8_0(x, n, q8, d8, s8);
    gemv_q4_0(w, q8, d8, s8, n, n_out, y_simd);

    double max_abs = 0, max_y = 0, dot = 0, n1 = 0, n2 = 0;
    for (int r = 0; r < n_out; r++) {
        y_ref[r] = gemv_q4_0_ref(w + (size_t)r * (n / QK) * Q4_BYTES, q8, d8, s8, n);
        y_f32[r] = gemv_q4_0_f32(w + (size_t)r * (n / QK) * Q4_BYTES, x, n);
        double e = fabs(y_simd[r] - y_ref[r]);
        if (e > max_abs) max_abs = e;
        if (fabs(y_ref[r]) > max_y) max_y = fabs(y_ref[r]);
        dot += (double)y_simd[r] * y_f32[r];
        n1 += (double)y_simd[r] * y_simd[r];
        n2 += (double)y_f32[r] * y_f32[r];
    }
    double cos = dot / (sqrt(n1) * sqrt(n2) + 1e-30);
    double rel = max_abs / (max_y + 1e-30);
    printf("SELFTEST max_abs_diff=%.3e rel_to_max=%.3e cosine_vs_fp32=%.6f\n",
           max_abs, rel, cos);
    int ok = (rel < 1e-5) && (cos > 0.999);
    printf("SELFTEST %s\n", ok ? "PASS" : "FAIL");
    free(w); free(x);
    return ok ? 0 : 1;
}

static int bench(int nt) {
    uint8_t *pool = malloc((size_t)N_EXPERTS * EXPERT_BYTES);
    float *x = malloc(sizeof(float) * D_MODEL);
    if (!pool || !x) { fprintf(stderr, "alloc failed\n"); return 1; }

    srand(7);
    for (int i = 0; i < D_MODEL; i++) x[i] = ((rand() / (float)RAND_MAX) - 0.5f) * 2.f;
    const size_t total = (size_t)N_EXPERTS * EXPERT_BYTES;
    for (size_t i = 0; i < total; i += 4096) {
        size_t n = total - i < 4096 ? total - i : 4096;
        memset(pool + i, (int)((i * 2654435761u) >> 24), n);
    }
    const int nblk = (int)(EXPERT_BYTES / Q4_BYTES);
    for (int e = 0; e < N_EXPERTS; e++)
        for (int b = 0; b < nblk; b++) {
            uint16_t h = 0x1C00 | (uint16_t)((b * 7919 + e) & 0x3FF);
            size_t off = (size_t)e * EXPERT_BYTES + (size_t)b * Q4_BYTES;
            memcpy(pool + off, &h, 2);
        }

    job_t jobs[64];
    for (int t = 0; t < 64; t++) { jobs[t].pool = pool; jobs[t].x = x; jobs[t].e0 = jobs[t].e1 = 0; }

    run_parallel(worker, jobs, nt, N_EXPERTS);          /* warm-up */
    double t0 = now_s();
    double sink = run_parallel(worker, jobs, nt, N_EXPERTS);
    double dt = now_s() - t0;

    double bytes = (double)N_EXPERTS * EXPERT_BYTES;
    printf("BENCH experts=%d bytes_mib=%.1f threads=%d ms_per_token=%.2f gbs=%.2f rss_mib=%ld\n",
           N_EXPERTS, bytes / (1 << 20), nt, dt * 1e3, bytes / dt / 1e9, rss_mib());
    printf("BENCH tok_per_s=%.2f sink=%.3f\n", 1.0 / dt, sink);

    free(pool); free(x);
    return 0;
}

static int ceiling(int nt) {
    uint8_t *pool = malloc((size_t)N_EXPERTS * EXPERT_BYTES);
    if (!pool) { fprintf(stderr, "alloc failed\n"); return 1; }
    memset(pool, 0xA5, (size_t)N_EXPERTS * EXPERT_BYTES);
    job_t jobs[64];
    for (int t = 0; t < 64; t++) { jobs[t].pool = pool; jobs[t].e0 = jobs[t].e1 = 0; }
    run_parallel(reader, jobs, nt, N_EXPERTS);
    double t0 = now_s();
    run_parallel(reader, jobs, nt, N_EXPERTS);
    double dt = now_s() - t0;
    double bytes = (double)N_EXPERTS * EXPERT_BYTES;
    printf("CEILING threads=%d gbs=%.2f\n", nt, bytes / dt / 1e9);
    free(pool);
    return 0;
}

static int check_codec(const char *blob_path, const char *ref_path) {
    FILE *fb = fopen(blob_path, "rb");
    FILE *fr = fopen(ref_path, "rb");
    if (!fb || !fr) { fprintf(stderr, "cannot open inputs\n"); return 1; }
    fseek(fb, 0, SEEK_END); long nb = ftell(fb); fseek(fb, 0, SEEK_SET);
    fseek(fr, 0, SEEK_END); long nf = ftell(fr); fseek(fr, 0, SEEK_SET);
    if (nb <= 0 || nb % Q4_BYTES || nf != nb / Q4_BYTES * QK * (long)sizeof(float)) {
        fprintf(stderr, "size mismatch: blob %ld ref %ld\n", nb, nf);
        return 1;
    }
    uint8_t *w = malloc(nb);
    float *ref = malloc(nf);
    size_t got = fread(w, 1, nb, fb) + fread(ref, 1, nf, fr);
    fclose(fb); fclose(fr);
    if (got != (size_t)(nb + nf)) { fprintf(stderr, "short read\n"); return 1; }

    const int n = (int)(nb / Q4_BYTES) * QK;
    double max_diff = 0, max_ref = 0;
    for (int b = 0; b < n / QK; b++) {
        const uint8_t *blk = w + (size_t)b * Q4_BYTES;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = f16_to_f32(dh);
        for (int j = 0; j < QK; j++) {
            int nib = (j < 16) ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
            double got_v = (double)(float)((nib - 8) * d);
            double want = (double)ref[b * QK + j];
            double e = fabs(got_v - want);
            if (e > max_diff) max_diff = e;
            if (fabs(want) > max_ref) max_ref = fabs(want);
        }
    }
    printf("CHECK max_diff=%.3e ref_scale=%.3e elements=%d\n", max_diff, max_ref, n);
    int ok = max_diff <= 1e-6 * (max_ref + 1e-30) + 1e-9;
    printf("CHECK %s\n", ok ? "PASS" : "FAIL");
    free(w); free(ref);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    int nt = 12;
    const char *mode = NULL, *a1 = NULL, *a2 = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--selftest") || !strcmp(argv[i], "--bench") ||
            !strcmp(argv[i], "--ceiling")) mode = argv[i];
        else if (!strcmp(argv[i], "--check")) { mode = argv[i]; a1 = argv[i + 1]; a2 = argv[i + 2]; i += 2; }
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]);
    }
    if (!mode) {
        fprintf(stderr, "usage: %s --selftest | --bench | --ceiling [--threads N] | --check BLOB REF\n", argv[0]);
        return 2;
    }
    if (!strcmp(mode, "--selftest")) return selftest();
    if (!strcmp(mode, "--check")) return check_codec(a1, a2);
    if (!strcmp(mode, "--bench")) return bench(nt);
    return ceiling(nt);
}
