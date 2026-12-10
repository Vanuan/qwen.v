/*
 * test_avx2_moe.c — parity and cold-DDR4 benchmark for the routed-expert path.
 *
 *   --selftest            pool vs scalar reference on 8 distinct experts
 *   --bench [tokens]      one token = 320 experts (8 x 40 layers), cold pool
 *   --dot W X OUT         run one Q4_0 expert blob against one activation vector
 *   --dot3k W X OUT       same for a Q3_K expert blob
 *   --threads N           override the pool size
 *
 * --dot is the hook the Python gate uses to compare this kernel against
 * q4format, so a byte-layout error cannot hide behind a self-consistent
 * reference.
 */

#define _GNU_SOURCE
#include "avx2_moe.h"

#ifdef QWEN4_MOE_PROFILE
void avx2_moe_profile_dump(int n_threads, int tokens);
#endif

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/* QWEN4_* arrive from the generated header as unsigned. Comparing them with an
 * int loop counter is safe for positive constants but noisy under -Wextra, so
 * scope the diagnostic to this test file rather than littering casts. */
#pragma GCC diagnostic ignored "-Wsign-compare"

/* ---------------------------------------------------------------- helpers */

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Distinct content per expert: identical blobs would hide indexing bugs. */
static void fill_expert(uint8_t *buf, uint64_t seed) {
    block_q4_0 *b = (block_q4_0 *)buf;
    const size_t nb = QWEN4_EXPERT_BYTES / sizeof(block_q4_0);
    for (size_t i = 0; i < nb; i++) {
        const uint64_t h = mix64(seed + i * 0x9E3779B97F4A7C15ULL);
        const float d = 0.005f + (float)((h >> 40) & 0xFFFF) * (0.035f / 65535.0f);
        b[i].d = (uint16_t)_cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
        const uint64_t lo = mix64(h ^ 0xA5A5A5A5A5A5A5A5ULL);
        const uint64_t hi = mix64(lo ^ 0x5A5A5A5A5A5A5A5AULL);
        memcpy(b[i].qs, &lo, 8);
        memcpy(b[i].qs + 8, &hi, 8);
    }
}

/* Well-formed Q3_K blocks (random codes/scales, fixed d).  The C selftest only
 * checks that the path runs; test_avx2_moe.py checks the math against a Python
 * reconstruction of these bytes. */
static void fill_expert_q3k(uint8_t *buf, uint64_t seed) {
    block_q3_K *b = (block_q3_K *)buf;
    const size_t nb = QWEN4_EXPERT_Q3_K_BYTES / sizeof(block_q3_K);
    for (size_t i = 0; i < nb; i++) {
        uint64_t h = mix64(seed + i * 0x9E3779B97F4A7C15ULL);
        memcpy(b[i].hmask, &h, 8);
        h = mix64(h ^ 0xA5A5A5A5A5A5A5A5ULL);
        memcpy(b[i].hmask + 8, &h, 8);
        h = mix64(h ^ 0x5A5A5A5A5A5A5A5AULL);
        memcpy(b[i].hmask + 16, &h, 8);
        h = mix64(h ^ 0xC3C3C3C3C3C3C3C3ULL);
        memcpy(b[i].hmask + 24, &h, 8);
        for (int q = 0; q < 64; q += 8) {
            h = mix64(h ^ (0x9E3779B97F4A7C15ULL + (uint64_t)q));
            memcpy(b[i].qs + q, &h, 8);
        }
        for (int s = 0; s < 12; s++) b[i].scales[s] = (uint8_t)(mix64(h + (uint64_t)s) >> 56);
        b[i].d = (uint16_t)_cvtss_sh(0.5f, _MM_FROUND_TO_NEAREST_INT);
    }
}

/* Scalar reference: dequantise weights, use the packet's own Q8_1 activations. */
static void ref_layer(const uint8_t *layer, const MoeDispatchPacket *pkt, float *y) {
    static float wrow[QWEN4_D_MODEL];
    static float xd[QWEN4_D_MODEL];
    static float mid[QWEN4_D_FF];

    for (int i = 0; i < QWEN4_D_MODEL; i++) {
        xd[i] = pkt->d8[i / 32] * (float)pkt->x_q8[i];
    }
    memset(y, 0, QWEN4_D_MODEL * sizeof(float));

    for (int e = 0; e < QWEN4_TOP_K; e++) {
        const uint8_t *eb = layer + (size_t)pkt->expert_id[e] * QWEN4_EXPERT_BYTES;
        const block_q4_0 *wg = (const block_q4_0 *)eb;
        const block_q4_0 *wu = (const block_q4_0 *)(eb + QWEN4_MOE_GU_BYTES);

        for (int r = 0; r < QWEN4_D_FF; r++) {
            double g = 0.0, u = 0.0;
            avx2_moe_dequant_q4_0(wg + (size_t)r * (QWEN4_D_MODEL / 32), wrow, QWEN4_D_MODEL);
            for (int c = 0; c < QWEN4_D_MODEL; c++) g += (double)wrow[c] * (double)xd[c];
            avx2_moe_dequant_q4_0(wu + (size_t)r * (QWEN4_D_MODEL / 32), wrow, QWEN4_D_MODEL);
            for (int c = 0; c < QWEN4_D_MODEL; c++) u += (double)wrow[c] * (double)xd[c];
            const float gf = (float)g;
            mid[r] = (gf / (1.0f + expf(-gf))) * (float)u;
        }

        /* the pool quantises mid before the down projection; mirror that */
        int8_t mq[QWEN4_D_FF];
        float md[QWEN4_D_FF / 32], ms[QWEN4_D_FF / 32];
        avx2_moe_quantize_q8_1(mid, QWEN4_D_FF, mq, md, ms);
        for (int c = 0; c < QWEN4_D_FF; c++) mid[c] = md[c / 32] * (float)mq[c];

        const block_q4_0 *wd = (const block_q4_0 *)(eb + 2 * QWEN4_MOE_GU_BYTES);
        for (int r = 0; r < QWEN4_D_MODEL; r++) {
            double acc = 0.0;
            avx2_moe_dequant_q4_0(wd + (size_t)r * (QWEN4_D_FF / 32), wrow, QWEN4_D_FF);
            for (int c = 0; c < QWEN4_D_FF; c++) acc += (double)wrow[c] * (double)mid[c];
            y[r] += pkt->weight[e] * (float)acc;
        }
    }
}

static int compare(const char *tag, const float *got, const float *ref, int n,
                   double cos_min, double rel_max) {
    double dot = 0, ng = 0, nr = 0, mx = 0, mr = 0;
    for (int i = 0; i < n; i++) {
        dot += (double)got[i] * ref[i];
        ng += (double)got[i] * got[i];
        nr += (double)ref[i] * ref[i];
        const double e = fabs((double)got[i] - ref[i]);
        if (e > mx) mx = e;
        if (fabs((double)ref[i]) > mr) mr = fabs((double)ref[i]);
    }
    const double cos = dot / (sqrt(ng) * sqrt(nr) + 1e-30);
    const double rel = mx / (mr + 1e-30);
    const int ok = (cos >= cos_min) && (rel <= rel_max);
    printf("  %-22s cos=%.9f rel=%.3e [%s]\n", tag, cos, rel, ok ? "PASS" : "FAIL");
    return ok;
}

/* ------------------------------------------------------------------ modes */

/* Copy a packet's activation fields but replace the first n experts/weights. */
static void pack_subset(const MoeDispatchPacket *src, const uint16_t *ids,
                        const float *w, int n, MoeDispatchPacket *dst) {
    memcpy(dst, src, sizeof(*dst));
    for (int e = 0; e < n; e++) {
        dst->expert_id[e] = ids[e];
        dst->weight[e] = w[e];
    }
}

static int selftest(int nthreads) {
    uint8_t *layer = NULL;
    if (posix_memalign((void **)&layer, 4096,
                       (size_t)QWEN4_TOP_K * QWEN4_EXPERT_BYTES) != 0) return 1;
    for (int e = 0; e < QWEN4_TOP_K; e++)
        fill_expert(layer + (size_t)e * QWEN4_EXPERT_BYTES, 0x1000 + e);

    avx2_moe_pool_t *pool = avx2_moe_pool_create(nthreads);
    if (!pool) { fprintf(stderr, "pool create failed\n"); return 1; }

    static MoeDispatchPacket pkt;
    float x[QWEN4_D_MODEL];
    float y[QWEN4_D_MODEL], yr[QWEN4_D_MODEL];
    uint16_t ids[QWEN4_TOP_K];
    float wts[QWEN4_TOP_K];

    uint64_t st = 0x1234567890ABCDEFULL;
    for (int i = 0; i < QWEN4_D_MODEL; i++) {
        st = mix64(st);
        x[i] = ((float)(st >> 40) / 8388608.0f - 1.0f) * 1.5f;
    }
    float sum = 0.0f;
    for (int e = 0; e < QWEN4_TOP_K; e++) {
        st = mix64(st);
        ids[e] = (uint16_t)e;
        wts[e] = 0.05f + (float)(st >> 40) / 8388608.0f * 0.25f;
        sum += wts[e];
    }
    for (int e = 0; e < QWEN4_TOP_K; e++) wts[e] /= sum;

    avx2_moe_pack_from_f32(x, ids, wts, &pkt);
    int rc = avx2_moe_layer(pool, QWEN4_QUANT_Q4_0, layer, &pkt, y);
    ref_layer(layer, &pkt, yr);
    if (rc != QWEN4_MOE_OK) { fprintf(stderr, "layer failed rc=%d\n", rc); return 1; }

    printf("SELFTEST threads=%d\n", avx2_moe_pool_threads(pool));
    int ok = compare("pool vs scalar", y, yr, QWEN4_D_MODEL, 0.999999, 1e-4);

    /* Split GPU||CPU contract: layer_n(k) over experts 0..k-1 plus layer_n(8-k)
     * over the rest must reproduce the full 8-expert layer. */
    static float ya[QWEN4_D_MODEL], yb[QWEN4_D_MODEL], ys[QWEN4_D_MODEL];
    static MoeDispatchPacket pa, pb;
    const int splits[] = {1, 3, 5, 7};
    for (int si = 0; si < 4; si++) {
        const int k = splits[si];
        uint16_t ia[QWEN4_TOP_K]; float wa[QWEN4_TOP_K];
        uint16_t ib[QWEN4_TOP_K]; float wb[QWEN4_TOP_K];
        for (int e = 0; e < k; e++) { ia[e] = ids[e]; wa[e] = wts[e]; }
        for (int e = k; e < QWEN4_TOP_K; e++) { ib[e - k] = ids[e]; wb[e - k] = wts[e]; }
        pack_subset(&pkt, ia, wa, k, &pa);
        pack_subset(&pkt, ib, wb, QWEN4_TOP_K - k, &pb);
        int rc1 = avx2_moe_layer_n(pool, QWEN4_QUANT_Q4_0, layer, &pa, ya, k);
        int rc2 = avx2_moe_layer_n(pool, QWEN4_QUANT_Q4_0, layer, &pb, yb, QWEN4_TOP_K - k);
        for (int i = 0; i < QWEN4_D_MODEL; i++) ys[i] = ya[i] + yb[i];
        char tag[48];
        snprintf(tag, sizeof(tag), "split %d+%d vs full", k, QWEN4_TOP_K - k);
        ok = ok && (rc1 == QWEN4_MOE_OK) && (rc2 == QWEN4_MOE_OK) &&
             compare(tag, ys, y, QWEN4_D_MODEL, 0.999999, 1e-4);
    }

    /* Q3_K runs the same 8 experts through the Q8_K path.  Its math is gated
     * by the Python cross-language test; here we check the path is live. */
    uint8_t *layer3 = NULL;
    if (posix_memalign((void **)&layer3, 4096,
                       (size_t)QWEN4_TOP_K * QWEN4_EXPERT_Q3_K_BYTES) != 0) return 1;
    for (int e = 0; e < QWEN4_TOP_K; e++)
        fill_expert_q3k(layer3 + (size_t)e * QWEN4_EXPERT_Q3_K_BYTES, 0x3000 + e);
    const int rc3 = avx2_moe_layer(pool, QWEN4_QUANT_Q3_K, layer3, &pkt, y);
    printf("  Q3_K path: rc=%d\n", rc3);
    ok = ok && (rc3 == QWEN4_MOE_OK);
    free(layer3);

    printf("SELFTEST %s\n", ok ? "PASS" : "FAIL");
    avx2_moe_pool_destroy(pool);
    free(layer);
    return ok ? 0 : 1;
}

static int bench(int nthreads, int tokens) {
    const int n_cold = QWEN4_N_LAYERS * QWEN4_TOP_K; /* 320 */
    const size_t bytes = (size_t)n_cold * QWEN4_EXPERT_BYTES;

    uint8_t *pool_mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (pool_mem == MAP_FAILED) { perror("mmap"); return 1; }
    for (int i = 0; i < n_cold; i++)
        fill_expert(pool_mem + (size_t)i * QWEN4_EXPERT_BYTES, 0x2000 + (uint64_t)i);

    avx2_moe_pool_t *pool = avx2_moe_pool_create(nthreads);
    if (!pool) { fprintf(stderr, "pool create failed\n"); return 1; }

    static MoeDispatchPacket pkt;
    float x[QWEN4_D_MODEL], y[QWEN4_D_MODEL];
    uint16_t ids[QWEN4_TOP_K];
    float wts[QWEN4_TOP_K];
    uint64_t st = 0xDEADBEEFCAFEF00DULL;
    for (int i = 0; i < QWEN4_D_MODEL; i++) {
        st = mix64(st);
        x[i] = ((float)(st >> 40) / 8388608.0f - 1.0f) * 1.5f;
    }
    for (int e = 0; e < QWEN4_TOP_K; e++) { ids[e] = (uint16_t)e; wts[e] = 0.125f; }
    avx2_moe_pack_from_f32(x, ids, wts, &pkt);

    for (int t = 0; t < 2; t++)
        for (int l = 0; l < QWEN4_N_LAYERS; l++)
            avx2_moe_layer(pool, QWEN4_QUANT_Q4_0,
                           pool_mem + (size_t)l * QWEN4_TOP_K * QWEN4_EXPERT_BYTES,
                           &pkt, y);

    const double t0 = now_sec();
    for (int t = 0; t < tokens; t++)
        for (int l = 0; l < QWEN4_N_LAYERS; l++)
            avx2_moe_layer(pool, QWEN4_QUANT_Q4_0,
                           pool_mem + (size_t)l * QWEN4_TOP_K * QWEN4_EXPERT_BYTES,
                           &pkt, y);
    const double dt = now_sec() - t0;

    const double ms = dt / tokens * 1e3;
    printf("BENCH threads=%d tokens=%d pool_mib=%.1f ms_per_token=%.2f gbs=%.2f\n",
           avx2_moe_pool_threads(pool), tokens, bytes / 1048576.0, ms,
           (double)bytes * tokens / dt / 1e9);

    avx2_moe_pool_destroy(pool);
    munmap(pool_mem, bytes);
    return 0;
}

static int dot_one(const char *wp, const char *xp, const char *op) {
    uint8_t *layer = NULL;
    if (posix_memalign((void **)&layer, 4096, QWEN4_EXPERT_BYTES) != 0) return 1;
    FILE *f = fopen(wp, "rb");
    if (!f || fread(layer, 1, QWEN4_EXPERT_BYTES, f) != QWEN4_EXPERT_BYTES) {
        fprintf(stderr, "bad weight file\n"); return 1;
    }
    fclose(f);

    float x[QWEN4_D_MODEL];
    f = fopen(xp, "rb");
    if (!f || fread(x, sizeof(float), QWEN4_D_MODEL, f) != QWEN4_D_MODEL) {
        fprintf(stderr, "bad activation file\n"); return 1;
    }
    fclose(f);

    avx2_moe_pool_t *pool = avx2_moe_pool_create(1);
    if (!pool) return 1;

    static MoeDispatchPacket pkt;
    uint16_t ids[QWEN4_TOP_K] = {0};
    float wts[QWEN4_TOP_K] = {1.0f, 0, 0, 0, 0, 0, 0, 0};
    avx2_moe_pack_from_f32(x, ids, wts, &pkt);

    float y[QWEN4_D_MODEL];
    const int rc = avx2_moe_layer(pool, QWEN4_QUANT_Q4_0, layer, &pkt, y);
    avx2_moe_pool_destroy(pool);
    free(layer);
    if (rc != QWEN4_MOE_OK) { fprintf(stderr, "layer failed rc=%d\n", rc); return 1; }

    f = fopen(op, "wb");
    if (!f || fwrite(y, sizeof(float), QWEN4_D_MODEL, f) != QWEN4_D_MODEL) return 1;
    fclose(f);
    return 0;
}

static int dot_one_q3k(const char *wp, const char *xp, const char *op) {
    const size_t bytes = QWEN4_EXPERT_Q3_K_BYTES;
    uint8_t *layer = NULL;
    if (posix_memalign((void **)&layer, 4096, bytes) != 0) return 1;
    FILE *f = fopen(wp, "rb");
    if (!f || fread(layer, 1, bytes, f) != bytes) {
        fprintf(stderr, "bad Q3_K weight file\n"); return 1;
    }
    fclose(f);

    float x[QWEN4_D_MODEL];
    f = fopen(xp, "rb");
    if (!f || fread(x, sizeof(float), QWEN4_D_MODEL, f) != QWEN4_D_MODEL) {
        fprintf(stderr, "bad activation file\n"); return 1;
    }
    fclose(f);

    avx2_moe_pool_t *pool = avx2_moe_pool_create(1);
    if (!pool) return 1;

    static MoeDispatchPacket pkt;
    uint16_t ids[QWEN4_TOP_K] = {0};
    float wts[QWEN4_TOP_K] = {1.0f, 0, 0, 0, 0, 0, 0, 0};
    avx2_moe_pack_from_f32(x, ids, wts, &pkt);

    float y[QWEN4_D_MODEL];
    const int rc = avx2_moe_layer(pool, QWEN4_QUANT_Q3_K, layer, &pkt, y);
    avx2_moe_pool_destroy(pool);
    free(layer);
    if (rc != QWEN4_MOE_OK) { fprintf(stderr, "Q3_K layer failed rc=%d\n", rc); return 1; }

    f = fopen(op, "wb");
    if (!f || fwrite(y, sizeof(float), QWEN4_D_MODEL, f) != QWEN4_D_MODEL) return 1;
    fclose(f);
    return 0;
}

static int bench_q3k(int nthreads, int tokens, int gap_us) {
    const int n_cold = QWEN4_N_LAYERS * QWEN4_TOP_K;
    const size_t ebytes = QWEN4_EXPERT_Q3_K_BYTES;
    const size_t bytes = (size_t)n_cold * ebytes;

    uint8_t *pool_mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (pool_mem == MAP_FAILED) { perror("mmap"); return 1; }
    for (int i = 0; i < n_cold; i++)
        fill_expert_q3k(pool_mem + (size_t)i * ebytes, 0x4000 + (uint64_t)i);

    avx2_moe_pool_t *pool = avx2_moe_pool_create(nthreads);
    if (!pool) { fprintf(stderr, "pool create failed\n"); return 1; }

    static MoeDispatchPacket pkt;
    float x[QWEN4_D_MODEL], y[QWEN4_D_MODEL];
    uint16_t ids[QWEN4_TOP_K];
    float wts[QWEN4_TOP_K];
    uint64_t st = 0xC0FFEE1234567890ULL;
    for (int i = 0; i < QWEN4_D_MODEL; i++) {
        st = mix64(st);
        x[i] = ((float)(st >> 40) / 8388608.0f - 1.0f) * 1.5f;
    }
    for (int e = 0; e < QWEN4_TOP_K; e++) { ids[e] = (uint16_t)e; wts[e] = 0.125f; }
    avx2_moe_pack_from_f32(x, ids, wts, &pkt);

    /* gap_us models --serve, where the GPU runs the shared expert for ~0.5 ms
     * between two CPU layers; 0 is the tight cold-DDR4 loop. */
    struct timespec gap = {0, (long)gap_us * 1000};
    for (int t = 0; t < 2; t++)
        for (int l = 0; l < QWEN4_N_LAYERS; l++) {
            avx2_moe_layer(pool, QWEN4_QUANT_Q3_K,
                           pool_mem + (size_t)l * QWEN4_TOP_K * ebytes, &pkt, y);
            if (gap_us > 0) nanosleep(&gap, NULL);
        }

    const double t0 = now_sec();
    for (int t = 0; t < tokens; t++)
        for (int l = 0; l < QWEN4_N_LAYERS; l++) {
            avx2_moe_layer(pool, QWEN4_QUANT_Q3_K,
                           pool_mem + (size_t)l * QWEN4_TOP_K * ebytes, &pkt, y);
            if (gap_us > 0) nanosleep(&gap, NULL);
        }
    const double dt = now_sec() - t0;

    const double ms = dt / tokens * 1e3;
    printf("BENCH3K threads=%d tokens=%d pool_mib=%.1f ms_per_token=%.2f gbs=%.2f\n",
           avx2_moe_pool_threads(pool), tokens, bytes / 1048576.0, ms,
           (double)bytes * tokens / dt / 1e9);
#ifdef QWEN4_MOE_PROFILE
    avx2_moe_profile_dump(avx2_moe_pool_threads(pool), tokens);
#endif

    avx2_moe_pool_destroy(pool);
    munmap(pool_mem, bytes);
    return 0;
}

/* Chunk path vs the per-token layer: same experts, same packets, so the only
 * difference is accumulation order (expert-id order vs top-k rank order). */
static int chunk_test(int nthreads) {
    enum { N = 16 };
    const size_t ebytes = QWEN4_EXPERT_Q3_K_BYTES;
    uint8_t *layer = NULL;
    if (posix_memalign((void **)&layer, 4096, (size_t)QWEN4_N_EXPERTS * ebytes) != 0) return 1;
    for (int e = 0; e < (int)QWEN4_N_EXPERTS; e++)
        fill_expert_q3k(layer + (size_t)e * ebytes, 0x9000 + (uint64_t)e);

    avx2_moe_pool_t *pool = avx2_moe_pool_create(nthreads);
    if (!pool) { fprintf(stderr, "pool create failed\n"); free(layer); return 1; }

    static MoeDispatchPacket pkts[N];
    static float yref[N][QWEN4_D_MODEL], ychunk[N][QWEN4_D_MODEL];
    uint64_t st = 0xC0FFEE1234ULL;
    for (int t = 0; t < N; t++) {
        float x[QWEN4_D_MODEL];
        for (int i = 0; i < QWEN4_D_MODEL; i++) { st = mix64(st); x[i] = ((float)(st >> 40) / 8388608.0f - 1.0f) * 1.5f; }
        /* 8 distinct experts out of 256 */
        uint16_t ids[QWEN4_TOP_K];
        float wts[QWEN4_TOP_K], sum = 0.0f;
        for (int e = 0; e < QWEN4_TOP_K; e++) {
            for (;;) {
                st = mix64(st);
                uint16_t cand = (uint16_t)((st >> 33) % QWEN4_N_EXPERTS);
                int dup = 0;
                for (int j = 0; j < e; j++) if (ids[j] == cand) { dup = 1; break; }
                if (!dup) { ids[e] = cand; break; }
            }
            st = mix64(st);
            wts[e] = 0.05f + (float)(st >> 40) / 8388608.0f * 0.25f;
            sum += wts[e];
        }
        for (int e = 0; e < QWEN4_TOP_K; e++) wts[e] /= sum;
        avx2_moe_pack_from_f32(x, ids, wts, &pkts[t]);
    }

    int ok = 1;
    for (int t = 0; t < N; t++) {
        int rc = avx2_moe_layer(pool, QWEN4_QUANT_Q3_K, layer, &pkts[t], yref[t]);
        if (rc != QWEN4_MOE_OK) { fprintf(stderr, "layer t=%d rc=%d\n", t, rc); ok = 0; }
    }
    int rc = avx2_moe_chunk(pool, QWEN4_QUANT_Q3_K, layer, pkts, N, &ychunk[0][0]);
    printf("chunk rc=%d (N=%d)\n", rc, N);
    ok = ok && (rc == QWEN4_MOE_OK);
    for (int t = 0; t < N; t++) {
        char tag[32];
        snprintf(tag, sizeof tag, "chunk vs layer t=%d", t);
        ok = compare(tag, ychunk[t], yref[t], QWEN4_D_MODEL, 0.999999, 1e-4) && ok;
    }

    printf("CHUNK %s\n", ok ? "PASS" : "FAIL");
    avx2_moe_pool_destroy(pool);
    free(layer);
    return ok ? 0 : 1;
}

static uint8_t *read_blob(const char *p, size_t n) {
    uint8_t *b = NULL;
    if (posix_memalign((void **)&b, 64, n) != 0) return NULL;
    FILE *f = fopen(p, "rb");
    if (!f || fread(b, 1, n, f) != n) { free(b); return NULL; }
    fclose(f);
    return b;
}

/* --dotiq <type> <W> <X> <OUT> <nrow> <nbin>: one IQ row dot per output row. */
static int dot_iq(int type, const char *wp, const char *xp, const char *op, int nrow, int nbin) {
    const int bb = avx2_moe_iq_block_bytes(type);
    if (bb <= 0 || nbin <= 0 || nrow <= 0) return 1;
    uint8_t *W = read_blob(wp, (size_t)nrow * nbin * bb);
    uint8_t *X = read_blob(xp, (size_t)nbin * sizeof(block_q8_K));
    if (!W || !X) { free(W); free(X); return 1; }
    float *y = malloc((size_t)nrow * sizeof(float));
    for (int r = 0; r < nrow; r++)
        y[r] = avx2_moe_dot_iq_pub(type, W + (size_t)r * nbin * bb, (const block_q8_K *)X, nbin);
    FILE *f = fopen(op, "wb");
    int ok = f && fwrite(y, sizeof(float), (size_t)nrow, f) == (size_t)nrow;
    if (f) fclose(f);
    free(W); free(X); free(y);
    return ok ? 0 : 1;
}

/* --ggufmoe <gate> <gt> <up> <ut> <down> <dt> <X> <OUT>: mixed-type layer. */
static int gguf_moe(const char *gp, int gt, const char *up_, int ut,
                    const char *dp, int dt, const char *xp, const char *op, int nthreads) {
    const size_t nbi = QWEN4_D_MODEL / 256u, nbf = QWEN4_D_FF / 256u;
    const size_t gsz = (size_t)QWEN4_TOP_K * QWEN4_D_FF * nbi * avx2_moe_iq_block_bytes(gt);
    const size_t usz = (size_t)QWEN4_TOP_K * QWEN4_D_FF * nbi * avx2_moe_iq_block_bytes(ut);
    const size_t dsz = (size_t)QWEN4_TOP_K * QWEN4_D_MODEL * nbf * avx2_moe_iq_block_bytes(dt);
    uint8_t *g = read_blob(gp, gsz), *u = read_blob(up_, usz), *d = read_blob(dp, dsz);
    float x[QWEN4_D_MODEL];
    FILE *f = fopen(xp, "rb");
    int ok = f && fread(x, sizeof(float), QWEN4_D_MODEL, f) == QWEN4_D_MODEL;
    if (f) fclose(f);
    if (!g || !u || !d || !ok) { free(g); free(u); free(d); return 1; }
    avx2_moe_pool_t *pool = avx2_moe_pool_create(nthreads);
    static MoeDispatchPacket pkt;
    uint16_t ids[QWEN4_TOP_K];
    float wts[QWEN4_TOP_K];
    for (int e = 0; e < QWEN4_TOP_K; e++) { ids[e] = (uint16_t)e; wts[e] = 0.05f * (float)(e + 1); }
    avx2_moe_pack_from_f32(x, ids, wts, &pkt);
    float y[QWEN4_D_MODEL];
    int rc = avx2_moe_layer_gguf(pool, &pkt, g, gt, u, ut, d, dt, y);
    avx2_moe_pool_destroy(pool);
    free(g); free(u); free(d);
    if (rc != QWEN4_MOE_OK) return 1;
    f = fopen(op, "wb");
    ok = f && fwrite(y, sizeof(float), QWEN4_D_MODEL, f) == QWEN4_D_MODEL;
    if (f) fclose(f);
    return ok ? 0 : 1;
}


/* --bench-iq: per-type 6-thread GGUF throughput + exact 120-tensor mix. */
static int bench_iq(int nthreads, int tokens) {
    const int nex = QWEN4_TOP_K, nbi = QWEN4_D_MODEL / 256u, nbf = QWEN4_D_FF / 256u;
    struct { int t; double mbtok; } mix[] = {
        {21, 237.85}, {22, 59.04}, {18, 32.20}, {16, 23.82}, {17, 21.81}, {29, 3.69}};
    const int NM = (int)(sizeof(mix) / sizeof(mix[0]));
    float x[QWEN4_D_MODEL];
    for (int i = 0; i < QWEN4_D_MODEL; i++) x[i] = (float)((i * 1103515245u + 12345u) % 2001) / 1000.0f - 1.0f;
    avx2_moe_pool_t *pool = avx2_moe_pool_create(nthreads);
    if (!pool) return 1;
    static MoeDispatchPacket pkt;
    uint16_t ids[QWEN4_TOP_K]; float wts[QWEN4_TOP_K];
    for (int e = 0; e < QWEN4_TOP_K; e++) { ids[e] = (uint16_t)e; wts[e] = 0.05f * (float)(e + 1); }
    avx2_moe_pack_from_f32(x, ids, wts, &pkt);
    float y[QWEN4_D_MODEL];
    double gbs[NM], total_ms = 0.0, total_mb = 0.0;
    printf("bench-iq: 6-thread GGUF IQ routed-expert throughput\n");
    for (int m = 0; m < NM; m++) {
        const int t = mix[m].t, bb = avx2_moe_iq_block_bytes(t);
        const size_t gsz = (size_t)nex * QWEN4_D_FF * nbi * bb;
        const size_t dsz = (size_t)nex * QWEN4_D_MODEL * nbf * bb;
        uint8_t *g = malloc(gsz), *u = malloc(gsz), *d = malloc(dsz);
        if (!g || !u || !d) return 1;
        memset(g, 0x11, gsz); memset(u, 0x11, gsz); memset(d, 0x11, dsz);
        for (size_t o = 0; o + 1 < gsz; o += bb) { g[o]=0; g[o+1]=0x38; u[o]=0; u[o+1]=0x38; }
        for (size_t o = 0; o + 1 < dsz; o += bb) { d[o]=0; d[o+1]=0x38; }
        for (int w = 0; w < 5; w++) avx2_moe_layer_gguf(pool, &pkt, g, t, u, t, d, t, y);
        double tt = now_sec();
        const int REP = 40;
        for (int r = 0; r < REP; r++) avx2_moe_layer_gguf(pool, &pkt, g, t, u, t, d, t, y);
        double el = now_sec() - tt;
        double bytes = (double)REP * nex * (2.0 * QWEN4_D_FF * nbi + QWEN4_D_MODEL * nbf) * bb;
        gbs[m] = bytes / (el * 1e9);
        printf("  IQ%-6d  %6.2f GB/s\n", t, gbs[m]);
        total_ms += mix[m].mbtok / gbs[m];
        total_mb += mix[m].mbtok;
        free(g); free(u); free(d);
    }
    printf("  exact 120-tensor mix: %.1f ms/token  %.2f GB/s  (%.1f MB/token)\n",
           total_ms, total_mb / total_ms, total_mb);
    avx2_moe_pool_destroy(pool);
    return 0;
}

int main(int argc, char **argv) {
    int nthreads = 0; /* 0 -> QWEN4_MOE_DEFAULT_THREADS */
    const char *mode = NULL, *a1 = NULL, *a2 = NULL, *a3 = NULL;
    const char *iq_type = NULL, *iq_w = NULL, *iq_x = NULL, *iq_out = NULL;
    const char *gm_g = NULL, *gm_u = NULL, *gm_d = NULL, *gm_x = NULL, *gm_out = NULL;
    int iq_nrow = 0, iq_nbin = 0, gm_gt = 0, gm_ut = 0, gm_dt = 0;
    int tokens = 5;
    int gap_us = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--selftest")) mode = argv[i];
        else if (!strcmp(argv[i], "--chunk")) mode = argv[i];
        else if (!strcmp(argv[i], "--bench")) {
            mode = argv[i];
            if (i + 1 < argc && argv[i + 1][0] != '-') tokens = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bench3k")) {
            mode = argv[i];
            if (i + 1 < argc && argv[i + 1][0] != '-') tokens = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bench-iq")) {
            mode = argv[i];
            if (i + 1 < argc && argv[i + 1][0] != '-') tokens = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--dot") && i + 3 < argc) {
            mode = argv[i]; a1 = argv[i + 1]; a2 = argv[i + 2]; a3 = argv[i + 3]; i += 3;
        } else if (!strcmp(argv[i], "--dot3k") && i + 3 < argc) {
            mode = argv[i]; a1 = argv[i + 1]; a2 = argv[i + 2]; a3 = argv[i + 3]; i += 3;
        } else if (!strcmp(argv[i], "--dotiq") && i + 6 < argc) {
            mode = argv[i]; iq_type = argv[i + 1]; iq_w = argv[i + 2]; iq_x = argv[i + 3];
            iq_out = argv[i + 4]; iq_nrow = atoi(argv[i + 5]); iq_nbin = atoi(argv[i + 6]);
            i += 6;
        } else if (!strcmp(argv[i], "--ggufmoe") && i + 8 < argc) {
            mode = argv[i];
            gm_g = argv[i + 1]; gm_gt = atoi(argv[i + 2]);
            gm_u = argv[i + 3]; gm_ut = atoi(argv[i + 4]);
            gm_d = argv[i + 5]; gm_dt = atoi(argv[i + 6]);
            gm_x = argv[i + 7]; gm_out = argv[i + 8];
            i += 8;
        } else if (!strcmp(argv[i], "--gap-us") && i + 1 < argc) {
            gap_us = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            nthreads = atoi(argv[++i]);
        } else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!mode) {
        fprintf(stderr, "usage: %s --selftest | --bench [tokens] | --dot|--dot3k W X OUT [--threads N]\n",
                argv[0]);
        return 2;
    }
    if (!strcmp(mode, "--selftest")) return selftest(nthreads);
    if (!strcmp(mode, "--chunk")) return chunk_test(nthreads);
    if (!strcmp(mode, "--bench")) return bench(nthreads, tokens);
    if (!strcmp(mode, "--bench3k")) return bench_q3k(nthreads, tokens, gap_us);
    if (!strcmp(mode, "--bench-iq")) return bench_iq(nthreads, tokens);
    if (!strcmp(mode, "--dot3k")) return dot_one_q3k(a1, a2, a3);
    if (!strcmp(mode, "--dotiq")) return dot_iq(atoi(iq_type), iq_w, iq_x, iq_out, iq_nrow, iq_nbin);
    if (!strcmp(mode, "--ggufmoe")) return gguf_moe(gm_g, gm_gt, gm_u, gm_ut, gm_d, gm_dt, gm_x, gm_out, nthreads);
    return dot_one(a1, a2, a3);
}
