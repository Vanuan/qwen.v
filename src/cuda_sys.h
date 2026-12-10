// cuda_sys.h — libc bits the V type checker cannot express directly.
//
// `struct rlimit` is not visible through V's `C.` namespace (only translation
// units that include <sys/resource.h> see the struct), so the diagnostic the
// pinned-memory path needs lives here as a static inline.

#ifndef QWEN4_CUDA_SYS_H
#define QWEN4_CUDA_SYS_H

#include <sys/resource.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <time.h>

// --serve streams one token per line; stdout is a pipe there, so libc would
// otherwise buffer until exit.
static inline void qw4_flush_stdout(void) {
    fflush(stdout);
}

// Extract the 8 expert ids and weights from a MoeDispatchPacket (weight at 2560,
// id at 2592 per moe_packet.cuh). Used by prefill's CPU CSR builder.
static inline void qw4_packet_experts(const void *pkt, int *ids8, float *w8) {
    const unsigned char *p = (const unsigned char *)pkt;
    for (int e = 0; e < 8; ++e) {
        ids8[e] = (int)((unsigned)p[2592 + 2 * e] | ((unsigned)p[2592 + 2 * e + 1] << 8));
        memcpy(&w8[e], p + 2560 + 4 * e, 4);
    }
}

// Overwrite the first n expert ids/weights of a packet (the split GPU||CPU
// decode packs the CPU-miss experts into slots 0..n-1 of a stack copy).
static inline void qw4_packet_set_first(void *pkt, const int *ids, const float *w, int n) {
    unsigned char *p = (unsigned char *)pkt;
    for (int e = 0; e < n && e < 8; ++e) {
        p[2592 + 2 * e] = (unsigned char)(ids[e] & 0xFF);
        p[2593 + 2 * e] = (unsigned char)((ids[e] >> 8) & 0xFF);
        memcpy(p + 2560 + 4 * e, &w[e], 4);
    }
}

static inline int qw4_write_file(const char *path, const void *p, unsigned long long n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const size_t w = fwrite(p, 1, (size_t)n, f);
    fclose(f);
    return w == (size_t)n ? 0 : -1;
}

// Read-only zero-copy view of a GGUF tensor (host tensors: token_embd + routed
// experts). `off` must be page-aligned; `len` covers the tensor plus any tail.
static inline void *qw4_mmap_file(int fd, unsigned long long off, unsigned long long len) {
    void *p = mmap(NULL, (size_t)len, PROT_READ, MAP_PRIVATE, fd, (off_t)off);
    return (p == MAP_FAILED) ? NULL : p;
}
static inline int qw4_munmap_file(void *p, unsigned long long len) {
    return munmap(p, (size_t)len);
}
static inline unsigned long long qw4_lseek_size(int fd) {
    off_t cur = lseek(fd, 0, SEEK_CUR);
    off_t end = lseek(fd, 0, SEEK_END);
    if (cur >= 0) lseek(fd, cur, SEEK_SET);
    return (unsigned long long)end;
}

// Router weights reach the GPU as AoS Q8_0 blocks [rows][nb][34]; the scorer
// wants [qs: rows*nb*32][d: rows*nb*2] so every lane reads contiguous codes.
// `src` and `dst` must be disjoint (both live in the pinned prefill staging).
static inline void qw4_q8_soa_permute(const void *src, void *dst, int rows, int nb) {
    const unsigned char *s = (const unsigned char *)src;
    unsigned char *d = (unsigned char *)dst;
    unsigned char *dqs = d;
    unsigned char *dd = d + (size_t)rows * (size_t)nb * 32u;
    for (int r = 0; r < rows; ++r) {
        const unsigned char *sr = s + (size_t)r * (size_t)nb * 34u;
        unsigned char *qr = dqs + (size_t)r * (size_t)nb * 32u;
        unsigned char *dr = dd + (size_t)r * (size_t)nb * 2u;
        for (int b = 0; b < nb; ++b) {
            memcpy(qr + (size_t)b * 32u, sr + (size_t)b * 34u + 2u, 32u);
            dr[b * 2] = sr[b * 34];
            dr[b * 2 + 1] = sr[b * 34 + 1];
        }
    }
}

// 64-bit anonymous mapping. V's builtin C.mmap takes a 32-bit length, which
// cannot express the 18 GiB expert pool. MAP_NORESERVE lets the loader fault
// pages in as it fills them.
//
// Do NOT add MADV_HUGEPAGE here: with `defrag=madvise` the kernel does
// synchronous compaction per 2 MiB page, which made the 13.8 GiB fill take
// 81 s instead of 19 s on this host and still ended with zero huge pages.
static inline void *qw4_mmap_anon(unsigned long long len) {
    void *p = mmap(NULL, (size_t)len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

static inline int qw4_munmap_anon(void *p, unsigned long long len) {
    return munmap(p, (size_t)len);
}

// Returns RLIMIT_MEMLOCK.rlim_cur in bytes, or 0 if getrlimit fails.
static inline unsigned long long qw4_memlock_limit(void) {
    struct rlimit r;
    if (getrlimit(RLIMIT_MEMLOCK, &r) != 0) return 0;
    return (unsigned long long)r.rlim_cur;
}

// Buffered read-only open for the artifact loader (the Engram path keeps its
// own O_DIRECT open). Returns -1 on failure.
static inline int qw4_open_rdonly(const char *path) {
    return open(path, O_RDONLY);
}

// Drop a just-consumed file range from the page cache. The 19.7 GiB core is
// streamed once, so buffering it would double-reside it in RAM and force swap.
static inline int qw4_fadvise_dontneed(int fd, unsigned long long off,
                                       unsigned long long len) {
    return posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
}

// V has no direct memset; zeroing device regions streams this pinned buffer.
static inline void qw4_memset0(void *p, unsigned long long n) {
    memset(p, 0, (size_t)n);
}

// Monotonic microseconds for kernel timing (never wall-clock jumps).
static inline unsigned long long qw4_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000ull + (unsigned long long)ts.tv_nsec / 1000ull;
}

// The v3 header stores config.json's rope_theta as float bits in a u32 slot.
static inline float qw4_bits_to_f32(unsigned bits) {
    union { unsigned u; float f; } v;
    v.u = bits;
    return v.f;
}

// Reinterpret a 64-bit payload as an IEEE-754 double (GGUF F64 metadata).
static inline double qw4_bits_to_f64(unsigned long long bits) {
    union { unsigned long long u; double d; } v;
    v.u = bits;
    return v.d;
}

// One PLE n-gram row id, bit-identical to
// `Qwen4MoeTextNGramEmbedding.forward`: the token at distance s (0 = newest)
// multiplies `layer_multipliers[s]`, the products are XORed together in 64-bit
// two's-complement wrap, and the result is reduced with a true (non-negative)
// modulo.  V 0.5.3's `*%`/`+%` silently evaluate to 0, so this lives in C.
static inline unsigned long long qw4_ple_row(unsigned long long t0,
                                             unsigned long long t1,
                                             unsigned long long t2, int n,
                                             unsigned long long m0,
                                             unsigned long long m1,
                                             unsigned long long m2,
                                             unsigned long long size,
                                             unsigned long long off) {
    unsigned long long mixed = t0 * m0;
    if (n > 1) mixed ^= t1 * m1;
    if (n > 2) mixed ^= t2 * m2;
    long long r = (long long)mixed % (long long)size;
    if (r < 0) r += (long long)size;
    return off + (unsigned long long)r;
}

// xoshiro256++ / splitmix64.  Every operation below can overflow u64, and V's
// unsigned overflow behaviour is not something to rely on, so the generator
// lives in C where wrapping is defined.
static inline unsigned long long qw4_seed_word(unsigned long long seed, int i) {
    unsigned long long z = seed + (unsigned long long)(i + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline unsigned long long qw4_rotl64(unsigned long long x, int k) {
    return (x << k) | (x >> (64 - k));
}

// Advances the four-word state in place and returns the next output word.
static inline unsigned long long qw4_xoshiro_next(unsigned long long *s) {
    const unsigned long long res = qw4_rotl64(s[0] + s[3], 23) + s[0];
    const unsigned long long t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = qw4_rotl64(s[3], 45);
    return res;
}

#endif // QWEN4_CUDA_SYS_H
