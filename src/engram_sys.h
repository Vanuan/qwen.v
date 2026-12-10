// engram_sys.h — the only place that touches <linux/io_uring.h>.
//
// V's builtin module already declares `syscall(number i32, va ...voidptr) i32`
// and the libc file calls, so redeclaring them from V invites prototype clashes
// (size_t is `unsigned long`, `off_t` is `long`, V's u64 is `unsigned long long`).
// Static-inline wrappers named `qw4_*` keep every syscall, struct layout and
// sign conversion in C, where the kernel headers define them.
//
// Return/param types mirror V's C mapping exactly (i64 = long long,
// u64 = unsigned long long, u32 = unsigned int, i32 = int) so the prototypes V
// emits agree with these definitions. Header-only: no object file, no liburing.

#ifndef QWEN4_ENGRAM_SYS_H
#define QWEN4_ENGRAM_SYS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/io_uring.h>

// ---------------------------------------------------------------- syscalls

static inline long long qw4_uring_setup(unsigned entries, void *params) {
    return (long long)syscall(__NR_io_uring_setup, entries, (struct io_uring_params *)params);
}

static inline long long qw4_uring_enter(int fd, unsigned to_submit, unsigned min_complete,
                                        unsigned flags) {
    return (long long)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags,
                              (void *)0, (size_t)0);
}

static inline long long qw4_uring_register(int fd, unsigned opcode, const void *arg,
                                           unsigned nr_args) {
    return (long long)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

// ---- io_uring_params accessors (V only ever sees an opaque byte buffer) ----

static inline unsigned qw4_params_sq_entries(const void *p) {
    return ((const struct io_uring_params *)p)->sq_entries;
}
static inline unsigned qw4_params_cq_entries(const void *p) {
    return ((const struct io_uring_params *)p)->cq_entries;
}
static inline unsigned qw4_params_features(const void *p) {
    return ((const struct io_uring_params *)p)->features;
}
static inline unsigned qw4_sqoff_head(const void *p) {
    return ((const struct io_uring_params *)p)->sq_off.head;
}
static inline unsigned qw4_sqoff_tail(const void *p) {
    return ((const struct io_uring_params *)p)->sq_off.tail;
}
static inline unsigned qw4_sqoff_ring_mask(const void *p) {
    return ((const struct io_uring_params *)p)->sq_off.ring_mask;
}
static inline unsigned qw4_sqoff_array(const void *p) {
    return ((const struct io_uring_params *)p)->sq_off.array;
}
static inline unsigned qw4_cqoff_head(const void *p) {
    return ((const struct io_uring_params *)p)->cq_off.head;
}
static inline unsigned qw4_cqoff_tail(const void *p) {
    return ((const struct io_uring_params *)p)->cq_off.tail;
}
static inline unsigned qw4_cqoff_ring_mask(const void *p) {
    return ((const struct io_uring_params *)p)->cq_off.ring_mask;
}
static inline unsigned qw4_cqoff_cqes(const void *p) {
    return ((const struct io_uring_params *)p)->cq_off.cqes;
}
static inline unsigned qw4_sq_ring_size(const void *p) {
    const struct io_uring_params *q = (const struct io_uring_params *)p;
    return q->sq_off.array + q->sq_entries * (unsigned)sizeof(unsigned);
}
static inline unsigned qw4_cq_ring_size(const void *p) {
    const struct io_uring_params *q = (const struct io_uring_params *)p;
    return q->cq_off.cqes + q->cq_entries * (unsigned)sizeof(struct io_uring_cqe);
}

// ---- ring indices, with the ordering the kernel requires ----

static inline unsigned qw4_ring_load_plain(void *base, unsigned off) {
    return *(unsigned *)((char *)base + off);
}
static inline void qw4_ring_store_plain(void *base, unsigned off, unsigned v) {
    *(unsigned *)((char *)base + off) = v;
}
static inline unsigned qw4_ring_load_acquire(void *base, unsigned off) {
    return __atomic_load_n((unsigned *)((char *)base + off), __ATOMIC_ACQUIRE);
}
static inline void qw4_ring_store_release(void *base, unsigned off, unsigned v) {
    __atomic_store_n((unsigned *)((char *)base + off), v, __ATOMIC_RELEASE);
}

// ---- SQE / CQE ----

static inline void qw4_sqe_read_fixed(void *sqe, int fd, void *addr, unsigned len,
                                      unsigned long long off, unsigned buf_index,
                                      unsigned long long user_data) {
    struct io_uring_sqe *s = (struct io_uring_sqe *)sqe;
    memset(s, 0, sizeof(*s));
    s->opcode = IORING_OP_READ_FIXED;
    s->fd = fd;
    s->off = (unsigned long long)off;
    s->addr = (unsigned long long)(uintptr_t)addr;
    s->len = len;
    s->buf_index = (unsigned short)buf_index;
    s->user_data = user_data; /* reap() keys the completion back to its slot */
}

static inline unsigned long long qw4_cqe_user_data(const void *cqe) {
    return ((const struct io_uring_cqe *)cqe)->user_data;
}
static inline int qw4_cqe_res(const void *cqe) {
    return (int)((const struct io_uring_cqe *)cqe)->res;
}

// ---- mapping / file helpers ----

// NULL on failure, so V never compares against MAP_FAILED.
static inline void *qw4_mmap_ring(unsigned len, int fd, unsigned long long off) {
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   fd, (off_t)off);
    return p == MAP_FAILED ? NULL : p;
}
static inline int qw4_munmap_ring(void *p, unsigned len) {
    return munmap(p, len);
}

static inline int qw4_open_rdonly_direct(const char *path) {
    return open(path, O_RDONLY | O_DIRECT);
}
static inline int qw4_open_create(const char *path) {
    return open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
}
static inline long long qw4_pread(int fd, void *buf, unsigned long long n, long long off) {
    return (long long)pread(fd, buf, (size_t)n, (off_t)off);
}
static inline long long qw4_pwrite(int fd, const void *buf, unsigned long long n, long long off) {
    return (long long)pwrite(fd, buf, (size_t)n, (off_t)off);
}
static inline int qw4_ftruncate(int fd, long long len) {
    return ftruncate(fd, (off_t)len);
}

// IEEE-754 half -> float. Portable (no -mf16c on the V host build).
static inline float qw4_f16_to_f32(unsigned short h) {
    const unsigned int s = (h & 0x8000u) << 16;
    unsigned int e = (h >> 10) & 0x1fu;
    unsigned int m = h & 0x3ffu;
    unsigned int bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 127 - 15 + 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3ffu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
// IEEE-754 single -> half, round-to-nearest-even. Used by the CPU KV-cache
// quantiser to write the fp16 block scale that the attention kernels read.
static inline unsigned short qw4_f32_to_f16(float f) {
    unsigned int x;
    memcpy(&x, &f, 4);
    const unsigned int sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    unsigned int mant = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu) {
        return (unsigned short)(sign | 0x7c00u | (mant ? 0x200u : 0));
    }
    if (exp <= 0) {
        // subnormal or underflow to zero
        if (exp < -10) return (unsigned short)sign;
        mant |= 0x800000u;
        const int shift = 14 - exp;
        unsigned int m = mant >> shift;
        if (shift > 0 && ((mant >> (shift - 1)) & 1u)) m += 1; // round
        return (unsigned short)(sign | m);
    }
    if (exp >= 31) return (unsigned short)(sign | 0x7c00u); // overflow to inf
    // round to nearest even on the low 13 bits
    unsigned int m = mant >> 13;
    const unsigned int rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m += 1;
        if (m & 0x400u) { m = 0; exp += 1; }
    }
    if (exp >= 31) return (unsigned short)(sign | 0x7c00u);
    return (unsigned short)(sign | ((unsigned int)exp << 10) | m);
}

// 4096-aligned staging. NULL on failure.
static inline void *qw4_aligned_alloc(unsigned long long align, unsigned long long size) {
    void *p = NULL;
    if (posix_memalign(&p, (size_t)align, (size_t)size) != 0) return NULL;
    return p;
}

// Returns 0 when the V-side constants match this kernel's headers. The G3.1
// selftest calls this before any submission, so a header/ABI change fails loudly.
static inline int qw4_uring_abi_check(void) {
    if (sizeof(struct io_uring_params) != 120) return 1;
    if (sizeof(struct io_uring_sqe) != 64) return 2;
    if (sizeof(struct io_uring_cqe) != 16) return 3;
    if (IORING_OP_READ_FIXED != 4) return 4;
    if (IORING_REGISTER_BUFFERS != 0) return 5;
    if (IORING_ENTER_GETEVENTS != 1) return 6;
    return 0;
}

#endif // QWEN4_ENGRAM_SYS_H
