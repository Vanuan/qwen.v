// engram_io.v — O_DIRECT row addressing, a 32 x 8 KiB fixed-buffer io_uring
// ring, and the G3.1 host self-test.
//
// The Engram table is 160,003,584 rows of 72 B (11.52 GB) and is never mapped:
// every lookup reads one row straight into a pinned 4 KiB-aligned staging ring.
// Because rows are 72 B, a row can straddle a page, so the read is always
// page-aligned and either 4 KiB or 8 KiB:
//
//     byte_off = row * 72
//     lba      = byte_off & ~4095
//     in_slot  = byte_off & 4095
//     read_len = (in_slot + 72 <= 4096) ? 4096 : 8192
//
// io_uring is probed at open time. This sandbox blocks the io_uring syscalls
// (EPERM before seccomp allows them), so the same ring falls back to O_DIRECT
// pread with identical byte semantics; the backend is reported, never guessed.
// The ring itself is never allocated here when the caller owns a pinned
// CU_MEMHOSTALLOC_DEVICEMAP buffer -- the arena passes its own 4 KiB-aligned
// base and the GPU device pointer is derived from it.

module main

import os

#include "engram_sys.h"

// ---------------------------------------------------------------- syscalls

fn C.qw4_uring_setup(entries u32, params voidptr) i64
fn C.qw4_uring_enter(fd int, to_submit u32, min_complete u32, flags u32) i64
fn C.qw4_uring_register(fd int, opcode u32, arg voidptr, nr_args u32) i64

fn C.qw4_params_sq_entries(p voidptr) u32
fn C.qw4_params_cq_entries(p voidptr) u32
fn C.qw4_params_features(p voidptr) u32
fn C.qw4_sqoff_head(p voidptr) u32
fn C.qw4_sqoff_tail(p voidptr) u32
fn C.qw4_sqoff_ring_mask(p voidptr) u32
fn C.qw4_sqoff_array(p voidptr) u32
fn C.qw4_cqoff_head(p voidptr) u32
fn C.qw4_cqoff_tail(p voidptr) u32
fn C.qw4_cqoff_ring_mask(p voidptr) u32
fn C.qw4_cqoff_cqes(p voidptr) u32
fn C.qw4_sq_ring_size(p voidptr) u32
fn C.qw4_cq_ring_size(p voidptr) u32

fn C.qw4_ring_load_plain(base voidptr, off u32) u32
fn C.qw4_ring_store_plain(base voidptr, off u32, v u32)
fn C.qw4_ring_load_acquire(base voidptr, off u32) u32
fn C.qw4_ring_store_release(base voidptr, off u32, v u32)

fn C.qw4_sqe_read_fixed(sqe voidptr, fd int, addr voidptr, len u32, off u64, buf_index u32, user_data u64)
fn C.qw4_cqe_user_data(cqe voidptr) u64
fn C.qw4_cqe_res(cqe voidptr) int
fn C.qw4_uring_abi_check() int

fn C.qw4_mmap_ring(len u32, fd int, off u64) voidptr
fn C.qw4_munmap_ring(p voidptr, len u32) int
fn C.qw4_open_rdonly_direct(path &char) int
fn C.qw4_open_create(path &char) int
fn C.qw4_pread(fd int, buf voidptr, n u64, off i64) i64
fn C.qw4_pwrite(fd int, buf voidptr, n u64, off i64) i64
fn C.qw4_ftruncate(fd int, len i64) int
fn C.qw4_aligned_alloc(align u64, size u64) voidptr
fn C.qw4_f16_to_f32(h u16) f32
fn C.nearbyintf(x f32) f32

fn C.__errno_location() &int

// ------------------------------------------------------------------ consts

const engram_page = 4096
const engram_slots = 32
const engram_slot_bytes = 8192
const engram_ring_bytes = engram_slots * engram_slot_bytes // 256 KiB

const uring_register_buffers = u32(0)
const uring_enter_getevents = u32(1)
const uring_off_cq_ring = u64(0x8000000)
const uring_off_sqes = u64(0x10000000)

const engram_selftest_pages = 4096 // 16 MiB sparse image
const engram_selftest_filled_pages = 1024 // first 4 MiB carry a known pattern
const engram_selftest_lookups = 10000
const engram_selftest_batch = 8
const engram_selftest_ple_rows = 16

// Output of gather_q8_1: int8 q8[2048] | float d8[64] | float s8[64].
pub const engram_q8_1_bytes = 2560

pub enum EngramBackend {
	uring
	pread
}

@[inline]
fn ptr_off(p voidptr, n i64) voidptr {
	return unsafe { voidptr(u64(p) + u64(n)) }
}

@[inline]
fn c_errno() int {
	return unsafe { *C.__errno_location() }
}

// ------------------------------------------------------------------- rows

pub struct RowSpan {
pub:
	lba      i64 // 4 KiB-aligned file offset of the enclosing page
	in_slot  u32 // byte offset of the row inside the 8 KiB slot
	read_len u32 // 4096, or 8192 when the row straddles a page
}

pub fn engram_row_span(row i64) RowSpan {
	return engram_row_span_fmt(row, i64(engram_bpr), 0)
}

// Generalized row addressing for either the Q4_0 `.q4e` store (72 B/row,
// data_start 0) or the Q8_0 `ngram-Q8_0.gguf` store (136 B/row, data_start 192).
pub fn engram_row_span_fmt(row i64, bpr i64, data_start u64) RowSpan {
	base := i64(data_start) + row * bpr
	lba := base & ~i64(engram_page - 1)
	in_slot := u32(base & i64(engram_page - 1))
	need := in_slot + u32(bpr)
	read_len := if need <= u32(engram_page) { u32(engram_page) } else { u32(engram_slot_bytes) }
	return RowSpan{
		lba:      lba
		in_slot:  in_slot
		read_len: read_len
	}
}

// ------------------------------------------------------------------- ring

pub struct EngramIo {
pub mut:
	fd          int = -1
	ring_fd     int = -1
	backend     EngramBackend = .pread
	uring_errno int

	// On-disk row format: Q4_0 `.q4e` (72 B, data_start 0) or Q8_0 GGUF (136 B,
	// data_start 192). `q8_0` selects the unpack branch in gather_q8_1.
	row_bytes  u32 = engram_bpr
	data_start u64
	q8_0       bool

	// 32 x 8 KiB staging. Either owned (posix_memalign) or supplied by the arena
	// (cuMemHostAlloc with CU_MEMHOSTALLOC_DEVICEMAP).
	ring      voidptr
	owns_ring bool

	// io_uring mappings
	sq_base     voidptr
	cq_base     voidptr
	sqe_base    voidptr
	sq_map_len  u32
	cq_map_len  u32
	sqe_map_len u32

	sq_head_off   u32
	sq_tail_off   u32
	sq_mask_off   u32
	sq_array_off  u32
	cq_head_off   u32
	cq_tail_off   u32
	cq_mask_off   u32
	cq_cqe_off    u32
	sq_mask       u32
	cq_mask       u32
	sq_entries    u32
	cq_entries    u32

	// per-slot bookkeeping; one outstanding read per slot
	busy      [engram_slots]bool
	res       [engram_slots]i64
	need      [engram_slots]u32
	in_slot   [engram_slots]u32
	next_slot int
}

@[inline]
fn (io &EngramIo) slot_ptr(slot int) voidptr {
	return ptr_off(io.ring, i64(slot) * i64(engram_slot_bytes))
}

@[inline]
fn (io &EngramIo) row_span(row i64) RowSpan {
	return engram_row_span_fmt(row, i64(io.row_bytes), io.data_start)
}

fn (mut io EngramIo) free_ring() {
	if io.owns_ring && io.ring != voidptr(0) {
		C.free(io.ring)
	}
	io.ring = voidptr(0)
	io.owns_ring = false
}

fn (mut io EngramIo) close_uring() {
	if io.sqe_base != voidptr(0) {
		C.qw4_munmap_ring(io.sqe_base, io.sqe_map_len)
		io.sqe_base = voidptr(0)
	}
	if io.cq_base != voidptr(0) {
		C.qw4_munmap_ring(io.cq_base, io.cq_map_len)
		io.cq_base = voidptr(0)
	}
	if io.sq_base != voidptr(0) {
		C.qw4_munmap_ring(io.sq_base, io.sq_map_len)
		io.sq_base = voidptr(0)
	}
	if io.ring_fd >= 0 {
		C.close(io.ring_fd)
		io.ring_fd = -1
	}
	io.backend = .pread
}

fn (mut io EngramIo) try_uring() bool {
	mut params := [128]u8{}
	pv := unsafe { voidptr(&params[0]) }
	fd := C.qw4_uring_setup(u32(engram_slots * 2), pv)
	if fd < 0 {
		io.uring_errno = c_errno()
		return false
	}
	io.ring_fd = int(fd)

	io.sq_entries = C.qw4_params_sq_entries(pv)
	io.cq_entries = C.qw4_params_cq_entries(pv)
	io.sq_head_off = C.qw4_sqoff_head(pv)
	io.sq_tail_off = C.qw4_sqoff_tail(pv)
	io.sq_mask_off = C.qw4_sqoff_ring_mask(pv)
	io.sq_array_off = C.qw4_sqoff_array(pv)
	io.cq_head_off = C.qw4_cqoff_head(pv)
	io.cq_tail_off = C.qw4_cqoff_tail(pv)
	io.cq_mask_off = C.qw4_cqoff_ring_mask(pv)
	io.cq_cqe_off = C.qw4_cqoff_cqes(pv)

	io.sq_map_len = C.qw4_sq_ring_size(pv)
	io.cq_map_len = C.qw4_cq_ring_size(pv)
	io.sqe_map_len = io.sq_entries * 64

	sq := C.qw4_mmap_ring(io.sq_map_len, io.ring_fd, u64(0))
	if sq == voidptr(0) {
		io.uring_errno = c_errno()
		io.close_uring()
		return false
	}
	io.sq_base = sq

	cq := C.qw4_mmap_ring(io.cq_map_len, io.ring_fd, uring_off_cq_ring)
	if cq == voidptr(0) {
		io.uring_errno = c_errno()
		io.close_uring()
		return false
	}
	io.cq_base = cq

	sqe := C.qw4_mmap_ring(io.sqe_map_len, io.ring_fd, uring_off_sqes)
	if sqe == voidptr(0) {
		io.uring_errno = c_errno()
		io.close_uring()
		return false
	}
	io.sqe_base = sqe

	io.sq_mask = C.qw4_ring_load_plain(io.sq_base, io.sq_mask_off)
	io.cq_mask = C.qw4_ring_load_plain(io.cq_base, io.cq_mask_off)

	// Register the whole staging ring as one fixed buffer; READ_FIXED then
	// addresses slot s at ring + s*8192 with buf_index 0. The kernel pins it,
	// which is exactly the same memory the GPU reads through DEVICEMAP.
	mut iov := [2]u64{}
	iov[0] = u64(io.ring)
	iov[1] = u64(engram_ring_bytes)
	r := C.qw4_uring_register(io.ring_fd, uring_register_buffers, unsafe { voidptr(&iov[0]) }, 1)
	if r < 0 {
		io.uring_errno = c_errno()
		io.close_uring()
		return false
	}

	io.backend = .uring
	return true
}

pub fn engram_io_open(path string, ring_base voidptr) !EngramIo {
	mut io := EngramIo{}
	io.detect_format(path)
	fd := C.qw4_open_rdonly_direct(path.str)
	if fd < 0 {
		return error('open(${path}, O_DIRECT) failed: errno ${c_errno()}')
	}
	io.fd = fd

	if ring_base == voidptr(0) {
		p := C.qw4_aligned_alloc(u64(engram_page), u64(engram_ring_bytes))
		if p == voidptr(0) {
			C.close(fd)
			io.fd = -1
			return error('posix_memalign(4096, ${engram_ring_bytes}) failed')
		}
		io.ring = p
		io.owns_ring = true
	} else {
		io.ring = ring_base
	}

	if (u64(io.ring) & u64(engram_page - 1)) != 0 {
		io.free_ring()
		C.close(fd)
		io.fd = -1
		return error('engram ring is not 4096-aligned: ${u64(io.ring)}')
	}

	io.try_uring()
	return io
}

// Peek the file header: a valid GGUF with `per_layer_token_embd.weight` Q8_0 is
// the 136 B/row ngram table; anything else is our Q4_0 `.q4e` store (72 B/row).
fn (mut io EngramIo) detect_format(path string) {
	g := gguf_open(path) or {
		io.row_bytes = engram_bpr
		io.data_start = 0
		io.q8_0 = false
		return
	}
	idx := g.find('per_layer_token_embd.weight')
	if idx >= 0 && g.tensors[idx].gtype == ggml_q8_0 && g.tensors[idx].dims[0] == u64(engram_dim) {
		io.q8_0 = true
		io.row_bytes = u32(engram_dim / 32 * 34) // 4 Q8_0 blocks = 136 B
		io.data_start = g.data_start
	} else {
		io.row_bytes = engram_bpr
		io.data_start = 0
		io.q8_0 = false
	}
}

fn (mut io EngramIo) acquire() !int {
	for {
		for i in 0 .. engram_slots {
			s := (io.next_slot + i) % engram_slots
			if !io.busy[s] {
				io.next_slot = (s + 1) % engram_slots
				io.busy[s] = true
				return s
			}
		}
		if io.backend != .uring {
			return error('engram: no free ring slot')
		}
		// all 32 slots in flight: block for one completion, then retry
		r := C.qw4_uring_enter(io.ring_fd, 0, 1, uring_enter_getevents)
		if r < 0 {
			return error('io_uring_enter(wait): errno ${c_errno()}')
		}
		io.reap()
	}
}

fn (mut io EngramIo) reap() int {
	mut n := 0
	mut h := C.qw4_ring_load_plain(io.cq_base, io.cq_head_off)
	t := C.qw4_ring_load_acquire(io.cq_base, io.cq_tail_off)
	for h != t {
		idx := h & io.cq_mask
		cqe := ptr_off(io.cq_base, i64(io.cq_cqe_off + idx * 16))
		ud := int(C.qw4_cqe_user_data(cqe))
		if ud >= 0 && ud < engram_slots {
			io.res[ud] = i64(C.qw4_cqe_res(cqe))
			io.busy[ud] = false
		}
		h++
		n++
	}
	if n > 0 {
		C.qw4_ring_store_release(io.cq_base, io.cq_head_off, h)
	}
	return n
}

fn (mut io EngramIo) submit_pread(slot int, span RowSpan) {
	io.need[slot] = span.in_slot + io.row_bytes
	n := C.qw4_pread(io.fd, io.slot_ptr(slot), u64(span.read_len), span.lba)
	io.res[slot] = n
	io.busy[slot] = false
}

fn (mut io EngramIo) fill_sqe(slot int, span RowSpan) {
	tail := C.qw4_ring_load_plain(io.sq_base, io.sq_tail_off)
	idx := tail & io.sq_mask
	sqe := ptr_off(io.sqe_base, i64(idx) * 64)
	// READ_FIXED: the kernel checks that [addr, addr+len) lies inside the buffer
	// registered above, so no copy and no page-fault on first touch.
	C.qw4_sqe_read_fixed(sqe, io.fd, io.slot_ptr(slot), span.read_len, u64(span.lba), 0, u64(slot))
	C.qw4_ring_store_plain(io.sq_base, io.sq_array_off + idx * 4, idx)
	C.qw4_ring_store_release(io.sq_base, io.sq_tail_off, tail + 1)
	io.need[slot] = span.in_slot + io.row_bytes
	io.in_slot[slot] = span.in_slot
}

fn (mut io EngramIo) submit_uring(slot int, span RowSpan) bool {
	io.fill_sqe(slot, span)
	r := C.qw4_uring_enter(io.ring_fd, 1, 0, 0)
	if r < 0 {
		io.busy[slot] = false
		return false
	}
	return true
}

fn (io &EngramIo) check_slot(slot int) ! {
	if io.res[slot] < 0 {
		return error('engram read failed: errno ${-io.res[slot]}')
	}
	if io.res[slot] < i64(io.need[slot]) {
		return error('engram short read: got ${io.res[slot]}, need ${io.need[slot]}')
	}
}

fn (mut io EngramIo) wait_slot(slot int) ! {
	if io.backend != .uring {
		io.check_slot(slot)!
		return
	}
	mut spins := 0
	for io.busy[slot] {
		r := C.qw4_uring_enter(io.ring_fd, 0, 1, uring_enter_getevents)
		if r < 0 {
			return error('io_uring_enter(wait): errno ${c_errno()}')
		}
		io.reap()
		spins++
		if spins > 10_000_000 {
			return error('io_uring: slot ${slot} never completed')
		}
	}
	io.check_slot(slot)!
}

// Begin one row read; returns the slot it will land in. Up to 32 can be in
// flight, which is what the token-loop prefetch uses.
pub fn (mut io EngramIo) begin_row(row i64) !int {
	span := io.row_span(row)
	slot := io.acquire()!
	io.in_slot[slot] = span.in_slot
	if io.backend == .uring {
		if !io.submit_uring(slot, span) {
			// io_uring died mid-flight: fail any other in-flight slots loudly and
			// stay on O_DIRECT pread from here (the ring is gone).
			io.close_uring()
			for s in 0 .. engram_slots {
				if io.busy[s] {
					io.res[s] = -5 // EIO
					io.busy[s] = false
				}
			}
			io.submit_pread(slot, span)
		}
	} else {
		io.submit_pread(slot, span)
	}
	return slot
}

// Wait for a slot and copy its 72 bytes out of the staging ring.
pub fn (mut io EngramIo) finish_row(slot int, dst voidptr) ! {
	io.wait_slot(slot)!
	unsafe {
		C.memcpy(dst, ptr_off(io.slot_ptr(slot), i64(io.in_slot[slot])), io.row_bytes)
	}
}

pub fn (mut io EngramIo) read_row(row i64, dst voidptr) ! {
	slot := io.begin_row(row)!
	io.finish_row(slot, dst)!
}

// Queue n row reads (n <= 32) and submit them with ONE io_uring_enter. The
// Engram needs 16 lookups per token (8 bigram + 8 trigram heads), so the
// 32-slot ring keeps two tokens in flight. The O_DIRECT fallback reads each row
// inline but keeps the same semantics.
pub fn (mut io EngramIo) begin_rows(rows &i64, n int, slots &int) ! {
	if n <= 0 {
		return
	}
	if n > engram_slots {
		return error('engram batch of ${n} exceeds ${engram_slots} slots')
	}
	for k in 0 .. n {
		span := io.row_span(unsafe { rows[k] })
		slot := io.acquire()!
		unsafe {
			slots[k] = slot
		}
		io.in_slot[slot] = span.in_slot
		if io.backend == .uring {
			io.fill_sqe(slot, span)
		} else {
			io.submit_pread(slot, span)
		}
	}
	if io.backend == .uring {
		r := C.qw4_uring_enter(io.ring_fd, u32(n), 0, 0)
		if r < 0 {
			// The ring died mid-batch: discard it and serve this batch with pread.
			io.close_uring()
			for s in 0 .. engram_slots {
				if io.busy[s] {
					io.res[s] = -5 // EIO
					io.busy[s] = false
				}
			}
			for k in 0 .. n {
				io.submit_pread(unsafe { slots[k] }, io.row_span(unsafe { rows[k] }))
			}
		}
	}
}

pub fn (mut io EngramIo) wait_rows(slots &int, n int) ! {
	if io.backend != .uring {
		for k in 0 .. n {
			io.check_slot(unsafe { slots[k] })!
		}
		return
	}
	mut spins := 0
	for {
		mut pending := 0
		for k in 0 .. n {
			if io.busy[unsafe { slots[k] }] {
				pending++
			}
		}
		if pending == 0 {
			break
		}
		r := C.qw4_uring_enter(io.ring_fd, 0, 1, uring_enter_getevents)
		if r < 0 {
			return error('io_uring_enter(wait): errno ${c_errno()}')
		}
		io.reap()
		spins++
		if spins > 10_000_000 {
			return error('io_uring: batch never completed')
		}
	}
	for k in 0 .. n {
		io.check_slot(unsafe { slots[k] })!
	}
}

pub fn (io &EngramIo) copy_rows(slots &int, n int, dst voidptr, stride int) {
	for k in 0 .. n {
		slot := unsafe { slots[k] }
		unsafe {
			C.memcpy(ptr_off(dst, i64(k) * i64(stride)),
				ptr_off(io.slot_ptr(slot), i64(io.in_slot[slot])), io.row_bytes)
		}
	}
}

pub fn (mut io EngramIo) read_rows(rows &i64, n int, dst voidptr, stride int) ! {
	mut slots := [engram_slots]int{}
	p := unsafe { &slots[0] }
	io.begin_rows(rows, n, p)!
	io.wait_rows(p, n)!
	io.copy_rows(p, n, dst, stride)
}

// Gather the 16 PLE rows and emit Q8_1 of the concatenated 2,048-float vector:
//   d = amax/127, id = 127/amax, round-half-even, s8 = d*sum
// CPU-side (<1 us) so the 256 KiB ring does not need DEVICEMAP and no kernel is
// added. Each 128-dim head row is exactly four Q4_0 blocks, so the Q8_1 block
// boundaries line up with the on-disk blocks.
pub fn (mut io EngramIo) gather_q8_1(slots &int, dst voidptr) {
	q8 := unsafe { &i8(dst) }
	d8 := unsafe { &f32(ptr_off(dst, i64(d_model))) }
	s8 := unsafe { &f32(ptr_off(dst, i64(d_model + 256))) }
	mut vals := [32]f32{}

	for k in 0 .. ngram_heads {
		slot := unsafe { slots[k] }
		rowp := ptr_off(io.slot_ptr(slot), i64(io.in_slot[slot]))
		for b in 0 .. engram_dim / 32 {
			if io.q8_0 {
				// Q8_0 block: 2 B fp16 d + 32 i8 qs (34 B).
				blk := ptr_off(rowp, i64(b) * 34)
				lo := unsafe { *&u8(blk) }
				hi := unsafe { *&u8(ptr_off(blk, i64(1))) }
				scale := C.qw4_f16_to_f32(u16(lo) | (u16(hi) << 8))
				for j in 0 .. 32 {
					q := unsafe { *&i8(ptr_off(blk, i64(2 + j))) }
					vals[j] = scale * f32(q)
				}
			} else {
				// Q4_0 block: 2 B fp16 d + 16 B packed nibbles (18 B).
				blk := ptr_off(rowp, i64(b) * 18)
				lo := unsafe { *&u8(blk) }
				hi := unsafe { *&u8(ptr_off(blk, i64(1))) }
				scale := C.qw4_f16_to_f32(u16(lo) | (u16(hi) << 8))
				for j in 0 .. 16 {
					q := unsafe { *&u8(ptr_off(blk, i64(2 + j))) }
					vals[j] = scale * f32(int(q & 0x0f) - 8)
					vals[j + 16] = scale * f32(int(q >> 4) - 8)
				}
			}

			bi := k * (engram_dim / 32) + b
			mut amax := f32(0)
			for j in 0 .. 32 {
				a := if vals[j] < 0 { -vals[j] } else { vals[j] }
				if a > amax {
					amax = a
				}
			}
			if amax == 0 {
				unsafe {
					d8[bi] = 0
					s8[bi] = 0
				}
				for j in 0 .. 32 {
					unsafe {
						q8[bi * 32 + j] = i8(0)
					}
				}
				continue
			}

			d := amax / f32(127)
			id := f32(127) / amax
			mut isum := 0
			for j in 0 .. 32 {
				mut v := int(C.nearbyintf(vals[j] * id))
				if v > 127 {
					v = 127
				} else if v < -128 {
					v = -128
				}
				unsafe {
					q8[bi * 32 + j] = i8(v)
				}
				isum += v
			}
			unsafe {
				d8[bi] = d
				s8[bi] = d * f32(isum)
			}
		}
	}
}

pub fn (mut io EngramIo) close() {
	io.close_uring()
	if io.fd >= 0 {
		C.close(io.fd)
		io.fd = -1
	}
	io.free_ring()
}

// --------------------------------------------------------------- selftest

@[inline]
fn selftest_pattern(off i64) u8 {
	return u8((off * 131 + 7) & 0xff)
}

@[inline]
fn selftest_expected(off i64, filled i64) u8 {
	return if off < filled { selftest_pattern(off) } else { u8(0) }
}

fn create_synthetic_engram(path string) !i64 {
	fd := C.qw4_open_create(path.str)
	if fd < 0 {
		return error('create ${path}: errno ${c_errno()}')
	}
	filled := i64(engram_selftest_filled_pages) * i64(engram_page)
	mut page := [engram_page]u8{}
	mut off := i64(0)
	for off < filled {
		for i in 0 .. engram_page {
			page[i] = selftest_pattern(off + i64(i))
		}
		n := C.qw4_pwrite(fd, unsafe { voidptr(&page[0]) }, u64(engram_page), off)
		if n != i64(engram_page) {
			C.close(fd)
			return error('pwrite at ${off}: ${n}')
		}
		off += i64(engram_page)
	}
	image := i64(engram_selftest_pages) * i64(engram_page)
	if C.qw4_ftruncate(fd, image) != 0 {
		C.close(fd)
		return error('ftruncate(${image}): errno ${c_errno()}')
	}
	C.close(fd)
	return image
}

fn meminfo_kb(field string) !i64 {
	txt := os.read_file('/proc/meminfo')!
	for line in txt.split_into_lines() {
		if line.starts_with(field) {
			parts := line.fields()
			if parts.len < 2 {
				return error('malformed /proc/meminfo line: ${line}')
			}
			return parts[1].i64()
		}
	}
	return error('${field} not found in /proc/meminfo')
}

fn rss_kb() !i64 {
	txt := os.read_file('/proc/self/statm')!
	parts := txt.fields()
	if parts.len < 2 {
		return error('malformed /proc/self/statm')
	}
	// second field is resident pages; this host uses 4 KiB pages
	return parts[1].i64() * 4
}

fn run_engram_selftest(path string) ! {
	println('ENGRAM SELFTEST')
	abi := C.qw4_uring_abi_check()
	if abi != 0 {
		return error('io_uring ABI check failed (code ${abi})')
	}
	println('  io_uring ABI: params 120 / sqe 64 / cqe 16, READ_FIXED=4')

	image := create_synthetic_engram(path)!
	total_rows := image / i64(engram_bpr)
	filled := i64(engram_selftest_filled_pages) * i64(engram_page)
	println('  image: ${image / (1024 * 1024)} MiB, ${total_rows} rows, first ${filled / (1024 * 1024)} MiB patterned')

	mut io := engram_io_open(path, voidptr(0))!
	if io.backend == .uring {
		println('  backend: io_uring (${engram_slots * 2} SQ entries, 256 KiB fixed-buffer ring)')
	} else {
		println('  backend: O_DIRECT pread (io_uring unavailable: errno ${io.uring_errno})')
	}

	// Byte-exact rows, including page-straddling rows and the filled/hole seam.
	mut rows := [
		i64(0),
		i64(1),
		i64(55),
		i64(56), // off 4032 -> 4032+72 > 4096, so read_len must be 8192
		i64(57),
		i64(58),
		i64(113),
		filled / i64(engram_bpr) - 1,
		filled / i64(engram_bpr),
		(filled - 1) / i64(engram_bpr),
		total_rows / 2,
		total_rows - 2,
		total_rows - 1,
	]
	mut exact := 0
	mut checked := 0
	mut saw_straddle := false
	for row in rows {
		if row < 0 || row >= total_rows {
			continue
		}
		span := engram_row_span(row)
		if span.lba % i64(engram_page) != 0 {
			return error('row ${row}: lba ${span.lba} not page-aligned')
		}
		if span.read_len != u32(engram_page) && span.read_len != u32(engram_slot_bytes) {
			return error('row ${row}: read_len ${span.read_len}')
		}
		if i64(span.in_slot) + i64(engram_bpr) > i64(span.read_len) {
			return error('row ${row}: span does not contain the row')
		}
		if span.read_len == u32(engram_slot_bytes) {
			saw_straddle = true
		}
		mut buf := [engram_bpr]u8{}
		io.read_row(row, unsafe { voidptr(&buf[0]) })!
		checked++
		mut good := true
		for j in 0 .. engram_bpr {
			off := row * i64(engram_bpr) + i64(j)
			if buf[j] != selftest_expected(off, filled) {
				good = false
				break
			}
		}
		if good {
			exact++
		} else {
			println('  row ${row}: byte mismatch')
		}
	}
	if exact != checked {
		return error('byte-exact rows: ${exact}/${checked}')
	}
	if !saw_straddle {
		return error('no page-straddling row was exercised')
	}
	println('  byte-exact rows: ${exact}/${checked} (page-straddle path seen)')

	// Batched in-flight lookups: exercises slot reuse and CQ draining.
	mut batch_rows := [engram_selftest_batch]i64{}
	mut batch_slots := [engram_selftest_batch]int{}
	for k in 0 .. engram_selftest_batch {
		batch_rows[k] = (i64(k) * 7919) % total_rows
		batch_slots[k] = io.begin_row(batch_rows[k])!
	}
	mut batch_ok := 0
	for k in 0 .. engram_selftest_batch {
		mut buf := [engram_bpr]u8{}
		io.finish_row(batch_slots[k], unsafe { voidptr(&buf[0]) })!
		mut good := true
		for j in 0 .. engram_bpr {
			off := batch_rows[k] * i64(engram_bpr) + i64(j)
			if buf[j] != selftest_expected(off, filled) {
				good = false
				break
			}
		}
		if good {
			batch_ok++
		}
	}
	if batch_ok != engram_selftest_batch {
		return error('batched rows: ${batch_ok}/${engram_selftest_batch}')
	}
	println('  batched rows: ${batch_ok}/${engram_selftest_batch} (${engram_slots}-slot ring)')

	// One token's PLE needs 16 rows (8 bigram + 8 trigram heads); submit them
	// with a single enter, as the token loop will.
	mut ple_rows := [engram_selftest_ple_rows]i64{}
	for k in 0 .. engram_selftest_ple_rows {
		ple_rows[k] = (i64(k) * 104729 + 17) % total_rows
	}
	mut ple_dst := [engram_selftest_ple_rows * engram_bpr]u8{}
	mut ple_slots := [engram_selftest_ple_rows]int{}
	p_slots := unsafe { &ple_slots[0] }
	io.begin_rows(unsafe { &ple_rows[0] }, engram_selftest_ple_rows, p_slots)!
	io.wait_rows(p_slots, engram_selftest_ple_rows)!
	io.copy_rows(p_slots, engram_selftest_ple_rows, unsafe { voidptr(&ple_dst[0]) },
		engram_bpr)
	mut ple_ok := 0
	for k in 0 .. engram_selftest_ple_rows {
		mut good := true
		for j in 0 .. engram_bpr {
			off := ple_rows[k] * i64(engram_bpr) + i64(j)
			if ple_dst[k * engram_bpr + j] != selftest_expected(off, filled) {
				good = false
				break
			}
		}
		if good {
			ple_ok++
		}
	}
	if ple_ok != engram_selftest_ple_rows {
		return error('PLE batch: ${ple_ok}/${engram_selftest_ple_rows}')
	}
	println('  PLE batch: ${ple_ok}/${engram_selftest_ple_rows} rows in one enter')

	// CPU gather -> Q8_1: check the block invariant s8 = d8 * sum(q8).
	mut ple_q8 := [engram_q8_1_bytes]u8{}
	io.gather_q8_1(p_slots, unsafe { voidptr(&ple_q8[0]) })
	q8 := unsafe { &i8(&ple_q8[0]) }
	d8 := unsafe { &f32(ptr_off(voidptr(&ple_q8[0]), i64(d_model))) }
	s8 := unsafe { &f32(ptr_off(voidptr(&ple_q8[0]), i64(d_model + 256))) }
	mut q8_ok := true
	for b in 0 .. d_model / 32 {
		mut sum := 0
		for j in 0 .. 32 {
			sum += int(unsafe { q8[b * 32 + j] })
		}
		if unsafe { s8[b] } != unsafe { d8[b] } * f32(sum) || unsafe { d8[b] } < 0 {
			q8_ok = false
		}
	}
	if !q8_ok {
		return error('PLE gather Q8_1 invariant failed')
	}
	println('  PLE gather: ${d_model / 32} Q8_1 blocks, s8 = d8*sum')

	// Memory behaviour: 10k random lookups must not grow the page cache or RSS.
	c0 := meminfo_kb('Cached:')!
	r0 := rss_kb()!
	mut checksum := u64(0)
	for i in 0 .. engram_selftest_lookups {
		row := (i64(i) * 2654435761) % total_rows
		mut buf := [engram_bpr]u8{}
		io.read_row(row, unsafe { voidptr(&buf[0]) })!
		checksum = checksum + u64(buf[0]) + u64(buf[17]) + u64(buf[71])
	}
	c1 := meminfo_kb('Cached:')!
	r1 := rss_kb()!
	cached_delta := c1 - c0
	rss_delta := r1 - r0
	println('  ${engram_selftest_lookups} lookups: checksum 0x${checksum:x} cached delta ${f64(cached_delta) / 1024.0:.2f} MiB rss delta ${f64(rss_delta) / 1024.0:.2f} MiB')
	if cached_delta >= 8192 {
		return error('Cached grew ${cached_delta} KiB (limit 8192)')
	}
	if rss_delta >= 8192 {
		return error('RSS grew ${rss_delta} KiB (limit 8192)')
	}

	io.close()
	os.rm(path) or {}
	println('ENGRAM SELFTEST PASS')
}

pub fn cmd_test_engram(rest []string) {
	dir := if rest.len > 0 && rest[0] != '' { rest[0] } else { 'build' }
	os.mkdir_all(dir) or {
		eprintln('cannot create ${dir}: ${err}')
		exit(1)
	}
	path := '${dir}/engram_selftest.bin'
	run_engram_selftest(path) or {
		eprintln('ENGRAM SELFTEST FAIL: ${err}')
		exit(1)
	}
}

// Dual-format gate: open a Q8_0 `ngram-Q8_0.gguf`, prove the loader detected the
// 136 B/row layout, gather one token's 16 rows to Q8_1 exactly, and confirm the
// O_DIRECT + io_uring path never grows the page cache. `--dump <bin>` writes the
// 2,560 B Q8_1 packet for byte-level comparison against an independent decoder.
pub fn cmd_gguf_engram_test(rest []string) {
	if rest.len < 1 || rest[0] == '' {
		println('usage: --gguf-engram-test <ngram-Q8_0.gguf> [--dump <out.bin>]')
		exit(2)
	}
	path := rest[0]
	mut dump_path := ''
	if rest.len > 2 && rest[1] == '--dump' {
		dump_path = rest[2]
	}
	run_gguf_engram_test(path, dump_path) or {
		eprintln('GGUF ENGRAM TEST FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_engram_test(path string, dump_path string) ! {
	println('GGUF ENGRAM TEST')
	mut io := engram_io_open(path, voidptr(0))!
	defer {
		io.close()
	}
	fmtname := if io.q8_0 { 'Q8_0' } else { 'Q4_0' }
	println('  format: ${fmtname} row_bytes=${io.row_bytes} data_start=${io.data_start}')
	if !io.q8_0 {
		return error('expected a Q8_0 GGUF engram (per_layer_token_embd.weight), got Q4_0')
	}
	if io.row_bytes != u32(engram_dim / 32 * 34) {
		return error('row_bytes ${io.row_bytes} != ${engram_dim / 32 * 34}')
	}
	if io.data_start % u64(32) != 0 {
		return error('data_start ${io.data_start} not 32-aligned')
	}
	if io.backend == .uring {
		println('  backend: io_uring (${engram_slots * 2} SQ entries)')
	} else {
		println('  backend: O_DIRECT pread (io_uring unavailable: errno ${io.uring_errno})')
	}

	// One token's 16 PLE rows (head 0..15), submitted in a single enter.
	mut rows := [ngram_heads]i64{}
	for k in 0 .. ngram_heads {
		rows[k] = i64(k)
	}
	mut slots := [ngram_heads]int{}
	p := unsafe { &slots[0] }
	io.begin_rows(unsafe { &rows[0] }, ngram_heads, p)!
	io.wait_rows(p, ngram_heads)!

	mut q8buf := [engram_q8_1_bytes]u8{}
	io.gather_q8_1(p, unsafe { voidptr(&q8buf[0]) })
	q8 := unsafe { &i8(&q8buf[0]) }
	d8 := unsafe { &f32(ptr_off(voidptr(&q8buf[0]), i64(d_model))) }
	s8 := unsafe { &f32(ptr_off(voidptr(&q8buf[0]), i64(d_model + 256))) }
	mut q8_ok := true
	mut nonzero := 0
	for b in 0 .. d_model / 32 {
		mut sum := 0
		for j in 0 .. 32 {
			sum += int(unsafe { q8[b * 32 + j] })
		}
		dbv := unsafe { d8[b] }
		sbv := unsafe { s8[b] }
		if sbv != dbv * f32(sum) || dbv < 0 {
			q8_ok = false
		}
		if dbv != 0 {
			nonzero++
		}
	}
	if !q8_ok {
		return error('gather Q8_1 invariant failed (s8 != d8*sum)')
	}
	println('  gather: ${d_model / 32} Q8_1 blocks, ${nonzero} nonzero, s8 = d8*sum')
	if dump_path != '' {
		qp := unsafe { voidptr(&q8buf[0]) }
		if C.qw4_write_file(dump_path.str, qp, u64(engram_q8_1_bytes)) != 0 {
			return error('write ${dump_path} failed')
		}
		println('  dump: ${engram_q8_1_bytes} B -> ${dump_path}')
	}

	// Page-cache / RSS behaviour over 10k lookups (mirrors the G3.1 bound).
	fsz := C.qw4_lseek_size(io.fd)
	total_rows := if fsz > io.data_start { (fsz - io.data_start) / u64(io.row_bytes) } else { u64(1) }
	if total_rows < u64(ngram_heads) {
		return error('only ${total_rows} rows; need >= ${ngram_heads}')
	}
	c0 := meminfo_kb('Cached:')!
	r0 := rss_kb()!
	mut checksum := u64(0)
	for i in 0 .. engram_selftest_lookups {
		row := (i64(i) * 2654435761) % i64(total_rows)
		mut buf := [256]u8{}
		io.read_row(row, unsafe { voidptr(&buf[0]) })!
		checksum = checksum + u64(buf[0]) + u64(buf[1])
	}
	c1 := meminfo_kb('Cached:')!
	r1 := rss_kb()!
	cached_delta := c1 - c0
	rss_delta := r1 - r0
	println('  ${engram_selftest_lookups} lookups: checksum 0x${checksum:x} cached delta ${f64(cached_delta) / 1024.0:.2f} MiB rss delta ${f64(rss_delta) / 1024.0:.2f} MiB')
	if cached_delta >= 8192 {
		return error('Cached grew ${cached_delta} KiB (limit 8192)')
	}
	if rss_delta >= 8192 {
		return error('RSS grew ${rss_delta} KiB (limit 8192)')
	}
	println('GGUF ENGRAM TEST PASS')
}
