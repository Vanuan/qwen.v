// Prefix reuse for the agentic harness.
//
// A request re-sends the whole rendered conversation, but the engine can skip
// the stable prefix if it restores the recurrent state that corresponds to it.
// QSA KV/indexer entries before the resume point stay valid and are overwritten
// from the resume point; GDN recurrent/conv, PLE conv and the indexer rolling
// sums cannot be reconstructed, so they are snapshotted.
//
// Snapshot buffers are allocated with libc malloc, deliberately outside V's
// GC-scanned heap. `prefix.Index` reserves slot 0 for the system/tools prefix
// and uses the remaining slots as a ring of completed-turn snapshots.
module main

import math
import prefix

fn C.malloc(n u64) voidptr
fn C.free(p voidptr)

const idx_roll_bytes = u64(n_blocks * qsa_per_block) * u64(indexer_head_dim) * 4
const snapshot_bytes = u64(gdn_state_bytes) + u64(conv_state_bytes) + u64(ple_conv_bytes) + idx_roll_bytes

struct PrefixSnapshot {
mut:
	gdn      voidptr
	gdn_conv voidptr
	ple_conv voidptr
	idx_roll voidptr
	pos      int
	last_tok u32
	tok_hist [8]u32
	rng      [4]u64
	valid    bool
}

pub struct PrefixCache {
pub mut:
	enabled bool
	index   prefix.Index
	cached  []u32
	snaps   [prefix.max_snapshots]PrefixSnapshot
}

struct PrefixPlan {
mut:
	start    int
	hit      int
	restored bool
	reset    bool
}

fn (mut c PrefixCache) init(capacity int) ! {
	if c.enabled {
		return
	}
	c.cached = []u32{cap: capacity}
	c.enabled = true
	println('prefix cache: lazy ${prefix.max_snapshots} slots, up to ${snapshot_bytes * prefix.max_snapshots / 1048576} MiB')
}

fn (mut c PrefixCache) ensure_slot(slot int) ! {
	if slot < 0 || slot >= prefix.max_snapshots {
		return error('prefix snapshot slot ${slot} out of range')
	}
	mut s := &c.snaps[slot]
	if s.gdn != voidptr(0) {
		return
	}
	s.gdn = C.malloc(u64(gdn_state_bytes))
	s.gdn_conv = C.malloc(u64(conv_state_bytes))
	s.ple_conv = C.malloc(u64(ple_conv_bytes))
	s.idx_roll = C.malloc(u64(idx_roll_bytes))
	if s.gdn == voidptr(0) || s.gdn_conv == voidptr(0) || s.ple_conv == voidptr(0)
		|| s.idx_roll == voidptr(0) {
		c.release_slot(slot)
		return error('prefix snapshot slot ${slot} allocation failed (${snapshot_bytes} B)')
	}
}

fn (mut c PrefixCache) release_slot(slot int) {
	mut s := &c.snaps[slot]
	if s.gdn != voidptr(0) {
		C.free(s.gdn)
		s.gdn = voidptr(0)
	}
	if s.gdn_conv != voidptr(0) {
		C.free(s.gdn_conv)
		s.gdn_conv = voidptr(0)
	}
	if s.ple_conv != voidptr(0) {
		C.free(s.ple_conv)
		s.ple_conv = voidptr(0)
	}
	if s.idx_roll != voidptr(0) {
		C.free(s.idx_roll)
		s.idx_roll = voidptr(0)
	}
	s.valid = false
	s.pos = 0
}

fn (mut c PrefixCache) free() {
	for i in 0 .. prefix.max_snapshots {
		c.release_slot(i)
	}
	c.index.clear()
	c.cached = []u32{}
	c.enabled = false
}

fn (mut m Model) clear_prefix_cache() {
	m.prefix.index.clear()
	m.prefix.cached.clear()
}

/// Capture every recurrent byte that cannot be reconstructed by re-prefilling.
fn (mut m Model) take_prefix_snapshot(pos int, system bool) ! {
	if !m.prefix.enabled || pos <= 0 || pos > m.arena.plan.ctx {
		return
	}
	if m.ple_pending {
		return error('cannot snapshot with a pending engram prefetch')
	}
	slot := m.prefix.index.add(pos, system)
	m.prefix.ensure_slot(slot)!
	mut snap := &m.prefix.snaps[slot]
	if snap.gdn == voidptr(0) {
		return error('prefix snapshot buffers are not allocated')
	}
	m.drv.memcpy_dtoh(snap.gdn, m.arena.d_gdn_state, u64(gdn_state_bytes))!
	m.drv.memcpy_dtoh(snap.gdn_conv, m.arena.d_gdn_conv, u64(conv_state_bytes))!
	m.drv.memcpy_dtoh(snap.ple_conv, m.arena.d_ple_conv, u64(ple_conv_bytes))!
	m.drv.memcpy_dtoh(snap.idx_roll, m.arena.scratch.idx_roll_sum, idx_roll_bytes)!
	snap.pos = pos
	snap.last_tok = m.last_tok
	snap.tok_hist = m.tok_hist
	snap.rng = m.rng
	snap.valid = true
}

fn (mut m Model) restore_prefix_snapshot(slot int) ! {
	snap := &m.prefix.snaps[slot]
	if !snap.valid {
		return error('invalid prefix snapshot slot ${slot}')
	}
	m.drv.memcpy_htod(m.arena.d_gdn_state, snap.gdn, u64(gdn_state_bytes))!
	m.drv.memcpy_htod(m.arena.d_gdn_conv, snap.gdn_conv, u64(conv_state_bytes))!
	m.drv.memcpy_htod(m.arena.d_ple_conv, snap.ple_conv, u64(ple_conv_bytes))!
	m.drv.memcpy_htod(m.arena.scratch.idx_roll_sum, snap.idx_roll, idx_roll_bytes)!
	m.tok_hist = snap.tok_hist
	m.last_tok = snap.last_tok
	m.rng = snap.rng
	m.pos = snap.pos
	m.ple_pending = false
}

/// Decide where to resume. Returns the resume position and the number of
/// prompt tokens skipped via the cache.
fn (mut m Model) prepare_prefix(new_ids []u32) !PrefixPlan {
	mut plan := PrefixPlan{}
	if !m.prefix.enabled {
		return plan
	}
	if new_ids.len == 0 {
		return error('prepare_prefix: empty prompt')
	}
	lcp := prefix.common_prefix(new_ids, m.prefix.cached)
	cache_current := m.prefix.cached.len > 0 && m.pos == m.prefix.cached.len

	// Exact continuation: the live state already ends at cached_ids.
	if cache_current && lcp == m.prefix.cached.len && new_ids.len > m.prefix.cached.len {
		plan.start = m.prefix.cached.len
		plan.hit = plan.start
		return plan
	}

	mut limit := lcp
	if limit >= new_ids.len {
		// The new prompt is a prefix of the cached history. Rewind one token so
		// prefill produces logits instead of an empty suffix.
		limit = new_ids.len - 1
	}
	// A divergence invalidates every snapshot that belongs to the old branch.
	m.prefix.index.invalidate_after(lcp)
	if slot := m.prefix.index.best(limit) {
		m.restore_prefix_snapshot(slot)!
		plan.start = m.prefix.snaps[slot].pos
		plan.hit = plan.start
		plan.restored = true
		return plan
	}

	m.reset_session()!
	plan.reset = true
	return plan
}

fn (mut m Model) remember_prompt(ids []u32) {
	if !m.prefix.enabled {
		return
	}
	m.prefix.cached.clear()
	m.prefix.cached << ids
}

fn (mut m Model) remember_forwarded(id u32) {
	if !m.prefix.enabled {
		return
	}
	m.prefix.cached << id
}

/// Forward a prefix segment without sampling. Used for the system/tools span so
/// a snapshot can be taken exactly at its end.
fn (mut m Model) prefill_prefix(ids []u32) ! {
	if ids.len == 0 {
		return
	}
	start := m.pos
	mut i := 0
	for i < ids.len {
		n := if ids.len - i < pf_b { ids.len - i } else { pf_b }
		m.prefill_sub(ids, i, n, start + i, false, f32(0))!
		i += n
	}
	m.pos = start + ids.len
}

// ------------------------------------------------------------------ gate

fn copy_logits(m &Model, dst voidptr) ! {
	m.drv.stream_sync(m.compute)!
	m.drv.memcpy_dtoh(dst, m.arena.scratch.logits, u64(vocab) * 4)!
}

fn logits_stats(a &f32, b &f32) (f64, f32, f32) {
	mut dot := f64(0)
	mut na := f64(0)
	mut nb := f64(0)
	mut max_delta := f32(0)
	mut max_abs := f32(0)
	for i in 0 .. vocab {
		av := unsafe { a[i] }
		bv := unsafe { b[i] }
		dot += f64(av) * f64(bv)
		na += f64(av) * f64(av)
		nb += f64(bv) * f64(bv)
		d := if av > bv { av - bv } else { bv - av }
		if d > max_delta {
			max_delta = d
		}
		aa := if av < 0 { -av } else { av }
		if aa > max_abs {
			max_abs = aa
		}
	}
	cos := if na > 0 && nb > 0 { dot / math.sqrt(na * nb) } else { f64(0) }
	return cos, max_delta, max_abs
}

fn check_logits(label string, cold &f32, test &f32) ! {
	cos, max_delta, max_abs := logits_stats(cold, test)
	limit := 2e-3 * f64(max_abs)
	ok := cos >= 0.99999 && f64(max_delta) <= limit
	println('PREFIX ${label} cos=${cos:.9f} max_delta=${max_delta:.6e} limit=${limit:.6e} ${if ok { 'PASS' } else { 'FAIL' }}')
	if !ok {
		return error('prefix ${label} logits differ')
	}
}

/// Cold prefill(A+B) vs cached prefill(A) -> reuse -> prefill(B), for both the
/// exact-continuation and snapshot-restore paths.
fn run_snapshot_roundtrip(mut m Model) ! {
	// Byte-level proof that the snapshot copies/restores every recurrent region,
	// independent of whether the artifact has nonzero weights.
	total := int(snapshot_bytes)
	mut expected := []u8{len: total}
	mut scratch := []u8{len: total}
	for i in 0 .. total {
		expected[i] = u8((i * 31 + 7) & 0xff)
		scratch[i] = u8(0xaa)
	}
	conv_off := u64(gdn_state_bytes)
	ple_off := conv_off + u64(conv_state_bytes)
	idx_off := ple_off + u64(ple_conv_bytes)

	// Put a known nonzero pattern into every device state region.
	m.drv.memcpy_htod(m.arena.d_gdn_state, unsafe { voidptr(expected.data) }, u64(gdn_state_bytes))!
	m.drv.memcpy_htod(m.arena.d_gdn_conv, unsafe { voidptr(u64(expected.data) + conv_off) }, u64(conv_state_bytes))!
	m.drv.memcpy_htod(m.arena.d_ple_conv, unsafe { voidptr(u64(expected.data) + ple_off) }, u64(ple_conv_bytes))!
	m.drv.memcpy_htod(m.arena.scratch.idx_roll_sum, unsafe { voidptr(u64(expected.data) + idx_off) }, idx_roll_bytes)!

	m.prefix.index.clear()
	m.prefix.cached.clear()
	m.pos = 123
	m.last_tok = 42
	m.tok_hist = [8]u32{}
	for i in 0 .. 8 {
		m.tok_hist[i] = u32(i + 1)
	}
	m.rng = [4]u64{}
	for i in 0 .. 4 {
		m.rng[i] = u64(i + 1)
	}
	m.take_prefix_snapshot(123, false)!

	// Overwrite every region, then restore and compare.
	m.drv.memcpy_htod(m.arena.d_gdn_state, unsafe { voidptr(scratch.data) }, u64(gdn_state_bytes))!
	m.drv.memcpy_htod(m.arena.d_gdn_conv, unsafe { voidptr(u64(scratch.data) + conv_off) }, u64(conv_state_bytes))!
	m.drv.memcpy_htod(m.arena.d_ple_conv, unsafe { voidptr(u64(scratch.data) + ple_off) }, u64(ple_conv_bytes))!
	m.drv.memcpy_htod(m.arena.scratch.idx_roll_sum, unsafe { voidptr(u64(scratch.data) + idx_off) }, idx_roll_bytes)!
	m.pos = 0
	m.last_tok = 0
	m.tok_hist = [8]u32{}
	m.rng = [4]u64{}
	slot := m.prefix.index.best(123) or { return error('snapshot round-trip: snapshot not found') }
	m.restore_prefix_snapshot(slot)!

	m.drv.memcpy_dtoh(unsafe { voidptr(scratch.data) }, m.arena.d_gdn_state, u64(gdn_state_bytes))!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + conv_off) }, m.arena.d_gdn_conv, u64(conv_state_bytes))!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + ple_off) }, m.arena.d_ple_conv, u64(ple_conv_bytes))!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + idx_off) }, m.arena.scratch.idx_roll_sum, idx_roll_bytes)!
	mut diff := 0
	for i in 0 .. total {
		if expected[i] != scratch[i] {
			diff++
		}
	}
	if diff != 0 {
		return error('snapshot round-trip differs in ${diff}/${total} bytes')
	}
	mut meta_ok := m.pos == 123 && m.last_tok == 42
	for i in 0 .. 4 {
		if m.rng[i] != u64(i + 1) {
			meta_ok = false
		}
	}
	for i in 0 .. 8 {
		if m.tok_hist[i] != u32(i + 1) {
			meta_ok = false
		}
	}
	if !meta_ok {
		return error('snapshot round-trip metadata mismatch')
	}
	println('PREFIX snapshot-bytes PASS (${snapshot_bytes} B; lazy slots)')

	m.reset_session()!
	m.clear_prefix_cache()
}

pub fn run_prefix_selftest(mut m Model) ! {
	run_snapshot_roundtrip(mut m)!

	// Deliberately non-chunk-aligned: pf_b is 256, so 200/300 force the
	// snapshot and continuation paths to cross batch boundaries.
	snap_at := 200
	mut a := []u32{cap: 300}
	for i in 0 .. 300 {
		a << u32((i * 7 + 11) % 2000 + 1)
	}
	mut b := []u32{cap: 100}
	for i in 0 .. 100 {
		b << u32((i * 13 + 97) % 2000 + 1)
	}
	mut c := []u32{cap: 64}
	for i in 0 .. 64 {
		c << u32((i * 17 + 1501) % 2000 + 1)
	}
	mut ab := a.clone()
	ab << b
	println('PREFIX selftest A=${a.len} snapshot_at=${snap_at} B=${b.len} C=${c.len} pf_b=${pf_b}')

	cold_ptr := C.malloc(u64(vocab) * 4)
	exact_ptr := C.malloc(u64(vocab) * 4)
	turn_ptr := C.malloc(u64(vocab) * 4)
	system_ptr := C.malloc(u64(vocab) * 4)
	if cold_ptr == voidptr(0) || exact_ptr == voidptr(0) || turn_ptr == voidptr(0)
		|| system_ptr == voidptr(0) {
		return error('logits buffer allocation failed')
	}
	defer {
		C.free(cold_ptr)
		C.free(exact_ptr)
		C.free(turn_ptr)
		C.free(system_ptr)
	}
	cold := unsafe { &f32(cold_ptr) }
	exact := unsafe { &f32(exact_ptr) }
	turn := unsafe { &f32(turn_ptr) }
	system := unsafe { &f32(system_ptr) }

	// Baseline: one cold prefill of A+B.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_chunk(ab, f32(0))!
	copy_logits(m, cold_ptr)!
	_, _, cold_abs := logits_stats(cold, cold)
	if cold_abs == 0.0 {
		return error('cold logits are all zero: the selected .q4e has zero weights; set PREFIX_CORE to a nonzero core')
	}

	// Exact continuation: live state ends at A.len.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_chunk(a, f32(0))!
	m.remember_prompt(a)
	plan := m.prepare_prefix(ab)!
	if plan.start != a.len || plan.hit != a.len {
		return error('exact plan start=${plan.start} hit=${plan.hit}, want ${a.len}')
	}
	m.prefill_chunk(ab[plan.start..], f32(0))!
	copy_logits(m, exact_ptr)!
	check_logits('exact', cold, exact)!

	// Turn snapshot at a non-aligned boundary: prefill A, snapshot, move
	// along C, then request A+B and restore the snapshot at A.len.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_chunk(a, f32(0))!
	m.remember_prompt(a)
	m.take_prefix_snapshot(a.len, false)!
	m.prefill_chunk(c, f32(0))!
	mut ac := a.clone()
	ac << c
	m.remember_prompt(ac)
	plan2 := m.prepare_prefix(ab)!
	if !plan2.restored || plan2.start != a.len {
		return error('turn plan restored=${plan2.restored} start=${plan2.start}, want ${a.len}')
	}
	m.prefill_chunk(ab[plan2.start..], f32(0))!
	copy_logits(m, turn_ptr)!
	check_logits('turn', cold, turn)!

	// System/tools snapshot at snapshot_at (200, non-aligned): prefill the
	// prefix without sampling, snapshot, prefill A's tail, move along C, then
	// restore the system snapshot and prefill from 200.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_prefix(a[0..snap_at])!
	m.take_prefix_snapshot(snap_at, true)!
	m.prefill_chunk(a[snap_at..], f32(0))!
	m.remember_prompt(a)
	m.prefill_chunk(c, f32(0))!
	m.remember_prompt(ac)
	plan3 := m.prepare_prefix(ab)!
	if !plan3.restored || plan3.start != snap_at {
		return error('system plan restored=${plan3.restored} start=${plan3.start}, want ${snap_at}')
	}
	m.prefill_chunk(ab[plan3.start..], f32(0))!
	copy_logits(m, system_ptr)!
	check_logits('system', cold, system)!

	println('PREFIX SELFTEST PASS')
}
