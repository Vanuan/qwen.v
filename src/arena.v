// arena.v — one cuMemAlloc_v2 slab, sub-allocated in a fixed order, plus the
// pageable host pools and pinned staging the token loop needs.
//
// There is no expert cache: the routed experts live in pageable host RAM and
// run on the AVX2 pool. The slab holds only the dense spine, the shared
// experts, the LM head, both recurrent states, the PLE conv state, the QSA KV +
// indexer caches and one 32 MiB scratch region.
//
// Host RAM is checked against /proc/meminfo MemAvailable BEFORE any CUDA call,
// so a swap-thrashing run fails at startup instead of dropping CPU decode to
// ~1 GB/s. Pinned staging is ~5.2 MiB, which exceeds the stock 64 KiB
// RLIMIT_MEMLOCK; the exact requirement is reported rather than silently
// falling back to pageable memory.

module main

import os

fn C.qw4_mmap_anon(len u64) voidptr
fn C.qw4_munmap_anon(p voidptr, len u64) int

const arena_gib = u64(1) << 30
const arena_scratch_align = u64(256)
const arena_pinned_ring = u64(262144) // engram_ring_bytes
const arena_pinned_moe_pkt = u64(4096)
const arena_pinned_y_delta = u64(8192)
const arena_pinned_logits = u64(995328) // align_up(248320*4, 4096)
const arena_pinned_prefill = u64(4) * 1024 * 1024

@[inline]
fn align_u64(v u64, a u64) u64 {
	return (v + a - 1) & ~(a - 1)
}

// ------------------------------------------------------------- pure layout

pub struct ArenaRegion {
pub:
	name  string
	off   u64
	bytes u64
	align u64
}

struct LayoutCursor {
mut:
	off u64
}

fn (mut c LayoutCursor) place(name string, bytes u64, align u64) ArenaRegion {
	c.off = align_u64(c.off, align)
	r := ArenaRegion{
		name:  name
		off:   c.off
		bytes: bytes
		align: align
	}
	c.off += bytes
	return r
}

// Exact allocation order. `plan.total_bytes` is fixed_at(ctx, q4), so the
// regions must add up to it or the plan and the layout have drifted.
pub fn arena_layout(plan KvPlan) ![]ArenaRegion {
	mut c := LayoutCursor{}
	mut out := []ArenaRegion{}
	out << c.place('dense', u64(dense_bytes), 4096)
	out << c.place('shared', u64(shared_bytes), 4096)
	out << c.place('lm_head', u64(lmhead_bytes), 4096)
	out << c.place('gdn_state', u64(gdn_state_bytes), 256)
	out << c.place('gdn_conv', u64(conv_state_bytes), 256)
	out << c.place('ple_conv', u64(ple_conv_bytes), 256)
	out << c.place('qsa_kv', plan.kv_bytes, 256)
	out << c.place('qsa_idx_k', plan.idx_k_bytes, 256)
	out << c.place('scratch', u64(scratch_bytes), 256)
	total := align_u64(c.off, 4096)
	if total != plan.total_bytes {
		return error('arena layout ${total} != plan ${plan.total_bytes}')
	}
	return out
}

// --------------------------------------------------------------- scratch

pub struct ScratchViews {
pub mut:
	h_streams     u64 // [4][2048] f32
	x_in          u64
	x_out         u64
	y_shared      u64
	y_delta       u64
	hc_xn         u64 // [8192] f32
	hc_u          u64 // [8192] f32
	hc_mid        u64 // [256] f32
	hc_inj        u64 // [4] f32
	q_gate        u64 // [8192] f32 (q | gate, de-interleaved)
	k_tmp         u64
	v_tmp         u64
	idx_qk_tmp    u64 // [640] f32
	active_groups u64 // [512] u16
	split_kv_out  u64 // qsa_hq * 8 * (head_dim + 2) f32
	ffn_gate      u64
	ffn_up        u64
	gdn_qkv       u64 // [8192] f32
	gdn_z         u64 // [4096] f32
	gdn_o         u64 // [4096] f32
	gdn_a         u64
	gdn_b         u64
	gdn_decay     u64
	gdn_beta      u64
	ple_gated     u64 // [8192] f32
	ple_normed    u64 // [8192] f32
	ple_conv      u64 // [8192] f32
	rope          u64 // [4][32] f32: cos/sin at pos and at group start
	moe_pkt       u64 // 2,624 B
	router_logits u64 // [256] f32, scorer output for the top-8 pass
	logits        u64 // [vocab] f32
	argmax        u64 // 256 B
	ple_q8        u64 // 2,560 B Q8_1
	q8_buf        u64 // [8192] int8 activation codes (shared GEMV input)
	d8_buf        u64 // [256] f32 block scales
	s8_buf        u64 // [256] f32 block sums
	idx_scores    u64 // [indexer_budget] f32
	idx_n_active  u64 // [64] B int
	idx_roll_sum  u64 // [n_qsa][128] f32, persists across tokens
	prefill_exp0  u64
	prefill_exp1  u64
}

struct ViewCursor {
mut:
	off u64
}

fn (mut c ViewCursor) take(n u64) u64 {
	c.off = align_u64(c.off, arena_scratch_align)
	p := c.off
	c.off += n
	return p
}

fn carve_scratch(base u64) !(ScratchViews, u64) {
	mut c := ViewCursor{off: base}
	mut v := ScratchViews{}
	d := u64(d_model) * 4
	hcw := u64(hc_streams) * d
	v.h_streams = c.take(hcw * 4)
	v.x_in = c.take(d)
	v.x_out = c.take(d)
	v.y_shared = c.take(d)
	v.y_delta = c.take(d)
	v.hc_xn = c.take(hcw)
	v.hc_u = c.take(hcw)
	v.hc_mid = c.take(u64(hc_lowrank) * 4)
	v.hc_inj = c.take(u64(hc_streams) * 4)
	v.q_gate = c.take(u64(qsa_hq) * u64(qsa_head_dim) * 2 * 4)
	v.k_tmp = c.take(4096 * 4)
	v.v_tmp = c.take(4096 * 4)
	v.idx_qk_tmp = c.take((u64(indexer_heads) * u64(indexer_head_dim) + u64(indexer_head_dim)) * 4)
	v.active_groups = c.take(u64(indexer_budget) / u64(indexer_ratio) * 2)
	v.split_kv_out = c.take(u64(qsa_hq) * 8 * (u64(qsa_head_dim) + 2) * 4)
	v.ffn_gate = c.take(u64(d_ff) * 4)
	v.ffn_up = c.take(u64(d_ff) * 4)

	key_dim := u64(gdn_hk) * u64(gdn_head_dim)
	value_dim := u64(gdn_hv) * u64(gdn_head_dim)
	v.gdn_qkv = c.take((2 * key_dim + value_dim) * 4)
	v.gdn_z = c.take(value_dim * 4)
	v.gdn_o = c.take(value_dim * 4)
	v.gdn_a = c.take(u64(gdn_hv) * 4)
	v.gdn_b = c.take(u64(gdn_hv) * 4)
	v.gdn_decay = c.take(u64(gdn_hv) * 4)
	v.gdn_beta = c.take(u64(gdn_hv) * 4)

	v.ple_gated = c.take(hcw)
	v.ple_normed = c.take(hcw)
	v.ple_conv = c.take(hcw)
	v.rope = c.take(4 * 32 * 4)
	v.moe_pkt = c.take(2624)
	v.router_logits = c.take(256 * 4)
	v.logits = c.take(u64(vocab) * 4)
	v.argmax = c.take(256)
	v.ple_q8 = c.take(u64(engram_q8_1_bytes))
	v.q8_buf = c.take(u64(d_model) * 4) // 8192 B: activation codes up to n=8192
	v.d8_buf = c.take(u64(hc_streams * d_model / 32) * 4) // 256 scales (n up to 8192)
	v.s8_buf = c.take(u64(hc_streams * d_model / 32) * 4)
	v.idx_scores = c.take(u64(indexer_budget) * 4)
	v.idx_n_active = c.take(64)
	v.idx_roll_sum = c.take(u64(n_blocks * qsa_per_block) * u64(indexer_head_dim) * 4)
	v.prefill_exp0 = c.take(u64(expert_bytes))
	v.prefill_exp1 = c.take(u64(expert_bytes))

	if c.off > base + u64(scratch_bytes) {
		return error('scratch views overflow the 32 MiB slab')
	}
	return v, c.off - base
}

// ------------------------------------------------- prefill scratch overlay
//
// The batched prefill pass needs a different, much larger working set than a
// single decode token. It is a SEPARATE overlay carved ABOVE the decode views
// (so decode's offsets stay byte-identical; prefill never runs concurrently with
// decode). B = PF_B tokens per chunk, attention projected in PF_MC micro-chunks.
// The persistent indexer rolling sums stay in decode's ScratchViews.

pub const pf_b = 256
pub const pf_mc = 64

pub struct PrefillScratchViews {
pub mut:
	// whole-chunk
	h_streams u64 // [pf_b][4][d_model] f32
	x_in      u64 // [pf_b][d_model]
	x_out     u64
	inj       u64 // [pf_b][4] (pre-attention HC inject)
	inj2      u64 // [pf_b][4] (pre-mlp HC inject)
	ple_gather u64 // [pf_b][2,560 B] gathered PLE Q8_1 rows
	// per-token HC intermediates (reused sequentially)
	hc_xn u64
	hc_u  u64
	hc_mid u64
	q8_hc u64
	d8_hc u64
	s8_hc u64
	// attention micro-chunk [pf_mc]
	qkv        u64 // 8192: gdn qkvz / qsa q|gate
	z          u64 // 4096: gdn z
	o          u64 // 4096: gdn_o / qsa attn out
	gdn_a      u64
	gdn_b      u64
	gdn_decay  u64
	gdn_beta   u64
	q8_a       u64 // x_in quantised (d_model)
	d8_a       u64
	q8_o       u64 // attention-out quantised (4096)
	d8_o       u64
	qsa_k      u64
	qsa_v      u64
	idx_qk     u64
	active_groups u64
	split_kv_out  u64
	idx_scores u64
	idx_n_active u64
	rope       u64
	// MoE over the whole chunk
	moe_q8     u64
	moe_d8     u64
	moe_pkt_dev u64 // [pf_b][2624] MoeDispatchPacket
	shared_gate u64 // [pf_b][d_ff]
	shared_up   u64 // [pf_b][d_ff]
	shared_out u64
	ydelta_dev u64
	shared_mid_q8 u64
	shared_mid_d8 u64
	// GPU routed-expert staging (Q3_K gemm_q3k path)
	x_q8k       u64 // [pf_b][8*292]   Q8_K derived from the dispatch packet
	gate_out    u64 // [pf_b][d_ff]    gate gemm output
	up_out      u64 // [pf_b][d_ff]    up gemm output
	mid_q8k     u64 // [pf_b][2*292]   swiglu Q8_K
	sorted_tok  u64 // [pf_b*top_k] i32  CSR bucket token ids
	sorted_w    u64 // [pf_b*top_k] f32  CSR bucket weights
}

fn carve_prefill_scratch(base u64) !(PrefillScratchViews, u64) {
	mut c := ViewCursor{off: base}
	mut v := PrefillScratchViews{}
	d := u64(d_model) * 4
	hcw := u64(hc_streams) * d
	b := u64(pf_b)
	mc := u64(pf_mc)
	keydim := u64(gdn_hk) * u64(gdn_head_dim)
	valdim := u64(gdn_hv) * u64(gdn_head_dim)

	v.h_streams = c.take(b * hcw)
	v.x_in = c.take(b * d)
	v.x_out = c.take(b * d)
	v.inj = c.take(b * u64(hc_streams) * 4)
	v.inj2 = c.take(b * u64(hc_streams) * 4)
	v.ple_gather = c.take(b * u64(engram_q8_1_bytes))

	v.hc_xn = c.take(hcw)
	v.hc_u = c.take(hcw)
	v.hc_mid = c.take(u64(hc_lowrank) * 4)
	v.q8_hc = c.take(hcw)
	v.d8_hc = c.take(u64(hc_streams * d_model / 32) * 4)
	v.s8_hc = c.take(u64(hc_streams * d_model / 32) * 4)

	v.qkv = c.take(mc * u64(2 * keydim + valdim) * 4)
	v.z = c.take(mc * valdim * 4)
	v.o = c.take(mc * valdim * 4)
	v.gdn_a = c.take(mc * u64(gdn_hv) * 4)
	v.gdn_b = c.take(mc * u64(gdn_hv) * 4)
	v.gdn_decay = c.take(mc * u64(gdn_hv) * 4)
	v.gdn_beta = c.take(mc * u64(gdn_hv) * 4)
	v.q8_a = c.take(mc * u64(d_model))
	v.d8_a = c.take(mc * u64(d_model / 32) * 4)
	v.q8_o = c.take(mc * valdim)
	v.d8_o = c.take(mc * u64(valdim / 32) * 4)
	v.qsa_k = c.take(mc * u64(qsa_hkv * qsa_head_dim) * 4)
	v.qsa_v = c.take(mc * u64(qsa_hkv * qsa_head_dim) * 4)
	v.idx_qk = c.take(mc * u64((indexer_heads + 1) * indexer_head_dim) * 4)
	v.active_groups = c.take(u64(indexer_budget / indexer_ratio) * 2)
	v.split_kv_out = c.take(u64(qsa_hq) * 8 * (u64(qsa_head_dim) + 2) * 4)
	v.idx_scores = c.take(u64(indexer_budget) * 4)
	v.idx_n_active = c.take(64)
	v.rope = c.take(4 * 32 * 4)

	v.moe_q8 = c.take(b * u64(d_model))
	v.moe_d8 = c.take(b * u64(d_model / 32) * 4)
	v.moe_pkt_dev = c.take(b * 2624)
	v.shared_gate = c.take(b * u64(d_ff) * 4)
	v.shared_up = c.take(b * u64(d_ff) * 4)
	v.shared_out = c.take(b * d)
	v.ydelta_dev = c.take(b * d)
	v.shared_mid_q8 = c.take(b * u64(d_ff))
	v.shared_mid_d8 = c.take(b * u64(d_ff / 32) * 4)

	v.x_q8k = c.take(b * u64(d_model / 256) * 292)
	v.gate_out = c.take(b * u64(d_ff) * 4)
	v.up_out = c.take(b * u64(d_ff) * 4)
	v.mid_q8k = c.take(b * u64(d_ff / 256) * 292)
	v.sorted_tok = c.take(b * u64(top_k) * 4)
	v.sorted_w = c.take(b * u64(top_k) * 4)

	return v, c.off - base
}

// ------------------------------------------------------------------- host

pub fn host_mem_available() !u64 {
	txt := os.read_file('/proc/meminfo')!
	for line in txt.split_into_lines() {
		if line.starts_with('MemAvailable:') {
			fields := line.fields()
			if fields.len < 2 {
				return error('malformed MemAvailable line')
			}
			return u64(fields[1].i64()) * 1024
		}
	}
	return error('MemAvailable missing from /proc/meminfo')
}

pub fn host_ram_need(experts_len u64) u64 {
	return experts_len + u64(embed_bytes) + 2 * arena_gib
}

// ---------------------------------------------------------------- arena

pub struct Arena {
pub mut:
	slab_base  u64
	slab_bytes u64
	plan       KvPlan
	regions    []ArenaRegion

	d_dense      u64
	d_shared     u64
	d_lm_head    u64
	d_gdn_state  u64
	d_gdn_conv   u64
	d_ple_conv   u64
	d_qsa_kv     u64
	d_qsa_idx_k  u64
	d_scratch    u64
	scratch      ScratchViews
	scratch_used u64
	prefill      PrefillScratchViews

	// pinned staging (~5.2 MiB)
	h_engram_ring voidptr
	d_engram_ring u64
	h_moe_pkt     voidptr
	h_y_delta     voidptr
	h_emb_row     voidptr
	h_logits      voidptr
	h_argmax      voidptr
	h_ple_q8      voidptr
	h_rope        voidptr
	h_kv_tmp      voidptr // 8 KiB pinned: DtoH of K/V, quantise, HtoD
	h_prefill_stg voidptr
	pinned_bytes  u64

	// pageable host pools (never pinned)
	h_experts     voidptr
	h_experts_len i64
	h_embed       voidptr
	h_embed_len   i64

	// routed-expert format, read from the artifact header
	expert_quant  int // 0 = Q4_0, 1 = Q3_K
	expert_stride u64
}

pub fn arena_init(mut drv CudaDriver, experts_len u64, hdr_expert_bytes u64,
	hdr_expert_stride u64) !Arena {
	// Host RAM check first: a clean failure before any CUDA state exists.
	// `--allow-swap` / QWEN4_NO_RAM_GUARD=1 is the explicit opt-in for the
	// prefix-equivalence gate on a host that is close to the guard boundary.
	if os.getenv('QWEN4_NO_RAM_GUARD') == '1' {
		println('WARNING: RAM guard overridden (QWEN4_NO_RAM_GUARD=1); paging may thrash')
	} else {
		avail := host_mem_available()!
		need := host_ram_need(experts_len)
		if avail < need {
			return error('host RAM low: MemAvailable ${avail} < ${need} B (experts + 2 GiB); refusing to swap-thrash (use --allow-swap or QWEN4_NO_RAM_GUARD=1 to override)')
		}
	}

	quant := if hdr_expert_stride == u64(expert_bytes) {
		0
	} else if hdr_expert_stride == u64(expert_q3k_bytes) {
		1
	} else {
		return error('unknown expert stride ${hdr_expert_stride} (not Q4_0 or Q3_K)')
	}
	if hdr_expert_bytes > hdr_expert_stride {
		return error('expert payload ${hdr_expert_bytes} exceeds stride ${hdr_expert_stride}')
	}

	mut a := Arena{}
	a.h_experts_len = i64(experts_len)
	a.h_embed_len = i64(embed_bytes)
	a.expert_quant = quant
	a.expert_stride = hdr_expert_stride
	pinned := arena_pinned_ring + arena_pinned_moe_pkt + arena_pinned_y_delta
		+ u64(hc_streams) * u64(d_model) * 4 + arena_pinned_logits + 4096 + 4096 + 4096
		+ 8192 + arena_pinned_prefill
	lim := C.qw4_memlock_limit()
	if lim != 0 && pinned > lim {
		return error('pinned staging needs ${pinned} B but RLIMIT_MEMLOCK=${lim}; raise it (ulimit -l)')
	}
	a.pinned_bytes = pinned

	unsafe {
		a.h_experts = C.qw4_mmap_anon(u64(a.h_experts_len))
		if a.h_experts == voidptr(0) {
			return error('mmap for ${a.h_experts_len} B expert pool failed')
		}
		a.h_embed = C.qw4_mmap_anon(u64(a.h_embed_len))
		if a.h_embed == voidptr(0) {
			C.qw4_munmap_anon(a.h_experts, u64(a.h_experts_len))
			a.h_experts = voidptr(0)
			return error('mmap for ${a.h_embed_len} B embedding table failed')
		}
	}

	info := drv.mem_get_info()!
	plan := plan_kv(f64(info.free) / 1048576.0)!
	a.plan = plan
	a.slab_bytes = plan.total_bytes
	a.slab_base = drv.mem_alloc(a.slab_bytes)!
	a.regions = arena_layout(plan)!

	for r in a.regions {
		p := a.slab_base + r.off
		match r.name {
			'dense' { a.d_dense = p }
			'shared' { a.d_shared = p }
			'lm_head' { a.d_lm_head = p }
			'gdn_state' { a.d_gdn_state = p }
			'gdn_conv' { a.d_gdn_conv = p }
			'ple_conv' { a.d_ple_conv = p }
			'qsa_kv' { a.d_qsa_kv = p }
			'qsa_idx_k' { a.d_qsa_idx_k = p }
			'scratch' { a.d_scratch = p }
			else { return error('unknown arena region ${r.name}') }
		}
	}
	sviews, sused := carve_scratch(a.d_scratch)!
	a.scratch = sviews
	a.scratch_used = sused
	pf_base := a.d_scratch + align_u64(a.scratch_used, arena_scratch_align)
	pviews, pused := carve_prefill_scratch(pf_base)!
	a.prefill = pviews
	if pf_base + pused > a.d_scratch + u64(scratch_bytes) {
		return error('prefill scratch ${pused} B overflows the 32 MiB slab (decode ${a.scratch_used} B)')
	}

	// Pinned staging, DEVICEMAP for the Engram ring.
	a.h_engram_ring = drv.host_alloc(arena_pinned_ring,
		cu_memhostalloc_devicemap | cu_memhostalloc_portable)!
	if (u64(a.h_engram_ring) & 4095) != 0 {
		return error('Engram ring is not 4 KiB aligned')
	}
	a.d_engram_ring = drv.host_device_ptr(a.h_engram_ring)!
	a.h_moe_pkt = drv.host_alloc(arena_pinned_moe_pkt, cu_memhostalloc_portable)!
	a.h_y_delta = drv.host_alloc(arena_pinned_y_delta, cu_memhostalloc_portable)!
	a.h_emb_row = drv.host_alloc(u64(hc_streams) * u64(d_model) * 4, cu_memhostalloc_portable)!
	a.h_logits = drv.host_alloc(arena_pinned_logits, cu_memhostalloc_portable)!
	a.h_argmax = drv.host_alloc(4096, cu_memhostalloc_portable)!
	a.h_ple_q8 = drv.host_alloc(4096, cu_memhostalloc_portable)!
	a.h_rope = drv.host_alloc(4096, cu_memhostalloc_portable)!
	a.h_kv_tmp = drv.host_alloc(8192, cu_memhostalloc_portable)!
	a.h_prefill_stg = drv.host_alloc(arena_pinned_prefill, cu_memhostalloc_portable)!
	return a
}

pub fn arena_free(mut a Arena, drv &CudaDriver) {
	if a.slab_base != 0 {
		drv.mem_free(a.slab_base)
		a.slab_base = 0
	}
	drv.host_free(a.h_engram_ring)
	drv.host_free(a.h_moe_pkt)
	drv.host_free(a.h_y_delta)
	drv.host_free(a.h_emb_row)
	drv.host_free(a.h_logits)
	drv.host_free(a.h_argmax)
	drv.host_free(a.h_ple_q8)
	drv.host_free(a.h_rope)
	drv.host_free(a.h_kv_tmp)
	drv.host_free(a.h_prefill_stg)
	unsafe {
		if a.h_experts != voidptr(0) {
			C.qw4_munmap_anon(a.h_experts, u64(a.h_experts_len))
			a.h_experts = voidptr(0)
		}
		if a.h_embed != voidptr(0) {
			C.qw4_munmap_anon(a.h_embed, u64(a.h_embed_len))
			a.h_embed = voidptr(0)
		}
	}
}

// ------------------------------------------------------------------- cli

fn cmd_mem_plan(rest []string) {
	mut frees := []f64{}
	if rest.len > 0 {
		for s in rest {
			frees << s.f64()
		}
	} else {
		frees << 1440.0
		frees << 1510.0
		frees << 1610.0
		frees << 1800.0
	}
	for f in frees {
		p := plan_kv(f) or {
			println('free ${f} MiB -> abort')
			continue
		}
		regions := arena_layout(p) or {
			println('free ${f} MiB -> layout error: ${err}')
			continue
		}
		println('free ${f} MiB -> ctx ${p.ctx} ${kv_name(p.kv_q4)} slab ${p.total_bytes} B')
		for r in regions {
			println('  ${r.name} off ${r.off} bytes ${r.bytes} align ${r.align}')
		}
		println('  layout_total ${p.total_bytes}')
	}
}

fn cmd_host_check(rest []string) {
	q3k := rest.len > 0 && rest[0] == 'q3k'
	experts := if q3k { u64(experts_q3k_bytes) } else { u64(experts_bytes) }
	avail := host_mem_available() or { u64(0) }
	need := host_ram_need(experts)
	println('experts=${experts} (${if q3k { 'Q3_K' } else { 'Q4_0' }})')
	println('memavailable_bytes=${avail}')
	println('experts_plus_2gib=${need}')
	if avail >= need {
		println('HOST RAM OK')
	} else {
		println('HOST RAM LOW')
	}
}
