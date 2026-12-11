// gguf_model.v — GgufModel: the (d_ptr, n_in, n_out, gtype) dispatch table and
// the Arena-v2 streaming loader for the zero-copy IQ3_XXS path.
//
// This is additive: it never touches the `.q4e` arena.v/model.v hot paths or the
// 24-symbol libcuda surface. GPU tensors are streamed into one slab with
// POSIX_FADV_DONTNEED per chunk; host tensors (token_embd BF16, the routed
// `_exps.`) are mmap'd read-only; `blk.40.*` (MTP) is skipped.
module main

import math
import os

pub enum GgmlType {
	f32
	f16
	bf16
	q4_0
	q8_0
	q4_k
	q5_k
	q6_k
	iq1_m
	iq2_xxs
	iq2_xs
	iq2_s
	iq3_xxs
	iq3_s
	iq4_xs
	unknown
}

pub fn ggml_type_of(id u32) GgmlType {
	return match id {
		0 { .f32 }
		1 { .f16 }
		2 { .q4_0 }
		8 { .q8_0 }
		12 { .q4_k }
		13 { .q5_k }
		14 { .q6_k }
		16 { .iq2_xxs }
		17 { .iq2_xs }
		18 { .iq3_xxs }
		21 { .iq3_s }
		22 { .iq2_s }
		23 { .iq4_xs }
		29 { .iq1_m }
		30 { .bf16 }
		else { .unknown }
	}
}

pub fn (t GgmlType) id() u32 {
	return match t {
		.f32 { 0 } .f16 { 1 } .q4_0 { 2 } .q8_0 { 8 } .q4_k { 12 } .q5_k { 13 }
		.q6_k { 14 } .iq2_xxs { 16 } .iq2_xs { 17 } .iq3_xxs { 18 } .iq3_s { 21 }
		.iq2_s { 22 } .iq4_xs { 23 } .iq1_m { 29 } .bf16 { 30 } .unknown { 0xffffffff }
	}
}

// The 7 GPU core types (see Phase 0). Routed-expert IQ types are CPU-only in v1.
pub fn (t GgmlType) is_gpu() bool {
	return match t {
		.f32, .bf16, .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs, .iq3_s { true }
		else { false }
	}
}

pub fn (t GgmlType) blk_elems() int {
	return match t {
		.f32, .f16, .bf16 { 1 }
		.q4_0, .q8_0 { 32 }
		else { 256 }
	}
}

pub fn (t GgmlType) blk_bytes() int {
	return match t {
		.f32 { 4 } .f16 { 2 } .bf16 { 2 } .q4_0 { 18 } .q8_0 { 34 }
		.q4_k { 144 } .q5_k { 176 } .q6_k { 210 } .iq4_xs { 136 }
		.iq1_m { 56 } .iq2_xxs { 66 } .iq2_xs { 74 } .iq3_xxs { 98 }
		.iq3_s { 110 } .iq2_s { 82 } .unknown { 0 }
	}
}

pub struct GpuTensor {
pub mut:
	name   string
	d_ptr  u64
	n_in   int
	n_out  int
	gtype  GgmlType
	nbytes u64
}

pub struct ArenaPlan {
pub mut:
	weight_bytes u64
	state_bytes  u64
	kv_bytes     u64
	idx_bytes    u64
	total_bytes  u64
	ctx          int
	kv_q4        bool
}

pub struct GgufModel {
pub mut:
	path        string
	slab        u64
	slab_bytes  u64
	plan        ArenaPlan
	tensors     []GpuTensor
	by_name     map[string]int
	embed       GgufTensorMap
	routed      []GgufTensorMap
	routed_names []string
	routed_types []GgmlType
	routed_by_name map[string]int
	skipped_mtp int
	type_counts map[u32]int
	gpu_bytes   u64
	embed_dim   int
}

fn align256(x u64) u64 {
	return (x + 255) & ~u64(255)
}

// Arena-v2 budget: weights (from the parsed header) + KV/indexer ladder + fixed
// recurrent state + 32 MiB scratch, degrading the context down the ladder on
// smaller cards. 64 MiB of slab headroom is always kept.
pub fn gguf_plan_arena(weight_bytes u64, free_bytes u64) !ArenaPlan {
	state_fixed := u64(gdn_state_bytes) + u64(conv_state_bytes) + u64(ple_conv_bytes) +
		u64(scratch_bytes)
	headroom := u64(64) * 1024 * 1024
	for ctx in [32768, 16384, 8192, 4096] {
		q4 := ctx == 4096
		kv := u64(kv_size(ctx, q4))
		idx := u64(idx_k_size(ctx))
		total := weight_bytes + kv + idx + state_fixed
		if total + headroom <= free_bytes {
			return ArenaPlan{
				weight_bytes: weight_bytes
				state_bytes:  state_fixed + kv + idx
				kv_bytes:     kv
				idx_bytes:    idx
				total_bytes:  total
				ctx:          ctx
				kv_q4:        q4
			}
		}
	}
	need := f64(weight_bytes + u64(kv_size(4096, true)) + u64(idx_k_size(4096)) + state_fixed + headroom) / 1048576.0
	return error('gguf: insufficient VRAM (need ${need:.1f} MiB, have ${f64(free_bytes) / 1048576.0:.1f} MiB)')
}

// Open + stream. `mut drv` because cuMemAlloc/cuMemHostAlloc are mut-receiver.
pub fn gguf_model_open(path string, drv &CudaDriver, kt &KernelTable) !GgufModel {
	g := gguf_open(path)!
	_ = kt
	mut weight_bytes := u64(0)
	mut order := []int{}
	mut counts := map[u32]int{}
	mut skipped_mtp := 0
	mut host_embed_idx := -1
	mut routed_idx := []int{}
	for i, t in g.tensors {
		if t.name.starts_with('blk.40.') {
			skipped_mtp++
			continue
		}
		if t.name == 'token_embd.weight' {
			host_embed_idx = i
			continue
		}
		if t.name.contains('_exps.') {
			routed_idx << i
			continue
		}
		gt := ggml_type_of(t.gtype)
		if !gt.is_gpu() {
			return error('gguf: tensor ${t.name} type ${ggml_type_name(t.gtype)} not in the GPU core set')
		}
		weight_bytes += align256(t.nbytes)
		order << i
		counts[t.gtype]++
	}

	mi := drv.mem_get_info()!
	plan := gguf_plan_arena(weight_bytes, mi.free)!

	slab := drv.mem_alloc(plan.total_bytes)!
	stg := drv.host_alloc(u64(4) * 1024 * 1024, 0)!

	mut tensors := []GpuTensor{cap: order.len}
	mut by_name := map[string]int{}
	mut off := u64(0)
	for i in order {
		t := g.tensors[i]
		d := slab + off
		if gguf_needs_unfold(t.name) {
			gguf_stream_transform(drv, path, &t, d, stg, true)!
		} else if gguf_is_ssm_a(t.name) {
			gguf_stream_transform(drv, path, &t, d, stg, false)!
		} else {
			gguf_stream_to_device(drv, path, &t, d, stg, u64(4) * 1024 * 1024)!
		}
		by_name[t.name] = tensors.len
		tensors << GpuTensor{
			name:   t.name
			d_ptr:  d
			n_in:   int(t.dims[0])
			n_out:  int(t.dims[1])
			gtype:  ggml_type_of(t.gtype)
			nbytes: t.nbytes
		}
		off += align256(t.nbytes)
	}
	drv.host_free(stg)

	embed := if host_embed_idx >= 0 {
		tt := g.tensors[host_embed_idx]
		gguf_mmap_tensor(path, &tt)!
	} else {
		GgufTensorMap{}
	}
	mut routed := []GgufTensorMap{}
	mut routed_names := []string{}
	mut routed_types := []GgmlType{}
	mut routed_by_name := map[string]int{}
	for i in routed_idx {
		tt := g.tensors[i]
		routed_by_name[tt.name] = routed.len
		routed_names << tt.name
		routed_types << ggml_type_of(tt.gtype)
		routed << gguf_mmap_tensor(path, &tt)!
	}

	return GgufModel{
		path:        path
		slab:        slab
		slab_bytes:  plan.total_bytes
		plan:        plan
		tensors:     tensors
		by_name:     by_name
		embed:       embed
		routed:      routed
		routed_names: routed_names
		routed_types: routed_types
		routed_by_name: routed_by_name
		skipped_mtp: skipped_mtp
		type_counts: counts
		gpu_bytes:   weight_bytes
	}
}

// Every GGUF norm except `ssm_norm` is stored already folded as `w = 1 + w_hf`
// and applied with no runtime `+1` (see docs/GGUF_PHASE4.md). The reusable
// `.q4e` norm kernels apply `1 + w`, so we unfold once at load: store `w_folded
// - 1` on the device and the existing kernels reconstruct `w_folded`. `ssm_a`
// is stored as `-exp(A_log)`; we store `log(-ssm_a) = A_log` so the existing
// `gdn_norm_gates` reproducer works verbatim.
fn gguf_needs_unfold(name string) bool {
	if !name.ends_with('.weight') || name.starts_with('blk.40.') {
		return false
	}
	return name.ends_with('hc_attn_norm.weight') || name.ends_with('hc_ffn_norm.weight') ||
		name == 'output_hc_norm.weight' || name.ends_with('attn_q_norm.weight') ||
		name.ends_with('attn_k_norm.weight') || name.ends_with('indexer.q_norm.weight') ||
		name.ends_with('indexer.k_norm.weight') || name.ends_with('ple_norm_key.weight') ||
		name.ends_with('ple_norm_query.weight') || name.ends_with('ple_norm_conv.weight')
}

fn gguf_is_ssm_a(name string) bool {
	return name.ends_with('.ssm_a')
}

// Read one small F32 tensor into pinned staging, transform it in place, upload.
fn gguf_stream_transform(drv &CudaDriver, path string, t &GgufTensor, dst u64, stg voidptr,
	unfold bool) ! {
	if t.nbytes > u64(64) * 1024 {
		return error('gguf: transform tensor ${t.name} too large (${t.nbytes} B)')
	}
	fd := C.qw4_open_rdonly(path.str)
	if fd < 0 {
		return error('gguf: open(${path}) failed for transform')
	}
	defer {
		C.close(fd)
	}
	got := C.qw4_pread(fd, stg, t.nbytes, i64(t.abs_offset))
	if u64(got) != t.nbytes {
		return error('gguf: pread ${t.name}: ${got}/${t.nbytes}')
	}
	n := int(t.nbytes / 4)
	arr := unsafe { &f32(stg) }
	if unfold {
		for i in 0 .. n {
			unsafe {
				arr[i] = arr[i] - 1.0
			}
		}
	} else {
		// ssm_a: store A_log = log(-ssm_a). The real file is strictly < 0.
		for i in 0 .. n {
			v := unsafe { arr[i] }
			unsafe {
				arr[i] = if v < 0 { f32(math.log(-f64(v))) } else { f32(0) }
			}
		}
	}
	drv.memcpy_htod(dst, stg, t.nbytes)!
}

// Dispatch one GGUF GEMV: y[n_out] = W[n_out, n_in] . act. Quantized inputs use
// Q8_1 (x_q8 int8, d8 scale, s8 = d8*sum) ; F32/BF16 use x_f32 directly.
pub fn gguf_gemv(drv &CudaDriver, kt &KernelTable, t &GpuTensor, x_f32 u64,
	x_q8 u64, d8 u64, s8 u64, y u64, stream voidptr) ! {
	rows := 32
	gx := u32((t.n_out + rows - 1) / rows)
	b := u32(256)
	nin := i32(t.n_in)
	nout := i32(t.n_out)
	match t.gtype {
		.f32 {
			kt.qwen4_gemv_gguf_f32(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_f32,
				nin, nout, y)!
		}
		.bf16 {
			kt.qwen4_gemv_gguf_bf16(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_f32,
				nin, nout, y)!
		}
		.q8_0 {
			kt.qwen4_gemv_gguf_q8_0(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, nin, nout, y)!
		}
		.q4_k {
			kt.qwen4_gemv_gguf_q4_k(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, s8, nin, nout, y)!
		}
		.q5_k {
			kt.qwen4_gemv_gguf_q5_k(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, s8, nin, nout, y)!
		}
		.q6_k {
			kt.qwen4_gemv_gguf_q6_k(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, nin, nout, y)!
		}
		.iq4_xs {
			kt.qwen4_gemv_gguf_iq4_xs(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, nin, nout, y)!
		}
		.iq3_s {
			kt.qwen4_gemv_gguf_iq3_s(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, nin, nout, y)!
		}
		else {
			return error('gguf_gemv: unsupported type ${t.gtype}')
		}
	}
}

// BF16 token_embd row -> fp32 (bf16 is the top 16 bits of fp32).
pub fn (m &GgufModel) embed_row(row int, dst &f32) {
	n := m.embed_dim
	base := unsafe { &u16(ptr_off(m.embed.ptr, i64(row) * i64(n) * 2)) }
	for i in 0 .. n {
		h := unsafe { base[i] }
		unsafe {
			dst[i] = C.qw4_bits_to_f32(u32(h) << 16)
		}
	}
}

pub fn (m &GgufModel) embed_row_dim() int {
	return m.embed_dim
}

// BF16 row broadcast to `streams` copies of the same [2048] vector: the reference
// does `hidden_states.repeat(1, 1, hc_count)` so every HC stream starts equal.
pub fn (m &GgufModel) embed_row_broadcast(row int, dst &f32, streams int) {
	n := m.embed_dim
	base := unsafe { &u16(ptr_off(m.embed.ptr, i64(row) * i64(n) * 2)) }
	for j in 0 .. n {
		h := unsafe { base[j] }
		v := C.qw4_bits_to_f32(u32(h) << 16)
		for s in 0 .. streams {
			unsafe {
				dst[s * n + j] = v
			}
		}
	}
}

// ----------------------------------------------------- HC / head forward pieces
//
// This mirrors the `.q4e` HC wiring (`src/model.v` `hc_pre`/`hc_post`/`hc_final`)
// but drives the GGUF tensors through `gguf_gemv`. The only difference is the
// elementwise post-ops: `hc_*_down_inject` is one fused [8192, 260] projection
// (256 down rows + 4 inject rows), so `silu(down/4)` and `2*sigmoid(inject/4)`
// run as separate one-shot kernels instead of being folded into the GEMV.

pub struct GgufScratch {
pub mut:
	h      u64  // hc_streams * d_model f32  (residual streams)
	xn     u64  // hc_streams * d_model f32  (normed streams)
	q8     u64  // hc_streams * d_model i8
	d8     u64  // (n/32) f32
	s8     u64  // (n/32) f32
	down   u64  // (hc_lowrank + hc_streams) f32  fused down|inject
	up     u64  // hc_streams * d_model f32
	inj    u64  // hc_streams f32
	mixed  u64  // d_model f32
	fout   u64  // d_model f32
	logits u64  // vocab f32
	argmax u64  // 1 i32
	h_emb  voidptr // pinned hc_streams * d_model f32
}

fn gguf_scratch_alloc(drv &CudaDriver, vocab_n int) !GgufScratch {
	hcsz := u64(hc_streams * d_model)
	nb := u64(cdiv(int(hcsz), 32))
	return GgufScratch{
		h:      drv.mem_alloc(hcsz * 4)!
		xn:     drv.mem_alloc(hcsz * 4)!
		q8:     drv.mem_alloc(hcsz)!
		d8:     drv.mem_alloc(nb * 4)!
		s8:     drv.mem_alloc(nb * 4)!
		down:   drv.mem_alloc(u64(hc_lowrank + hc_streams) * 4)!
		up:     drv.mem_alloc(hcsz * 4)!
		inj:    drv.mem_alloc(u64(hc_streams) * 4)!
		mixed:  drv.mem_alloc(u64(d_model) * 4)!
		fout:   drv.mem_alloc(u64(d_model) * 4)!
		logits: drv.mem_alloc(u64(vocab_n) * 4)!
		argmax: drv.mem_alloc(4)!
		h_emb:  drv.host_alloc(hcsz * 4, 0)!
	}
}

fn gguf_scratch_free(drv &CudaDriver, sc &GgufScratch) {
	drv.host_free(sc.h_emb)
	for p in [sc.h, sc.xn, sc.q8, sc.d8, sc.s8, sc.down, sc.up, sc.inj, sc.mixed, sc.fout,
		sc.logits, sc.argmax] {
		drv.mem_free(p)
	}
}

pub fn (m &GgufModel) gt(name string) !GpuTensor {
	if name !in m.by_name {
		return error('gguf: missing tensor ${name}')
	}
	return m.tensors[m.by_name[name]]
}

// Host mmap of a routed `_exps.` tensor, plus its ggml_type id.
fn (m &GgufModel) routed_ptr(name string) !voidptr {
	if name !in m.routed_by_name {
		return error('gguf: missing routed tensor ${name}')
	}
	return m.routed[m.routed_by_name[name]].ptr
}

fn (m &GgufModel) routed_gtype(name string) GgmlType {
	return m.routed_types[m.routed_by_name[name]]
}

fn gguf_quant(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, x u64, n int,
	stream voidptr) ! {
	kt.qwen4_quant_q8_1(drv, u32(cdiv(n / 32, 256)), 1, 1, 256, 1, 1, 0, stream, x, sc.q8,
		sc.d8, sc.s8, i32(n))!
}

// hc_pre: xn = grouped RMSNorm(h); mixed = mean_s sigmoid(up(silu(down/4)))*xn;
// inj = 2*sigmoid(inject_logits/4). Writes sc.xn, sc.mixed, sc.inj.
fn gguf_hc_pre(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, norm &GpuTensor,
	down_inject &GpuTensor, up &GpuTensor, h_ptr u64, stream voidptr) ! {
	hcsz := hc_streams * d_model
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		norm.d_ptr, sc.xn, hc_streams, d_model, f32(1e-6))!
	gguf_quant(drv, kt, sc, sc.xn, hcsz, stream)!
	// fused [256 down | 4 inject] projection
	gguf_gemv(drv, kt, down_inject, 0, sc.q8, sc.d8, sc.s8, sc.down, stream)!
	inv := f32(1.0) / f32(hc_streams)
	// inject logits live in rows [hc_lowrank .. hc_lowrank+hc_streams)
	kt.qwen4_sigmoid_scale(drv, 1, 1, 1, 256, 1, 1, 0, stream, sc.down +
		u64(hc_lowrank) * 4, sc.inj, i32(hc_streams), inv, f32(2.0))!
	// silu(down/hc_count) in place, then quantise the 256-wide mid vector
	kt.qwen4_silu_scale(drv, 1, 1, 1, 256, 1, 1, 0, stream, sc.down, sc.down, i32(hc_lowrank),
		inv)!
	gguf_quant(drv, kt, sc, sc.down, hc_lowrank, stream)!
	gguf_gemv(drv, kt, up, 0, sc.q8, sc.d8, sc.s8, sc.up, stream)!
	kt.qwen4_sigmoid_scale(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, sc.up, sc.up,
		i32(hcsz), f32(1.0), f32(1.0))!
	kt.qwen4_hc_reduce(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, sc.up, sc.xn,
		sc.mixed, d_model, hc_streams)!
}

// h += inj * y, per stream.
fn gguf_hc_post(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, h_ptr u64, y_ptr u64,
	stream voidptr) ! {
	kt.qwen4_hc_post(drv, u32(cdiv(d_model * hc_streams, 256)), 1, 1, 256, 1, 1, 0, stream,
		h_ptr, sc.inj, y_ptr, d_model)!
}

// Final mixer (use_combine=False): out = mean_s sigmoid(up(silu(down/4))) * xn.
// Writes sc.fout.
fn gguf_hc_final(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, norm &GpuTensor,
	down &GpuTensor, up &GpuTensor, h_ptr u64, stream voidptr) ! {
	hcsz := hc_streams * d_model
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		norm.d_ptr, sc.xn, hc_streams, d_model, f32(1e-6))!
	// BF16 projections consume the raw fp32 normed activation.
	gguf_gemv(drv, kt, down, sc.xn, 0, 0, 0, sc.down, stream)!
	kt.qwen4_silu_scale(drv, 1, 1, 1, 256, 1, 1, 0, stream, sc.down, sc.down, i32(hc_lowrank),
		f32(1.0) / f32(hc_streams))!
	gguf_gemv(drv, kt, up, sc.down, 0, 0, 0, sc.up, stream)!
	kt.qwen4_sigmoid_scale(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, sc.up, sc.up,
		i32(hcsz), f32(1.0), f32(1.0))!
	kt.qwen4_hc_reduce(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, sc.up, sc.xn,
		sc.fout, d_model, hc_streams)!
}

// logits = output.weight @ quant(fout). Writes sc.logits.
fn gguf_head(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, out_w &GpuTensor,
	stream voidptr) ! {
	gguf_quant(drv, kt, sc, sc.fout, d_model, stream)!
	gguf_gemv(drv, kt, out_w, 0, sc.q8, sc.d8, sc.s8, sc.logits, stream)!
}

// ------------------------------------------------------ GDN (linear attention)
//
// Mirrors `.q4e` `run_gdn`, but against the GGUF tensors and with the tiled
// `(2, 16)` V-head order of `_LinearAttentionVReorderBase`. The fused
// `ssm_beta_alpha.weight [2048, 64]` is `[beta(32) | alpha(32)]` (verified
// against llama.cpp `build_layer_attn_linear`, which views beta at row 0 and
// alpha at row `num_v_heads`). `ssm_a` is boot-unfolded to `A_log`, so
// `qwen4_gdn_gates`'s `-exp(A_log)` reproduces the stored `-exp(A_log)`.

pub struct GgufGdn {
pub mut:
	x_in  u64 // d_model f32
	qkvz  u64 // (2*key + value + value) f32  [Q|K|V|Z]
	conv  u64 // (2*key + value) f32
	ba    u64 // 2*hv f32  [beta | alpha]
	decay u64 // hv f32
	beta  u64 // hv f32
	o     u64 // value_dim f32
	out   u64 // d_model f32
	ring  u64 // conv_dim * (k-1) f32
	state u64 // hv * hd * hd f32
	q8    u64 // value_dim i8 (>= d_model)
	d8    u64 // value_dim/32 f32
	s8    u64 // value_dim/32 f32
}

fn gguf_gdn_alloc(drv &CudaDriver) !GgufGdn {
	key := gdn_hk * gdn_head_dim
	val := gdn_hv * gdn_head_dim
	conv := 2 * key + val
	qkvz := conv + val // [Q|K|V|Z]
	nb := u64(cdiv(val, 32))
	return GgufGdn{
		x_in:  drv.mem_alloc(u64(d_model) * 4)!
		qkvz:  drv.mem_alloc(u64(qkvz) * 4)!
		conv:  drv.mem_alloc(u64(conv) * 4)!
		ba:    drv.mem_alloc(u64(2 * gdn_hv) * 4)!
		decay: drv.mem_alloc(u64(gdn_hv) * 4)!
		beta:  drv.mem_alloc(u64(gdn_hv) * 4)!
		o:     drv.mem_alloc(u64(val) * 4)!
		out:   drv.mem_alloc(u64(d_model) * 4)!
		ring:  drv.mem_alloc(u64(conv * (gdn_conv_k - 1)) * 4)!
		state: drv.mem_alloc(u64(gdn_hv * gdn_head_dim * gdn_head_dim) * 4)!
		q8:    drv.mem_alloc(u64(val))!
		d8:    drv.mem_alloc(nb * 4)!
		s8:    drv.mem_alloc(nb * 4)!
	}
}

fn gguf_gdn_free(drv &CudaDriver, g &GgufGdn) {
	for p in [g.x_in, g.qkvz, g.conv, g.ba, g.decay, g.beta, g.o, g.out, g.ring, g.state,
		g.q8, g.d8, g.s8] {
		drv.mem_free(p)
	}
}

// Zero the recurrent state and the conv ring so a fresh process starts clean.
fn gguf_gdn_reset(drv &CudaDriver, kt &KernelTable, g &GgufGdn, stream voidptr) ! {
	kt.qwen4_zero_f32(drv, u32(cdiv(gdn_hv * gdn_head_dim * gdn_head_dim, 256)), 1, 1, 256, 1,
		1, 0, stream, g.state, i32(gdn_hv * gdn_head_dim * gdn_head_dim))!
	kt.qwen4_zero_f32(drv, u32(cdiv(8192 * 3, 256)), 1, 1, 256, 1, 1, 0, stream, g.ring,
		i32(8192 * 3))!
}

// One GDN token: x_ptr[d_model] f32 -> out_ptr[d_model] f32.
fn gguf_gdn_step(drv &CudaDriver, kt &KernelTable, g &GgufGdn, qkv_gate &GpuTensor,
	beta_alpha &GpuTensor, ssm_a &GpuTensor, ssm_dt &GpuTensor, ssm_conv &GpuTensor,
	ssm_norm &GpuTensor, ssm_out &GpuTensor, x_ptr u64, out_ptr u64, state u64, ring u64,
	stream voidptr) ! {
	key := gdn_hk * gdn_head_dim
	val := gdn_hv * gdn_head_dim
	qkv := 2 * key + val
	z_off := u64(qkv) * 4

	kt.qwen4_quant_q8_1(drv, u32(cdiv(d_model / 32, 256)), 1, 1, 256, 1, 1, 0, stream,
		x_ptr, g.q8, g.d8, g.s8, i32(d_model))!
	gguf_gemv(drv, kt, qkv_gate, 0, g.q8, g.d8, g.s8, g.qkvz, stream)!
	gguf_gemv(drv, kt, beta_alpha, x_ptr, 0, 0, 0, g.ba, stream)!

	// depthwise conv + SiLU on [Q|K|V]; the trailing Z is left untouched
	kt.qwen4_conv_step(drv, 32, 1, 1, 256, 1, 1, 0, stream, ring, ssm_conv.d_ptr, g.qkvz,
		g.conv, qkv, gdn_conv_k)!

	kt.qwen4_gdn_l2norm(drv, u32(gdn_hk), 1, 1, u32(gdn_head_dim), 1, 1, 0, stream, g.conv,
		g.conv + u64(key) * 4, gdn_hk, gdn_head_dim, f32(1e-6))!
	// alpha = ba[hv .. 2*hv), beta = ba[0 .. hv)
	kt.qwen4_gdn_gates(drv, 1, 1, 1, 32, 1, 1, 0, stream, g.ba + u64(gdn_hv) * 4, g.ba,
		ssm_a.d_ptr, ssm_dt.d_ptr, g.decay, g.beta, gdn_hv)!
	kt.qwen4_gdn_step_tiled(drv, u32(gdn_hv), 1, 1, 256, 1, 1, 0, stream, state, g.conv,
		g.conv + u64(key) * 4, g.conv + u64(2 * key) * 4, g.decay, g.beta, g.qkvz + z_off,
		ssm_norm.d_ptr, g.o, f32(1e-6))!

	kt.qwen4_quant_q8_1(drv, u32(cdiv(val / 32, 256)), 1, 1, 256, 1, 1, 0, stream, g.o, g.q8,
		g.d8, g.s8, i32(val))!
	gguf_gemv(drv, kt, ssm_out, 0, g.q8, g.d8, g.s8, out_ptr, stream)!
}

// ------------------------------------------------------------ QSA (full attention)
//
// Mirrors `.q4e` `run_qsa`, but the GGUF `attn_q` [2048,8192] is per-head
// interleaved `[h0_q(256), h0_gate(256), …]`, so it is deinterleaved into
// contiguous q[4096] + gate[4096] first. The indexer projections are split
// tensors (`indexer.q_proj` / `indexer.k_proj`); there is no `indexer.w` — the
// head weights are the constant 1/sqrt(128) folded into `qwen4_qsa_index`. RoPE
// is HF rotate_half over the first 64 dims of every head (including the 128-dim
// indexer heads), matching `qsa_sm61.cu`; norms are boot-unfolded.

const qsa_kv_token_bytes = (qsa_hkv * qsa_head_dim / 32) * 34 // 544 B, Q8_0

pub struct GgufQsa {
pub mut:
	x_rows  voidptr // pinned len * d_model f32 (one row per token)
	out_rows voidptr // pinned len * d_model f32
	idx_h   voidptr // pinned maxg * indexer_head_dim f32
	score_h voidptr // pinned maxg f32
	h_rope  voidptr // pinned 128 f32 (pos cos/sin, group cos/sin)
	h_kv    voidptr // pinned 4096 B: k f32 | v f32 | k q8 | v q8
	idx_na  voidptr // pinned 1 i32

	qg     u64 // qsa_hq * 2 * head_dim f32 (interleaved)
	qbuf   u64 // qsa_hq * head_dim f32
	gate   u64 // qsa_hq * head_dim f32
	kt     u64 // qsa_hkv * head_dim f32
	vt     u64 // qsa_hkv * head_dim f32
	idx_q  u64 // indexer_heads * indexer_head_dim f32
	idx_kt u64 // indexer_head_dim f32
	idx_rl u64 // indexer_head_dim f32 (rolling pool sum)
	idx_c  u64 // maxg * indexer_head_dim f32
	scores u64 // maxg f32
	active u64 // maxg u16
	nact   u64 // 1 i32
	kv_k   u64 // len * 544 B
	kv_v   u64 // len * 544 B
	o      u64 // qsa_hq * head_dim f32
	rope   u64 // 128 f32
	po     u64 // qsa_hq * 8 * head_dim f32
	pm     u64 // qsa_hq * 8 f32
	pl     u64 // qsa_hq * 8 f32
	xdev   u64 // d_model f32
	outdev u64 // d_model f32
	q8     u64 // qsa_hq * head_dim i8
	d8     u64
	s8     u64
}

fn gguf_qsa_maxg(len int) int {
	return len / indexer_ratio + 1
}

fn gguf_qsa_alloc(drv &CudaDriver, len int) !GgufQsa {
	qdim := qsa_hq * qsa_head_dim
	kv_dim := qsa_hkv * qsa_head_dim
	maxg := gguf_qsa_maxg(len)
	nb := u64(cdiv(qdim, 32))
	return GgufQsa{
		x_rows:  drv.host_alloc(u64(len * d_model) * 4, 0)!
		out_rows: drv.host_alloc(u64(len * d_model) * 4, 0)!
		idx_h:   drv.host_alloc(u64(maxg * indexer_head_dim) * 4, 0)!
		score_h: drv.host_alloc(u64(maxg) * 4, 0)!
		h_rope:  drv.host_alloc(512, 0)!
		h_kv:    drv.host_alloc(4096, 0)!
		idx_na:  drv.host_alloc(4, 0)!
		qg:      drv.mem_alloc(u64(qdim) * 2 * 4)!
		qbuf:    drv.mem_alloc(u64(qdim) * 4)!
		gate:    drv.mem_alloc(u64(qdim) * 4)!
		kt:      drv.mem_alloc(u64(kv_dim) * 4)!
		vt:      drv.mem_alloc(u64(kv_dim) * 4)!
		idx_q:   drv.mem_alloc(u64(indexer_heads * indexer_head_dim) * 4)!
		idx_kt:  drv.mem_alloc(u64(indexer_head_dim) * 4)!
		idx_rl:  drv.mem_alloc(u64(indexer_head_dim) * 4)!
		idx_c:   drv.mem_alloc(u64(maxg * indexer_head_dim) * 4)!
		scores:  drv.mem_alloc(u64(maxg) * 4)!
		active:  drv.mem_alloc(u64(maxg) * 2)!
		nact:    drv.mem_alloc(4)!
		kv_k:    drv.mem_alloc(u64(len) * u64(qsa_kv_token_bytes))!
		kv_v:    drv.mem_alloc(u64(len) * u64(qsa_kv_token_bytes))!
		o:       drv.mem_alloc(u64(qdim) * 4)!
		rope:    drv.mem_alloc(128 * 4)!
		po:      drv.mem_alloc(u64(qdim * 8) * 4)!
		pm:      drv.mem_alloc(u64(qsa_hq * 8) * 4)!
		pl:      drv.mem_alloc(u64(qsa_hq * 8) * 4)!
		xdev:    drv.mem_alloc(u64(d_model) * 4)!
		outdev:  drv.mem_alloc(u64(d_model) * 4)!
		q8:      drv.mem_alloc(u64(qdim))!
		d8:      drv.mem_alloc(nb * 4)!
		s8:      drv.mem_alloc(nb * 4)!
	}
}

fn gguf_qsa_free(drv &CudaDriver, g &GgufQsa) {
	for p in [g.x_rows, g.out_rows, g.idx_h, g.score_h, g.h_rope, g.h_kv, g.idx_na] {
		drv.host_free(p)
	}
	for p in [g.qg, g.qbuf, g.gate, g.kt, g.vt, g.idx_q, g.idx_kt, g.idx_rl, g.idx_c,
		g.scores, g.active, g.nact, g.kv_k, g.kv_v, g.o, g.rope, g.po, g.pm, g.pl, g.xdev,
		g.outdev, g.q8, g.d8, g.s8] {
		drv.mem_free(p)
	}
}

fn gguf_qsa_reset(drv &CudaDriver, kt &KernelTable, g &GgufQsa, len int, stream voidptr) ! {
	maxg := gguf_qsa_maxg(len)
	tot := len * qsa_kv_token_bytes
	kt.qwen4_zero_f32(drv, u32(cdiv(tot / 4, 256)), 1, 1, 256, 1, 1, 0, stream, g.kv_k,
		i32(tot / 4))!
	kt.qwen4_zero_f32(drv, u32(cdiv(tot / 4, 256)), 1, 1, 256, 1, 1, 0, stream, g.kv_v,
		i32(tot / 4))!
	kt.qwen4_zero_f32(drv, u32(cdiv(maxg * indexer_head_dim, 256)), 1, 1, 256, 1, 1, 0, stream,
		g.idx_c, i32(maxg * indexer_head_dim))!
	kt.qwen4_zero_f32(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.idx_rl, i32(indexer_head_dim))!
}

// One QSA token at position `pos`: x_ptr[d_model] -> out_ptr[d_model].
fn gguf_qsa_step(drv &CudaDriver, kt &KernelTable, g &GgufQsa, attn_q &GpuTensor,
	attn_k &GpuTensor, attn_v &GpuTensor, attn_output &GpuTensor, q_norm &GpuTensor,
	k_norm &GpuTensor, idx_q_proj &GpuTensor, idx_k_proj &GpuTensor, idx_q_norm &GpuTensor,
	idx_k_norm &GpuTensor, x_ptr u64, out_ptr u64, pos int, theta f64, kv_k u64, kv_v u64,
	idx_c u64, idx_rl u64, stream voidptr) ! {
	qdim := qsa_hq * qsa_head_dim
	kv_dim := qsa_hkv * qsa_head_dim

	kt.qwen4_quant_q8_1(drv, u32(cdiv(d_model / 32, 256)), 1, 1, 256, 1, 1, 0, stream,
		x_ptr, g.q8, g.d8, g.s8, i32(d_model))!
	gguf_gemv(drv, kt, attn_q, 0, g.q8, g.d8, g.s8, g.qg, stream)!
	kt.qwen4_qsa_deinterleave_qg(drv, u32(cdiv(qdim, 256)), 1, 1, 256, 1, 1, 0, stream, g.qg,
		g.qbuf, g.gate, qsa_hq, qsa_head_dim)!
	gguf_gemv(drv, kt, attn_k, x_ptr, 0, 0, 0, g.kt, stream)!
	gguf_gemv(drv, kt, attn_v, x_ptr, 0, 0, 0, g.vt, stream)!
	gguf_gemv(drv, kt, idx_q_proj, x_ptr, 0, 0, 0, g.idx_q, stream)!
	gguf_gemv(drv, kt, idx_k_proj, x_ptr, 0, 0, 0, g.idx_kt, stream)!

	// pos and group-start cos/sin, then upload once
	gstart := pos - (pos % indexer_ratio)
	rope_cs(pos, theta, unsafe { &f32(g.h_rope) }, fp_at(g.h_rope, 32 * 4))
	rope_cs(gstart, theta, fp_at(g.h_rope, 64 * 4), fp_at(g.h_rope, 96 * 4))
	drv.memcpy_htod_async(g.rope, g.h_rope, 512, stream)!

	kt.qwen4_head_norm_rope_f32(drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, stream, g.qbuf,
		q_norm.d_ptr, g.rope, g.rope + 32 * 4, g.qbuf, qsa_hq, qsa_head_dim, qsa_rot, f32(1e-6))!
	kt.qwen4_head_norm_rope_f32(drv, u32(qsa_hkv), 1, 1, 256, 1, 1, 0, stream, g.kt, k_norm.d_ptr,
		g.rope, g.rope + 32 * 4, g.kt, qsa_hkv, qsa_head_dim, qsa_rot, f32(1e-6))!
	kt.qwen4_head_norm_rope_f32(drv, u32(indexer_heads), 1, 1, 256, 1, 1, 0, stream, g.idx_q,
		idx_q_norm.d_ptr, g.rope, g.rope + 32 * 4, g.idx_q, indexer_heads, indexer_head_dim,
		qsa_rot, f32(1e-6))!

	// Q8_0 KV append: DtoH k/v, quantise on the host, HtoD into the cache.
	drv.memcpy_dtoh_async(g.h_kv, g.kt, u64(kv_dim) * 4, stream)!
	drv.memcpy_dtoh_async(unsafe { voidptr(u64(g.h_kv) + 2048) }, g.vt, u64(kv_dim) * 4,
		stream)!
	drv.stream_sync(stream)!
	quant_kv_q8(unsafe { &f32(g.h_kv) }, kv_dim, unsafe { &u8(g.h_kv) })
	quant_kv_q8(unsafe { &f32(u64(g.h_kv) + 2048) }, kv_dim, unsafe { &u8(u64(g.h_kv) + 1024) })
	kv_off := u64(pos * qsa_kv_token_bytes)
	drv.memcpy_htod_async(kv_k + kv_off, g.h_kv, u64(qsa_kv_token_bytes), stream)!
	drv.memcpy_htod_async(kv_v + kv_off, unsafe { voidptr(u64(g.h_kv) + 1024) },
		u64(qsa_kv_token_bytes), stream)!

	kt.qwen4_qsa_indexer_append(drv, 1, 1, 1, 128, 1, 1, 0, stream, idx_c, idx_rl,
		g.idx_kt, idx_k_norm.d_ptr, g.rope + 64 * 4, g.rope + 96 * 4, f32(1e-6), pos, qsa_rot)!

	n_valid := pos + 1
	ngroups := n_valid / indexer_ratio
	bypass := if ngroups <= indexer_budget / indexer_ratio { 1 } else { 0 }
	kt.qwen4_qsa_index(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.idx_q, idx_c, n_valid, bypass,
		g.scores, g.active, g.nact)!
	mut n_active := ngroups
	if bypass == 0 {
		drv.memcpy_dtoh_async(g.idx_na, g.nact, 4, stream)!
		drv.stream_sync(stream)!
		n_active = int(unsafe { *&i32(g.idx_na) })
	}
	tail_from := ngroups * indexer_ratio
	n_tail := n_valid - tail_from

	kt.qwen4_qsa_attend_q8(drv, 2, 8, 1, 256, 1, 1, 0, stream, g.qbuf, kv_k, kv_v,
		g.active, n_active, tail_from, n_tail, g.po, g.pm, g.pl)!
	kt.qwen4_qsa_reduce_gate(drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, stream, g.po, g.pm, g.pl,
		g.gate, g.o)!

	kt.qwen4_quant_q8_1(drv, u32(cdiv(qdim / 32, 256)), 1, 1, 256, 1, 1, 0, stream, g.o, g.q8,
		g.d8, g.s8, i32(qdim))!
	gguf_gemv(drv, kt, attn_output, 0, g.q8, g.d8, g.s8, out_ptr, stream)!
}

fn C.avx2_moe_layer_gguf(pool voidptr, pkt voidptr, gate voidptr, gate_t i32, up voidptr,
	up_t i32, down voidptr, down_t i32, y voidptr) i32

pub fn (m &GgufModel) free_host() {
	m.embed.munmap()
	for r in m.routed {
		r.munmap()
	}
}

// ------------------------------------------------------------------ CLI

pub fn cmd_gguf_load(rest []string) {
	if rest.len < 1 {
		println('usage: --gguf-load <file.gguf> [--dump-dir <dir>]')
		exit(2)
	}
	path := rest[0]
	mut dump_dir := ''
	if rest.len > 2 && rest[1] == '--dump-dir' {
		dump_dir = rest[2]
	}
	run_gguf_load(path, dump_dir) or {
		eprintln('GGUF LOAD FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_load(path string, dump_dir string) ! {
	println('GGUF LOAD')
	g := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!

	mut m := gguf_model_open(path, &drv, &kt)!
	idx := g.find('token_embd.weight')
	if idx >= 0 {
		m.embed_dim = int(g.tensors[idx].dims[0])
	}
	mi := drv.mem_get_info()!
	println('  header: tensors=${g.n_tensors} gpu=${m.tensors.len} routed=${m.routed.len} mtp_skipped=${m.skipped_mtp}')
	println('  gpu weights: ${f64(m.gpu_bytes) / 1048576.0:.1f} MiB  slab=${f64(m.slab_bytes) / 1048576.0:.1f} MiB  free=${f64(mi.free) / 1048576.0:.1f} MiB')
	println('  arena: ctx=${m.plan.ctx} kv=${kv_name(m.plan.kv_q4)} kv_bytes=${m.plan.kv_bytes} idx_bytes=${m.plan.idx_bytes} total=${f64(m.plan.total_bytes) / 1048576.0:.1f} MiB')
	mut tk := m.type_counts.keys()
	tk.sort()
	mut parts := []string{}
	for t in tk {
		parts << '${ggml_type_name(t)}:${m.type_counts[t]}'
	}
	println('  types ' + parts.join(' '))

	if dump_dir != '' {
		dump_tensors(&drv, &kt, &m, dump_dir)!
	}
	m.free_host()
	println('GGUF LOAD PASS')
}

fn dump_tensors(drv &CudaDriver, kt &KernelTable, m &GgufModel, dir string) ! {
	os.mkdir_all(dir) or { return error('mkdir ${dir}: ${err}') }
	mut max_in := 0
	mut max_out := 0
	for t in m.tensors {
		if t.n_in > max_in {
			max_in = t.n_in
		}
		if t.n_out > max_out {
			max_out = t.n_out
		}
	}
	stream := drv.stream_create()!
	dx := drv.mem_alloc(u64(max_in) * 4)!
	dq8 := drv.mem_alloc(u64(max_in))!
	dd8 := drv.mem_alloc(u64(max_in / 32) * 4)!
	ds8 := drv.mem_alloc(u64(max_in / 32) * 4)!
	dy := drv.mem_alloc(u64(max_out) * 4)!

	mut xf := []f32{len: max_in}
	for t in m.tensors {
		// deterministic activation (no wrapping ops; i64 LCG then scale)
		for i in 0 .. t.n_in {
			s := (i64(i) * 1103515245 + 12345) & i64(0x7fffffff)
			xf[i] = f32(s) / 1.0e9 - 1.0
		}
		drv.memcpy_htod_async(dx, unsafe { voidptr(&xf[0]) }, u64(t.n_in) * 4, stream)!
		if t.gtype != .f32 && t.gtype != .bf16 {
			qg := u32((t.n_in / 32 + 255) / 256)
			kt.qwen4_quant_q8_1(drv, qg, 1, 1, 256, 1, 1, 0, stream, dx, dq8, dd8, ds8,
				i32(t.n_in))!
		}
		gguf_gemv(drv, kt, t, dx, dq8, dd8, ds8, dy, stream)!
		drv.stream_sync(stream)!

		mut y := []f32{len: t.n_out}
		drv.memcpy_dtoh(unsafe { voidptr(&y[0]) }, dy, u64(t.n_out) * 4)!
		_ = C.qw4_write_file('${dir}/${t.name}.x.f32'.str, unsafe { voidptr(&xf[0]) },
			u64(t.n_in) * 4)
		_ = C.qw4_write_file('${dir}/${t.name}.y.f32'.str, unsafe { voidptr(&y[0]) },
			u64(t.n_out) * 4)
	}
	println('  dumped ${m.tensors.len} tensors -> ${dir}')
}

// ------------------------------------------------------------------ HC + head
//
// Diagnostic for Phase 4a-2: run the full HC machinery (two mixer blocks +
// final mixer) and the Q6_K head on a real embed row, with no attention / MoE
// in between. The synthetic NumPy gate in tools/tests/test_gguf.py replays the
// exact same chain independently.

pub fn cmd_gguf_hc(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-hc <file.gguf> <token> <out_dir>')
		exit(2)
	}
	tok := rest[1].int()
	run_gguf_hc(rest[0], tok, rest[2]) or {
		eprintln('GGUF HC FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_hc(path string, token int, out_dir string) ! {
	println('GGUF HC')
	g := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!

	mut m := gguf_model_open(path, &drv, &kt)!
	ei := g.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-hc: no token_embd.weight')
	}
	m.embed_dim = int(g.tensors[ei].dims[0])
	tok_rows := int(g.tensors[ei].dims[1])
	if token < 0 || token >= tok_rows {
		return error('gguf-hc: token ${token} out of range [0, ${tok_rows})')
	}
	out_w := m.gt('output.weight')!

	sc := gguf_scratch_alloc(&drv, out_w.n_out)!
	stream := drv.stream_create()!

	m.embed_row_broadcast(token, unsafe { &f32(sc.h_emb) }, hc_streams)
	hcsz := u64(hc_streams * d_model)
	drv.memcpy_htod_async(sc.h, sc.h_emb, hcsz * 4, stream)!

	an := m.gt('blk.0.hc_attn_norm.weight')!
	adi := m.gt('blk.0.hc_attn_down_inject.weight')!
	au := m.gt('blk.0.hc_attn_up.weight')!
	fnorm := m.gt('blk.0.hc_ffn_norm.weight')!
	fdi := m.gt('blk.0.hc_ffn_down_inject.weight')!
	fu := m.gt('blk.0.hc_ffn_up.weight')!
	on := m.gt('output_hc_norm.weight')!
	od := m.gt('output_hc_down.weight')!
	ou := m.gt('output_hc_up.weight')!

	gguf_hc_pre(&drv, &kt, &sc, &an, &adi, &au, sc.h, stream)!
	gguf_hc_post(&drv, &kt, &sc, sc.h, sc.mixed, stream)!
	gguf_hc_pre(&drv, &kt, &sc, &fnorm, &fdi, &fu, sc.h, stream)!
	gguf_hc_post(&drv, &kt, &sc, sc.h, sc.mixed, stream)!
	gguf_hc_final(&drv, &kt, &sc, &on, &od, &ou, sc.h, stream)!
	gguf_head(&drv, &kt, &sc, &out_w, stream)!
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	hc_h := drv.host_alloc(u64(d_model) * 4, 0)!
	log_h := drv.host_alloc(u64(out_w.n_out) * 4, 0)!
	drv.memcpy_dtoh(hc_h, sc.fout, u64(d_model) * 4)!
	drv.memcpy_dtoh(log_h, sc.logits, u64(out_w.n_out) * 4)!
	_ = C.qw4_write_file('${out_dir}/hc_out.f32'.str, hc_h, u64(d_model) * 4)
	_ = C.qw4_write_file('${out_dir}/logits.f32'.str, log_h, u64(out_w.n_out) * 4)
	drv.host_free(hc_h)
	drv.host_free(log_h)
	gguf_scratch_free(&drv, &sc)
	m.free_host()
	println('GGUF HC PASS token=${token} vocab=${out_w.n_out}')
}

// ------------------------------------------------------------ PLE (Engram)
//
// Layer-1 per-layer embedding. The GGUF tensors are `blk.1.ple_key [2048,8192]`
// and `ple_value [2048,2048]` (BF16), folded `ple_norm_{key,query,conv}` [8192],
// and `ple_conv1d [4,8192]` (BF16 depthwise k=4, dilation 3, no bias). The 16
// gathered n-gram rows (8 bigram + 8 trigram) concatenate to a 2048-dim vector;
// the engine reuses `engram_io.gather_q8_1` for both the Q4_0 `.bin` and Q8_0
// `.gguf` stores, then dequantises the packet to f32 for the BF16 projections.
// Hashing uses the GGUF PLE metadata (constants are the fallback) and restarts
// a segment at the EOS/pad token.

pub struct GgufPle {
pub mut:
	has_engram bool
	io         EngramIo
	tok_hist   [8]u32
	slots      [16]int
	rows       [16]i64
	mult       [3]u64
	offs       [16]i64
	sizes      [16]i64
	pad        u32
	h_pkt      voidptr // engram_q8_1_bytes (2560)
	h_x        voidptr // d_model f32
	h_h        voidptr // len * hc_streams * d_model f32
	h_out      voidptr // len * hc_streams * d_model f32
	hdev       u64
	ple_x      u64
	key        u64
	valv       u64
	kn         u64
	qn         u64
	gated      u64
	normed     u64
	conv       u64
	conv_w     u64
	conv_state u64
}

fn (g &GgufPle) rows_for(pos int) [16]i64 {
	t0 := u64(unsafe { g.tok_hist[pos & 7] })
	mut t1 := u64(g.pad)
	mut t2 := u64(g.pad)
	if pos >= 1 {
		t1 = u64(unsafe { g.tok_hist[(pos - 1) & 7] })
	}
	if pos >= 2 {
		t2 = u64(unsafe { g.tok_hist[(pos - 2) & 7] })
	}
	if t1 == u64(g.pad) {
		t2 = u64(g.pad)
	}
	mut rows := [16]i64{}
	for h in 0 .. ngram_heads {
		ng := if h < 8 { 2 } else { 3 }
		rows[h] = i64(C.qw4_ple_row(t0, t1, t2, ng, g.mult[0], g.mult[1], g.mult[2],
			u64(g.sizes[h]), u64(g.offs[h])))
	}
	return rows
}

fn gguf_ple_alloc(drv &CudaDriver, len int) !GgufPle {
	hcsz := u64(hc_streams * d_model)
	nconv := hc_streams * d_model
	return GgufPle{
		h_pkt:      drv.host_alloc(u64(engram_q8_1_bytes), 0)!
		h_x:        drv.host_alloc(u64(d_model) * 4, 0)!
		h_h:        drv.host_alloc(u64(len) * hcsz * 4, 0)!
		h_out:      drv.host_alloc(u64(len) * hcsz * 4, 0)!
		hdev:       drv.mem_alloc(hcsz * 4)!
		ple_x:      drv.mem_alloc(u64(d_model) * 4)!
		key:        drv.mem_alloc(hcsz * 4)!
		valv:       drv.mem_alloc(u64(d_model) * 4)!
		kn:         drv.mem_alloc(hcsz * 4)!
		qn:         drv.mem_alloc(hcsz * 4)!
		gated:      drv.mem_alloc(hcsz * 4)!
		normed:     drv.mem_alloc(hcsz * 4)!
		conv:       drv.mem_alloc(hcsz * 4)!
		conv_w:     drv.mem_alloc(u64(nconv * 4) * 4)!
		conv_state: drv.mem_alloc(u64(nconv * 9) * 4)!
	}
}

fn gguf_ple_free(drv &CudaDriver, g &GgufPle) {
	for p in [g.h_pkt, g.h_x, g.h_h, g.h_out] {
		drv.host_free(p)
	}
	for p in [g.hdev, g.ple_x, g.key, g.valv, g.kn, g.qn, g.gated, g.normed, g.conv, g.conv_w,
		g.conv_state] {
		drv.mem_free(p)
	}
}

// BF16 `ple_conv1d` -> fp32 for `qwen4_ple_conv` (one-time 64 KiB round trip).
fn gguf_ple_conv_w(drv &CudaDriver, t &GpuTensor, g &GgufPle) ! {
	n := hc_streams * d_model * 4
	mut bf := []u16{len: n}
	drv.memcpy_dtoh(unsafe { voidptr(&bf[0]) }, t.d_ptr, u64(n) * 2)!
	mut fw := []f32{len: n}
	for i in 0 .. n {
		fw[i] = C.qw4_bits_to_f32(u32(bf[i]) << 16)
	}
	drv.memcpy_htod(g.conv_w, unsafe { voidptr(&fw[0]) }, u64(n) * 4)!
}

fn (mut g GgufPle) reset(drv &CudaDriver, kt &KernelTable, stream voidptr) ! {
	for i in 0 .. 8 {
		g.tok_hist[i] = 0
	}
	n := hc_streams * d_model * 9
	kt.qwen4_zero_f32(drv, u32(cdiv(n, 256)), 1, 1, 256, 1, 1, 0, stream, g.conv_state,
		i32(n))!
}

// Pre-Layer-0: advance the token ring and submit the 16 row reads.
fn (mut g GgufPle) submit(tok u32, pos int) ! {
	g.tok_hist[pos & 7] = tok
	if !g.has_engram {
		return
	}
	g.rows = g.rows_for(pos)
	g.io.begin_rows(unsafe { &g.rows[0] }, ngram_heads, unsafe { &g.slots[0] })!
}

// At Layer 1: reap rows -> gather Q8_1 -> dequant -> key/value -> gate -> conv
// -> add into all HC streams `h_ptr` (in place).
fn (mut g GgufPle) inject(drv &CudaDriver, kt &KernelTable, key_t &GpuTensor, val_t &GpuTensor,
	nk &GpuTensor, nq &GpuTensor, nc &GpuTensor, h_ptr u64, stream voidptr) ! {
	if !g.has_engram {
		return
	}
	g.io.wait_rows(unsafe { &g.slots[0] }, ngram_heads)!
	g.io.gather_q8_1(unsafe { &g.slots[0] }, g.h_pkt)

	// `h_x` is a single pinned staging row; the previous token's async HtoD may
	// still be reading it, so drain before overwriting it on the host.
	drv.stream_sync(stream)!

	q8 := unsafe { &i8(g.h_pkt) }
	d8 := unsafe { &f32(u64(g.h_pkt) + u64(d_model)) }
	fx := unsafe { &f32(g.h_x) }
	for b in 0 .. d_model / 32 {
		db := unsafe { d8[b] }
		for j in 0 .. 32 {
			unsafe {
				fx[b * 32 + j] = db * f32(q8[b * 32 + j])
			}
		}
	}
	drv.memcpy_htod_async(g.ple_x, g.h_x, u64(d_model) * 4, stream)!

	gguf_gemv(drv, kt, key_t, g.ple_x, 0, 0, 0, g.key, stream)!
	gguf_gemv(drv, kt, val_t, g.ple_x, 0, 0, 0, g.valv, stream)!

	hcsz := hc_streams * d_model
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, g.key,
		nk.d_ptr, g.kn, hc_streams, d_model, f32(1e-6))!
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		nq.d_ptr, g.qn, hc_streams, d_model, f32(1e-6))!
	kt.qwen4_ple_gate(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, g.kn, g.qn, g.valv,
		g.gated, d_model)!
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, g.gated,
		nc.d_ptr, g.normed, hc_streams, d_model, f32(1e-6))!
	kt.qwen4_ple_conv(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, g.normed,
		g.conv_w, g.conv_state, g.conv, hcsz)!
	kt.qwen4_add_residual(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, g.gated,
		g.conv, g.gated, hcsz)!
	kt.qwen4_add_residual(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		g.gated, h_ptr, hcsz)!
}

// ------------------------------------------------------------------ MoE
//
// F32 router (`ffn_gate_inp`) -> Q8_1 activation in the dispatch packet ->
// `qwen4_router_top8`, then the shared expert on the GPU runs concurrently with
// the 6-thread AVX2 routed path. Routed tensors are the split
// `ffn_{gate,up,down}_exps` mmaps, each with its own ggml_type.

const gguf_moe_packet_bytes = 2624

pub struct GgufMoe {
pub mut:
	h_pkt voidptr // dispatch packet (2624)
	h_y   voidptr // d_model f32 (routed)
	pool  voidptr
	ev0   voidptr
	ev1   voidptr
	d_pkt  u64
	logits u64 // 256 f32
	x_in   u64 // d_model f32
	sg     u64 // d_ff
	su     u64 // d_ff
	smid   u64 // d_ff
	sdown  u64 // d_model (shared expert output)
	d_y    u64 // d_model (routed output)
	out    u64 // d_model
	q8     u64 // d_ff i8
	d8     u64 // d_ff/32 f32
	s8     u64 // d_ff/32 f32
}

fn gguf_moe_alloc(drv &CudaDriver, threads int) !GgufMoe {
	pool := C.avx2_moe_pool_create(threads)
	if pool == voidptr(0) {
		return error('avx2_moe_pool_create(${threads}) failed')
	}
	return GgufMoe{
		h_pkt:  drv.host_alloc(u64(gguf_moe_packet_bytes), 0)!
		h_y:    drv.host_alloc(u64(d_model) * 4, 0)!
		pool:   pool
		ev0:    drv.event_create()!
		ev1:    drv.event_create()!
		d_pkt:  drv.mem_alloc(u64(gguf_moe_packet_bytes))!
		logits: drv.mem_alloc(256 * 4)!
		x_in:   drv.mem_alloc(u64(d_model) * 4)!
		sg:     drv.mem_alloc(u64(d_ff) * 4)!
		su:     drv.mem_alloc(u64(d_ff) * 4)!
		smid:   drv.mem_alloc(u64(d_ff) * 4)!
		sdown:  drv.mem_alloc(u64(d_model) * 4)!
		d_y:    drv.mem_alloc(u64(d_model) * 4)!
		out:    drv.mem_alloc(u64(d_model) * 4)!
		q8:     drv.mem_alloc(u64(d_ff))!
		d8:     drv.mem_alloc(u64(cdiv(d_ff, 32)) * 4)!
		s8:     drv.mem_alloc(u64(cdiv(d_ff, 32)) * 4)!
	}
}

fn gguf_moe_free(drv &CudaDriver, g &GgufMoe) {
	drv.host_free(g.h_pkt)
	drv.host_free(g.h_y)
	if g.pool != voidptr(0) {
		C.avx2_moe_pool_destroy(g.pool)
	}
	for p in [g.d_pkt, g.logits, g.x_in, g.sg, g.su, g.smid, g.sdown, g.d_y, g.out, g.q8, g.d8,
		g.s8] {
		drv.mem_free(p)
	}
}

fn gguf_moe_step(drv &CudaDriver, kt &KernelTable, g &GgufMoe, gate_inp &GpuTensor,
	gate_inp_shexp &GpuTensor, gate_sh &GpuTensor, up_sh &GpuTensor, down_sh &GpuTensor,
	gp voidptr, gt GgmlType, up voidptr, ut GgmlType, dp voidptr, dt GgmlType, x_ptr u64,
	out_ptr u64, stream voidptr, dma voidptr, prof &GgufProf) ! {
	q8 := g.d_pkt
	d8 := g.d_pkt + u64(d_model)
	s8 := g.d_pkt + u64(d_model + 256)
	t_g0 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }

	// Router: Q8_1 -> packet, F32 logits, top-8 + normalise.
	kt.qwen4_quant_q8_1(drv, u32(cdiv(d_model / 32, 256)), 1, 1, 256, 1, 1, 0, stream, x_ptr,
		q8, d8, s8, i32(d_model))!
	gguf_gemv(drv, kt, gate_inp, x_ptr, 0, 0, 0, g.logits, stream)!
	kt.qwen4_router_top8(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.logits, g.d_pkt)!

	// Packet DtoH on dma, then the shared expert on compute overlaps the CPU.
	drv.event_record(g.ev0, stream)!
	drv.stream_wait_event(dma, g.ev0)!
	drv.memcpy_dtoh_async(g.h_pkt, g.d_pkt, u64(gguf_moe_packet_bytes), dma)!

	gguf_gemv(drv, kt, gate_sh, 0, q8, d8, s8, g.sg, stream)!
	gguf_gemv(drv, kt, up_sh, 0, q8, d8, s8, g.su, stream)!
	kt.qwen4_swiglu_f32(drv, u32(cdiv(d_ff, 256)), 1, 1, 256, 1, 1, 0, stream, g.sg, g.su,
		g.smid, d_ff)!
	kt.qwen4_quant_q8_1(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.smid, g.q8, g.d8, g.s8,
		i32(d_ff))!
	gguf_gemv(drv, kt, down_sh, 0, g.q8, g.d8, g.s8, g.sdown, stream)!
	kt.qwen4_shared_expert_gate_f32(drv, 1, 1, 1, 256, 1, 1, 0, stream, gate_inp_shexp.d_ptr,
		x_ptr, g.sdown, i32(d_model))!

	// Routed experts on the 6-thread pool; the packet is already on the host.
	drv.stream_sync(dma)!
	t_c0 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }
	rc := C.avx2_moe_layer_gguf(g.pool, g.h_pkt, gp, i32(gt.id()), up, i32(ut.id()), dp,
		i32(dt.id()), g.h_y)
	t_c1 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }
	if rc != 0 {
		return error('avx2_moe_layer_gguf rc=${rc}')
	}
	drv.memcpy_htod_async(g.d_y, g.h_y, u64(d_model) * 4, dma)!
	drv.event_record(g.ev1, dma)!
	drv.stream_wait_event(stream, g.ev1)!
	kt.qwen4_add_residual(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, g.sdown,
		g.d_y, out_ptr, d_model)!
	t_g1 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }
	if prof.prof_on {
		unsafe {
			prof.moe_gpu += (t_c0 - t_g0) + (t_g1 - t_c1)
			prof.moe_cpu += t_c1 - t_c0
		}
	}
}

// ------------------------------------------------------------------ GDN CLI

pub fn cmd_gguf_gdn(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-gdn <file.gguf> <t0,t1,...> <out_dir>')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[1].split(',') {
		toks << s.int()
	}
	run_gguf_gdn_cli(rest[0], toks, rest[2]) or {
		eprintln('GGUF GDN FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_gdn_cli(path string, toks []int, out_dir string) ! {
	if toks.len == 0 {
		return error('gguf-gdn: empty token list')
	}
	println('GGUF GDN')
	g := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := g.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-gdn: no token_embd.weight')
	}
	m.embed_dim = int(g.tensors[ei].dims[0])
	tok_rows := int(g.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-gdn: token ${t} out of range [0, ${tok_rows})')
		}
	}

	qkv_gate := m.gt('blk.0.attn_qkv_gate.weight')!
	beta_alpha := m.gt('blk.0.ssm_beta_alpha.weight')!
	ssm_a := m.gt('blk.0.ssm_a')!
	ssm_dt := m.gt('blk.0.ssm_dt.bias')!
	ssm_conv := m.gt('blk.0.ssm_conv1d.weight')!
	ssm_norm := m.gt('blk.0.ssm_norm.weight')!
	ssm_out := m.gt('blk.0.ssm_out.weight')!

	gdn := gguf_gdn_alloc(&drv)!
	stream := drv.stream_create()!
	gguf_gdn_reset(&drv, &kt, &gdn, stream)!
	drv.stream_sync(stream)!

	hos := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	// One pinned row per token: overwriting a single staging row on the host while
	// its async HtoD is still in flight would race the upload.
	h_xs := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	for step, tok in toks {
		m.embed_row(tok, unsafe { &f32(u64(h_xs) + u64(step * d_model) * 4) })
	}
	for step, _ in toks {
		drv.memcpy_htod_async(gdn.x_in, unsafe { voidptr(u64(h_xs) + u64(step * d_model) * 4) },
			u64(d_model) * 4, stream)!
		gguf_gdn_step(&drv, &kt, &gdn, &qkv_gate, &beta_alpha, &ssm_a, &ssm_dt, &ssm_conv,
			&ssm_norm, &ssm_out, gdn.x_in, gdn.out, gdn.state, gdn.ring, stream)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(hos) + u64(step * d_model) * 4) }, gdn.out,
			u64(d_model) * 4, stream)!
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/gdn_${step}.f32'.str,
			unsafe { voidptr(u64(hos) + u64(step * d_model) * 4) }, u64(d_model) * 4)
	}
	drv.host_free(h_xs)
	drv.host_free(hos)
	gguf_gdn_free(&drv, &gdn)
	m.free_host()
	println('GGUF GDN PASS steps=${toks.len}')
}

// ------------------------------------------------------------------ QSA CLI

pub fn cmd_gguf_qsa(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-qsa <file.gguf> <t0,t1,...> <out_dir>')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[1].split(',') {
		toks << s.int()
	}
	run_gguf_qsa_cli(rest[0], toks, rest[2]) or {
		eprintln('GGUF QSA FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_qsa_cli(path string, toks []int, out_dir string) ! {
	if toks.len == 0 {
		return error('gguf-qsa: empty token list')
	}
	println('GGUF QSA')
	gf := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-qsa: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])
	tok_rows := int(gf.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-qsa: token ${t} out of range [0, ${tok_rows})')
		}
	}
	theta := if gf.rope_freq_base != 0 { gf.rope_freq_base } else { 10000000.0 }

	attn_q := m.gt('blk.3.attn_q.weight')!
	attn_k := m.gt('blk.3.attn_k.weight')!
	attn_v := m.gt('blk.3.attn_v.weight')!
	attn_output := m.gt('blk.3.attn_output.weight')!
	q_norm := m.gt('blk.3.attn_q_norm.weight')!
	k_norm := m.gt('blk.3.attn_k_norm.weight')!
	idx_q_proj := m.gt('blk.3.indexer.q_proj.weight')!
	idx_k_proj := m.gt('blk.3.indexer.k_proj.weight')!
	idx_q_norm := m.gt('blk.3.indexer.q_norm.weight')!
	idx_k_norm := m.gt('blk.3.indexer.k_norm.weight')!

	qsa := gguf_qsa_alloc(&drv, toks.len)!
	stream := drv.stream_create()!
	gguf_qsa_reset(&drv, &kt, &qsa, toks.len, stream)!
	drv.stream_sync(stream)!

	for step, tok in toks {
		m.embed_row(tok, unsafe { &f32(u64(qsa.x_rows) + u64(step * d_model) * 4) })
	}
	for step, _ in toks {
		drv.memcpy_htod_async(qsa.xdev, unsafe { voidptr(u64(qsa.x_rows) + u64(step * d_model) * 4) },
			u64(d_model) * 4, stream)!
		gguf_qsa_step(&drv, &kt, &qsa, &attn_q, &attn_k, &attn_v, &attn_output, &q_norm,
			&k_norm, &idx_q_proj, &idx_k_proj, &idx_q_norm, &idx_k_norm, qsa.xdev, qsa.outdev,
			step, theta, qsa.kv_k, qsa.kv_v, qsa.idx_c, qsa.idx_rl, stream)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(qsa.out_rows) + u64(step * d_model) * 4) },
			qsa.outdev, u64(d_model) * 4, stream)!
	}
	ng := toks.len / indexer_ratio
	if ng > 0 {
		drv.memcpy_dtoh_async(qsa.idx_h, qsa.idx_c, u64(ng * indexer_head_dim) * 4, stream)!
		drv.memcpy_dtoh_async(qsa.score_h, qsa.scores, u64(ng) * 4, stream)!
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/out_${step}.f32'.str,
			unsafe { voidptr(u64(qsa.out_rows) + u64(step * d_model) * 4) }, u64(d_model) * 4)
	}
	if ng > 0 {
		_ = C.qw4_write_file('${out_dir}/idx.f32'.str, qsa.idx_h,
			u64(ng * indexer_head_dim) * 4)
		_ = C.qw4_write_file('${out_dir}/scores.f32'.str, qsa.score_h, u64(ng) * 4)
	}
	gguf_qsa_free(&drv, &qsa)
	m.free_host()
	println('GGUF QSA PASS steps=${toks.len} groups=${ng}')
}

// ------------------------------------------------------------------ PLE CLI

pub fn cmd_gguf_ple(rest []string) {
	if rest.len < 4 {
		println('usage: --gguf-ple <file.gguf> <engram|-> <t0,t1,...> <out_dir>')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[2].split(',') {
		toks << s.int()
	}
	run_gguf_ple_cli(rest[0], rest[1], toks, rest[3]) or {
		eprintln('GGUF PLE FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_ple_cli(path string, engram_path string, toks []int, out_dir string) ! {
	if toks.len == 0 {
		return error('gguf-ple: empty token list')
	}
	println('GGUF PLE')
	gf := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-ple: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])
	tok_rows := int(gf.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-ple: token ${t} out of range [0, ${tok_rows})')
		}
	}

	key_t := m.gt('blk.1.ple_key.weight')!
	val_t := m.gt('blk.1.ple_value.weight')!
	nk := m.gt('blk.1.ple_norm_key.weight')!
	nq := m.gt('blk.1.ple_norm_query.weight')!
	nc := m.gt('blk.1.ple_norm_conv.weight')!
	cw := m.gt('blk.1.ple_conv1d.weight')!

	mut ple := gguf_ple_alloc(&drv, toks.len)!
	stream := drv.stream_create()!
	gguf_ple_conv_w(&drv, &cw, &ple)!

	ple.mult[0] = u64(ple_layer_multipliers[0])
	ple.mult[1] = u64(ple_layer_multipliers[1])
	ple.mult[2] = u64(ple_layer_multipliers[2])
	if gf.ple_layer_multipliers.len >= 3 {
		ple.mult[0] = u64(gf.ple_layer_multipliers[0])
		ple.mult[1] = u64(gf.ple_layer_multipliers[1])
		ple.mult[2] = u64(gf.ple_layer_multipliers[2])
	}
	for h in 0 .. ngram_heads {
		ple.offs[h] = ngram_head_offsets[h]
		ple.sizes[h] = ngram_head_vocab_sizes[h]
		if gf.ple_head_offsets.len >= ngram_heads {
			ple.offs[h] = gf.ple_head_offsets[h]
		}
		if gf.ple_head_vocab_sizes.len >= ngram_heads {
			ple.sizes[h] = gf.ple_head_vocab_sizes[h]
		}
	}
	ple.pad = if gf.eos_token_id > 0 { u32(gf.eos_token_id) } else { engram_pad_token }

	if engram_path != '-' && engram_path != '' && engram_path != 'none' {
		ple.io = engram_io_open(engram_path, voidptr(0))!
		ple.has_engram = true
	}
	ple.reset(&drv, &kt, stream)!
	drv.stream_sync(stream)!

	hcsz := u64(hc_streams * d_model)
	for step, tok in toks {
		m.embed_row_broadcast(tok, unsafe { &f32(u64(ple.h_h) + u64(step) * hcsz * 4) },
			hc_streams)
	}
	for step, tok in toks {
		drv.memcpy_htod_async(ple.hdev, unsafe { voidptr(u64(ple.h_h) + u64(step) * hcsz * 4) },
			hcsz * 4, stream)!
		ple.submit(u32(tok), step)!
		ple.inject(&drv, &kt, &key_t, &val_t, &nk, &nq, &nc, ple.hdev, stream)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(ple.h_out) + u64(step) * hcsz * 4) }, ple.hdev,
			hcsz * 4, stream)!
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/H_${step}.f32'.str,
			unsafe { voidptr(u64(ple.h_out) + u64(step) * hcsz * 4) }, hcsz * 4)
	}
	if ple.has_engram {
		ple.io.close()
	}
	gguf_ple_free(&drv, &ple)
	m.free_host()
	println('GGUF PLE PASS steps=${toks.len} engram=${ple.has_engram}')
}

// ------------------------------------------------------------------ MoE CLI

pub fn cmd_gguf_moe(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-moe <file.gguf> <t0,t1,...> <out_dir> [threads]')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[1].split(',') {
		toks << s.int()
	}
	mut threads := 6
	if rest.len >= 4 {
		threads = rest[3].int()
	}
	run_gguf_moe_cli(rest[0], toks, rest[2], threads) or {
		eprintln('GGUF MOE FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_moe_cli(path string, toks []int, out_dir string, threads int) ! {
	if toks.len == 0 {
		return error('gguf-moe: empty token list')
	}
	println('GGUF MOE')
	gf := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-moe: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])
	tok_rows := int(gf.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-moe: token ${t} out of range [0, ${tok_rows})')
		}
	}

	gate_inp := m.gt('blk.0.ffn_gate_inp.weight')!
	gate_inp_shexp := m.gt('blk.0.ffn_gate_inp_shexp.weight')!
	gate_sh := m.gt('blk.0.ffn_gate_shexp.weight')!
	up_sh := m.gt('blk.0.ffn_up_shexp.weight')!
	down_sh := m.gt('blk.0.ffn_down_shexp.weight')!
	gp := m.routed_ptr('blk.0.ffn_gate_exps.weight')!
	gt := m.routed_gtype('blk.0.ffn_gate_exps.weight')
	up := m.routed_ptr('blk.0.ffn_up_exps.weight')!
	ut := m.routed_gtype('blk.0.ffn_up_exps.weight')
	dp := m.routed_ptr('blk.0.ffn_down_exps.weight')!
	dt := m.routed_gtype('blk.0.ffn_down_exps.weight')

	moe := gguf_moe_alloc(&drv, threads)!
	moe_prof := GgufProf{}
	stream := drv.stream_create()!
	dma := drv.stream_create()!

	h_xs := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	h_outs := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	h_pkts := drv.host_alloc(u64(toks.len * gguf_moe_packet_bytes), 0)!
	for step, tok in toks {
		m.embed_row(tok, unsafe { &f32(u64(h_xs) + u64(step * d_model) * 4) })
	}
	for step, _ in toks {
		drv.memcpy_htod_async(moe.x_in, unsafe { voidptr(u64(h_xs) + u64(step * d_model) * 4) },
			u64(d_model) * 4, stream)!
		gguf_moe_step(&drv, &kt, &moe, &gate_inp, &gate_inp_shexp, &gate_sh, &up_sh,
			&down_sh, gp, gt, up, ut, dp, dt, moe.x_in, moe.out, stream, dma, &moe_prof)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(h_outs) + u64(step * d_model) * 4) },
			moe.out, u64(d_model) * 4, stream)!
		// the step drained the packet DtoH; copy it into this step's slot
		sp := unsafe { &u8(moe.h_pkt) }
		dstp := unsafe { &u8(u64(h_pkts) + u64(step * gguf_moe_packet_bytes)) }
		for i in 0 .. gguf_moe_packet_bytes {
			unsafe {
				dstp[i] = sp[i]
			}
		}
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/out_${step}.f32'.str,
			unsafe { voidptr(u64(h_outs) + u64(step * d_model) * 4) }, u64(d_model) * 4)
		_ = C.qw4_write_file('${out_dir}/pkt_${step}.bin'.str,
			unsafe { voidptr(u64(h_pkts) + u64(step * gguf_moe_packet_bytes)) },
			u64(gguf_moe_packet_bytes))
	}
	gguf_moe_free(&drv, &moe)
	drv.host_free(h_xs)
	drv.host_free(h_outs)
	drv.host_free(h_pkts)
	m.free_host()
	println('GGUF MOE PASS steps=${toks.len} threads=${threads}')
}


// ============================================================ full runtime

pub struct GgufProf {
pub mut:
	prof_on bool
	ple     u64
	hc      u64
	gdn     u64
	qsa     u64
	moe_gpu u64
	moe_cpu u64
	head    u64
}

struct GgufLayer {
mut:
	is_gdn   bool
	kind_idx int
	an   GpuTensor
	adi  GpuTensor
	au   GpuTensor
	hn   GpuTensor
	hdi  GpuTensor
	hu   GpuTensor
	ginp GpuTensor
	gins GpuTensor
	gsh  GpuTensor
	ush  GpuTensor
	dsh  GpuTensor
	gp voidptr
	gt GgmlType
	up voidptr
	ut GgmlType
	dp voidptr
	dt GgmlType
	qkv   GpuTensor
	ba    GpuTensor
	sa    GpuTensor
	sdt   GpuTensor
	sconv GpuTensor
	snrm  GpuTensor
	sout  GpuTensor
	aq  GpuTensor
	ak  GpuTensor
	av  GpuTensor
	ao  GpuTensor
	qn  GpuTensor
	kn  GpuTensor
	iq  GpuTensor
	ik  GpuTensor
	iqn GpuTensor
	ikn GpuTensor
	pk  GpuTensor
	pv  GpuTensor
	pnk GpuTensor
	pnq GpuTensor
	pnc GpuTensor
}

pub struct GgufRuntime {
pub mut:
	m        GgufModel
	drv      CudaDriver
	kt       KernelTable
	layers   []GgufLayer
	n_gdn    int
	n_qsa    int
	vsize    int
	ctx_cap  int
	theta    f64
	pos      int
	stream   voidptr
	dma      voidptr
	hc       GgufScratch
	gdn      GgufGdn
	qsa      GgufQsa
	ple      GgufPle
	moe      GgufMoe
	y_attn   u64
	gdn_state u64
	gdn_ring  u64
	qsa_kvk   u64
	qsa_kvv   u64
	qsa_idx   u64
	qsa_roll  u64
	ohc_norm GpuTensor
	ohc_down GpuTensor
	ohc_up   GpuTensor
	out_w    GpuTensor
	argmax   u64
	h_argmax voidptr
	h_logits voidptr
	rng      [4]u64
	prof     GgufProf
}

fn gguf_layer_is_gdn(m &GgufModel, l int) bool {
	return 'blk.${l}.attn_qkv_gate.weight' in m.by_name
}

fn gguf_runtime_open(mut drv CudaDriver, kt KernelTable, path string, engram_path string,
	threads int, ctx_cap int) !GgufRuntime {
	gf := gguf_open(path)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf runtime: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])

	mut nl := int(gf.block_count) - 1
	if nl <= 0 || nl > 40 {
		nl = 0
		for l in 0 .. 40 {
			if gguf_layer_is_gdn(&m, l) || 'blk.${l}.attn_q.weight' in m.by_name {
				nl = l + 1
			}
		}
	}
	if nl <= 0 {
		return error('gguf runtime: no layers found')
	}
	theta := if gf.rope_freq_base != 0 { gf.rope_freq_base } else { 10000000.0 }

	mut layers := []GgufLayer{cap: nl}
	mut n_gdn := 0
	mut n_qsa := 0
	for l in 0 .. nl {
		mut ly := GgufLayer{}
		ly.an = m.gt('blk.${l}.hc_attn_norm.weight')!
		ly.adi = m.gt('blk.${l}.hc_attn_down_inject.weight')!
		ly.au = m.gt('blk.${l}.hc_attn_up.weight')!
		ly.hn = m.gt('blk.${l}.hc_ffn_norm.weight')!
		ly.hdi = m.gt('blk.${l}.hc_ffn_down_inject.weight')!
		ly.hu = m.gt('blk.${l}.hc_ffn_up.weight')!
		ly.ginp = m.gt('blk.${l}.ffn_gate_inp.weight')!
		ly.gins = m.gt('blk.${l}.ffn_gate_inp_shexp.weight')!
		ly.gsh = m.gt('blk.${l}.ffn_gate_shexp.weight')!
		ly.ush = m.gt('blk.${l}.ffn_up_shexp.weight')!
		ly.dsh = m.gt('blk.${l}.ffn_down_shexp.weight')!
		ly.gp = m.routed_ptr('blk.${l}.ffn_gate_exps.weight')!
		ly.gt = m.routed_gtype('blk.${l}.ffn_gate_exps.weight')
		ly.up = m.routed_ptr('blk.${l}.ffn_up_exps.weight')!
		ly.ut = m.routed_gtype('blk.${l}.ffn_up_exps.weight')
		ly.dp = m.routed_ptr('blk.${l}.ffn_down_exps.weight')!
		ly.dt = m.routed_gtype('blk.${l}.ffn_down_exps.weight')
		if l == 1 && 'blk.1.ple_key.weight' in m.by_name {
			ly.pk = m.gt('blk.1.ple_key.weight')!
			ly.pv = m.gt('blk.1.ple_value.weight')!
			ly.pnk = m.gt('blk.1.ple_norm_key.weight')!
			ly.pnq = m.gt('blk.1.ple_norm_query.weight')!
			ly.pnc = m.gt('blk.1.ple_norm_conv.weight')!
		}
		if gguf_layer_is_gdn(&m, l) {
			ly.is_gdn = true
			ly.kind_idx = n_gdn
			n_gdn++
			ly.qkv = m.gt('blk.${l}.attn_qkv_gate.weight')!
			ly.ba = m.gt('blk.${l}.ssm_beta_alpha.weight')!
			ly.sa = m.gt('blk.${l}.ssm_a')!
			ly.sdt = m.gt('blk.${l}.ssm_dt.bias')!
			ly.sconv = m.gt('blk.${l}.ssm_conv1d.weight')!
			ly.snrm = m.gt('blk.${l}.ssm_norm.weight')!
			ly.sout = m.gt('blk.${l}.ssm_out.weight')!
		} else {
			ly.kind_idx = n_qsa
			n_qsa++
			ly.aq = m.gt('blk.${l}.attn_q.weight')!
			ly.ak = m.gt('blk.${l}.attn_k.weight')!
			ly.av = m.gt('blk.${l}.attn_v.weight')!
			ly.ao = m.gt('blk.${l}.attn_output.weight')!
			ly.qn = m.gt('blk.${l}.attn_q_norm.weight')!
			ly.kn = m.gt('blk.${l}.attn_k_norm.weight')!
			ly.iq = m.gt('blk.${l}.indexer.q_proj.weight')!
			ly.ik = m.gt('blk.${l}.indexer.k_proj.weight')!
			ly.iqn = m.gt('blk.${l}.indexer.q_norm.weight')!
			ly.ikn = m.gt('blk.${l}.indexer.k_norm.weight')!
		}
		layers << ly
	}

	vsize := m.gt('output.weight')!.n_out
	ohc_norm := m.gt('output_hc_norm.weight')!
	ohc_down := m.gt('output_hc_down.weight')!
	ohc_up := m.gt('output_hc_up.weight')!
	out_w := m.gt('output.weight')!

	hc := gguf_scratch_alloc(&drv, vsize)!
	gdn := gguf_gdn_alloc(&drv)!
	qsa := gguf_qsa_alloc(&drv, 1)!
	moe := gguf_moe_alloc(&drv, threads)!
	mut ple := gguf_ple_alloc(&drv, 1)!

	ple.mult[0] = u64(ple_layer_multipliers[0])
	ple.mult[1] = u64(ple_layer_multipliers[1])
	ple.mult[2] = u64(ple_layer_multipliers[2])
	if gf.ple_layer_multipliers.len >= 3 {
		ple.mult[0] = u64(gf.ple_layer_multipliers[0])
		ple.mult[1] = u64(gf.ple_layer_multipliers[1])
		ple.mult[2] = u64(gf.ple_layer_multipliers[2])
	}
	for h in 0 .. ngram_heads {
		ple.offs[h] = ngram_head_offsets[h]
		ple.sizes[h] = ngram_head_vocab_sizes[h]
		if gf.ple_head_offsets.len >= ngram_heads {
			ple.offs[h] = gf.ple_head_offsets[h]
		}
		if gf.ple_head_vocab_sizes.len >= ngram_heads {
			ple.sizes[h] = gf.ple_head_vocab_sizes[h]
		}
	}
	ple.pad = if gf.eos_token_id > 0 { u32(gf.eos_token_id) } else { engram_pad_token }
	if 'blk.1.ple_conv1d.weight' in m.by_name {
		cw := m.gt('blk.1.ple_conv1d.weight')!
		gguf_ple_conv_w(&drv, &cw, &ple)!
	}
	if engram_path != '' && engram_path != '-' && engram_path != 'none' {
		ple.io = engram_io_open(engram_path, voidptr(0))!
		ple.has_engram = true
	}

	cap := if ctx_cap < 1 { 64 } else { ctx_cap }
	maxg := cap / indexer_ratio + 1
	state_stride := u64(gdn_hv * gdn_head_dim * gdn_head_dim)
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	ring_stride := u64(conv_dim0 * (gdn_conv_k - 1))
	qsa_kv_per := u64(cap) * u64(qsa_kv_token_bytes)
	ngd := u64(if n_gdn > 0 { n_gdn } else { 1 })
	nqs := u64(if n_qsa > 0 { n_qsa } else { 1 })

	gdn_state := drv.mem_alloc(ngd * state_stride * 4)!
	gdn_ring := drv.mem_alloc(ngd * ring_stride * 4)!
	qsa_kvk := drv.mem_alloc(nqs * qsa_kv_per)!
	qsa_kvv := drv.mem_alloc(nqs * qsa_kv_per)!
	qsa_idx := drv.mem_alloc(nqs * u64(maxg * indexer_head_dim) * 4)!
	qsa_roll := drv.mem_alloc(nqs * u64(indexer_head_dim) * 4)!
	y_attn := drv.mem_alloc(u64(d_model) * 4)!
	argmax := drv.mem_alloc(4)!
	h_argmax := drv.host_alloc(4, 0)!
	h_logits := drv.host_alloc(u64(vsize) * 4, 0)!
	stream := drv.stream_create()!
	dma := drv.stream_create()!

	mut rt := GgufRuntime{
		m:          m
		drv:        drv
		kt:         kt
		layers:     layers
		n_gdn:      n_gdn
		n_qsa:      n_qsa
		vsize:      vsize
		ctx_cap:    cap
		theta:      theta
		pos:        0
		stream:     stream
		dma:        dma
		hc:         hc
		gdn:        gdn
		qsa:        qsa
		ple:        ple
		moe:        moe
		y_attn:     y_attn
		gdn_state:  gdn_state
		gdn_ring:   gdn_ring
		qsa_kvk:    qsa_kvk
		qsa_kvv:    qsa_kvv
		qsa_idx:    qsa_idx
		qsa_roll:   qsa_roll
		ohc_norm:   ohc_norm
		ohc_down:   ohc_down
		ohc_up:     ohc_up
		out_w:      out_w
		argmax:     argmax
		h_argmax:   h_argmax
		h_logits:   h_logits
	}
	for i in 0 .. 4 {
		rt.rng[i] = C.qw4_seed_word(session_seed, i)
	}
	rt.reset()!
	return rt
}

fn (mut rt GgufRuntime) reset() ! {
	drv := rt.drv
	kt := rt.kt
	rt.pos = 0
	ngd := if rt.n_gdn > 0 { rt.n_gdn } else { 1 }
	nqs := if rt.n_qsa > 0 { rt.n_qsa } else { 1 }
	state_n := ngd * gdn_hv * gdn_head_dim * gdn_head_dim
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	ring_n := ngd * conv_dim0 * (gdn_conv_k - 1)
	kt.qwen4_zero_f32(&drv, u32(cdiv(state_n, 256)), 1, 1, 256, 1, 1, 0, rt.stream,
		rt.gdn_state, i32(state_n))!
	kt.qwen4_zero_f32(&drv, u32(cdiv(ring_n, 256)), 1, 1, 256, 1, 1, 0, rt.stream,
		rt.gdn_ring, i32(ring_n))!
	kv_f := nqs * rt.ctx_cap * qsa_kv_token_bytes / 4
	kt.qwen4_zero_f32(&drv, u32(cdiv(kv_f, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_kvk,
		i32(kv_f))!
	kt.qwen4_zero_f32(&drv, u32(cdiv(kv_f, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_kvv,
		i32(kv_f))!
	maxg := rt.ctx_cap / indexer_ratio + 1
	idxf := nqs * maxg * indexer_head_dim
	kt.qwen4_zero_f32(&drv, u32(cdiv(idxf, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_idx,
		i32(idxf))!
	rollf := nqs * indexer_head_dim
	kt.qwen4_zero_f32(&drv, u32(cdiv(rollf, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_roll,
		i32(rollf))!
	rt.ple.reset(&drv, &kt, rt.stream)!
	drv.stream_sync(rt.stream)!
}

fn (mut rt GgufRuntime) reseed(seed u64) {
	for i in 0 .. 4 {
		rt.rng[i] = C.qw4_seed_word(seed, i)
	}
}

fn (mut rt GgufRuntime) sample(temp f32) u32 {
	lg := unsafe { &f32(rt.h_logits) }
	mut mx := f32(-1.0e30)
	for i in 0 .. rt.vsize {
		v := unsafe { lg[i] }
		if v > mx {
			mx = v
		}
	}
	inv := f32(1.0) / temp
	mut sum := f64(0)
	for i in 0 .. rt.vsize {
		sum += f64(math.exp(f64((unsafe { lg[i] } - mx) * inv)))
	}
	u := f64(C.qw4_xoshiro_next(&rt.rng[0]) >> 11) * (1.0 / 9007199254740992.0) * sum
	mut acc := f64(0)
	for i in 0 .. rt.vsize {
		acc += f64(math.exp(f64((unsafe { lg[i] } - mx) * inv)))
		if acc >= u {
			return u32(i)
		}
	}
	return u32(rt.vsize - 1)
}

// Zero-alloc per-token forward. Returns the sampled token id.
fn (mut rt GgufRuntime) forward_token(tok u32, temp f32) !u32 {
	if rt.pos >= rt.ctx_cap {
		return error('context limit reached (${rt.ctx_cap})')
	}
	drv := rt.drv
	kt := rt.kt
	stream := rt.stream
	dma := rt.dma
	hcsz := u64(hc_streams * d_model)

	rt.ple.submit(tok, rt.pos)!
	rt.m.embed_row_broadcast(int(tok), unsafe { &f32(rt.hc.h_emb) }, hc_streams)
	drv.memcpy_htod_async(rt.hc.h, rt.hc.h_emb, hcsz * 4, stream)!

	state_stride := u64(gdn_hv * gdn_head_dim * gdn_head_dim) * 4
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	ring_stride := u64(conv_dim0 * (gdn_conv_k - 1)) * 4
	kvper := u64(rt.ctx_cap) * u64(qsa_kv_token_bytes)
	maxg := rt.ctx_cap / indexer_ratio + 1

	for l in 0 .. rt.layers.len {
		ly := rt.layers[l]
		if l == 1 && rt.ple.has_engram {
			tp := C.qw4_now_us()
			rt.ple.inject(&drv, &kt, &ly.pk, &ly.pv, &ly.pnk, &ly.pnq, &ly.pnc, rt.hc.h,
				stream)!
			if rt.prof.prof_on {
				drv.stream_sync(stream)!
				rt.prof.ple += C.qw4_now_us() - tp
			}
		}
		// attention block
		th := C.qw4_now_us()
		gguf_hc_pre(&drv, &kt, &rt.hc, &ly.an, &ly.adi, &ly.au, rt.hc.h, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th
		}
		ta := C.qw4_now_us()
		if ly.is_gdn {
			state := rt.gdn_state + u64(ly.kind_idx) * state_stride
			ring := rt.gdn_ring + u64(ly.kind_idx) * ring_stride
			gguf_gdn_step(&drv, &kt, &rt.gdn, &ly.qkv, &ly.ba, &ly.sa, &ly.sdt, &ly.sconv,
				&ly.snrm, &ly.sout, rt.hc.mixed, rt.y_attn, state, ring, stream)!
		} else {
			kvk := rt.qsa_kvk + u64(ly.kind_idx) * kvper
			kvv := rt.qsa_kvv + u64(ly.kind_idx) * kvper
			idxc := rt.qsa_idx + u64(ly.kind_idx) * u64(maxg * indexer_head_dim) * 4
			idxrl := rt.qsa_roll + u64(ly.kind_idx) * u64(indexer_head_dim) * 4
			gguf_qsa_step(&drv, &kt, &rt.qsa, &ly.aq, &ly.ak, &ly.av, &ly.ao, &ly.qn, &ly.kn,
				&ly.iq, &ly.ik, &ly.iqn, &ly.ikn, rt.hc.mixed, rt.y_attn, rt.pos, rt.theta, kvk,
				kvv, idxc, idxrl, stream)!
		}
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			if ly.is_gdn {
				rt.prof.gdn += C.qw4_now_us() - ta
			} else {
				rt.prof.qsa += C.qw4_now_us() - ta
			}
		}
		th2 := C.qw4_now_us()
		gguf_hc_post(&drv, &kt, &rt.hc, rt.hc.h, rt.y_attn, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th2
		}
		// mlp block
		th3 := C.qw4_now_us()
		gguf_hc_pre(&drv, &kt, &rt.hc, &ly.hn, &ly.hdi, &ly.hu, rt.hc.h, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th3
		}
		gguf_moe_step(&drv, &kt, &rt.moe, &ly.ginp, &ly.gins, &ly.gsh, &ly.ush, &ly.dsh, ly.gp,
			ly.gt, ly.up, ly.ut, ly.dp, ly.dt, rt.hc.mixed, rt.moe.out, stream, dma, &rt.prof)!
		th4 := C.qw4_now_us()
		gguf_hc_post(&drv, &kt, &rt.hc, rt.hc.h, rt.moe.out, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th4
		}
	}

	thead := C.qw4_now_us()
	gguf_hc_final(&drv, &kt, &rt.hc, &rt.ohc_norm, &rt.ohc_down, &rt.ohc_up, rt.hc.h,
		stream)!
	gguf_head(&drv, &kt, &rt.hc, &rt.out_w, stream)!
	if rt.prof.prof_on {
		drv.stream_sync(stream)!
		rt.prof.head += C.qw4_now_us() - thead
	}

	rt.pos++
	if temp <= f32(0) {
		kt.qwen4_argmax_f32(&drv, 1, 1, 1, 256, 1, 1, 0, stream, rt.hc.logits, rt.argmax,
			rt.vsize)!
		drv.memcpy_dtoh_async(rt.h_argmax, rt.argmax, 4, stream)!
		drv.stream_sync(stream)!
		return u32(unsafe { *&i32(rt.h_argmax) })
	}
	drv.memcpy_dtoh_async(rt.h_logits, rt.hc.logits, u64(rt.vsize) * 4, stream)!
	drv.stream_sync(stream)!
	return rt.sample(temp)
}

fn (mut rt GgufRuntime) profile_report(n int) {
	nf := if n > 0 { f64(n) } else { 1.0 }
	println('  hc=${f64(rt.prof.hc) / 1e3 / nf:.2f} gdn=${f64(rt.prof.gdn) / 1e3 / nf:.2f} qsa=${f64(rt.prof.qsa) / 1e3 / nf:.2f} ple=${f64(rt.prof.ple) / 1e3 / nf:.2f} moe_cpu=${f64(rt.prof.moe_cpu) / 1e3 / nf:.2f} moe_gpu=${f64(rt.prof.moe_gpu) / 1e3 / nf:.2f} head=${f64(rt.prof.head) / 1e3 / nf:.2f} ms/token')
}

fn gguf_vmswap_kb() int {
	txt := os.read_file('/proc/self/status') or { return -1 }
	for line in txt.split_into_lines() {
		if line.starts_with('VmSwap:') {
			parts := line.fields()
			if parts.len >= 2 {
				return parts[1].int()
			}
		}
	}
	return -1
}

fn gguf_parse_ids(s string) []int {
	mut ids := []int{}
	for p in s.split(',') {
		if p != '' {
			ids << p.int()
		}
	}
	return ids
}

// ------------------------------------------------------------------ logits CLI

pub fn cmd_gguf_logits(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-logits <model.gguf> <id,id,...> <out_dir> [engram| -] [ctx]')
		exit(2)
	}
	engram := if rest.len > 3 { rest[3] } else { '-' }
	ctx := if rest.len > 4 { rest[4].int() } else { 64 }
	run_gguf_logits(rest[0], gguf_parse_ids(rest[1]), rest[2], engram, ctx) or {
		eprintln('GGUF LOGITS FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_logits(path string, ids []int, out_dir string, engram string, ctx int) ! {
	if ids.len == 0 {
		return error('gguf-logits: empty ids')
	}
	println('GGUF LOGITS')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, 6, ctx)!
	stream := rt.stream
	vsize := rt.vsize
	h := drv.host_alloc(u64(vsize) * 4, 0)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for pass in 0 .. 2 {
		if pass == 1 {
			rt.reset()!
		}
		for step, tok in ids {
			tk := u32(tok)
			rt.forward_token(tk, f32(0))!
			drv.memcpy_dtoh_async(h, rt.hc.logits, u64(vsize) * 4, stream)!
			drv.stream_sync(stream)!
			tag := if pass == 0 { 'logits' } else { 'logits2' }
			_ = C.qw4_write_file('${out_dir}/${tag}_${step}.f32'.str, h, u64(vsize) * 4)
		}
	}
	drv.host_free(h)
	println('GGUF LOGITS PASS steps=${ids.len} vsize=${vsize}')
}

// ------------------------------------------------------------------ gen CLI

pub fn cmd_gguf_gen(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-gen <model.gguf> <id,id,...> <n> [engram| -] [ctx]')
		exit(2)
	}
	engram := if rest.len > 3 { rest[3] } else { '-' }
	ctx := if rest.len > 4 { rest[4].int() } else { 64 }
	run_gguf_gen(rest[0], gguf_parse_ids(rest[1]), rest[2].int(), engram, ctx) or {
		eprintln('GGUF GEN FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_gen(path string, ids []int, n int, engram string, ctx int) ! {
	println('GGUF GEN')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, 6, ctx)!
	mut last := u32(0)
	for id in ids {
		last = rt.forward_token(u32(id), f32(0))!
	}
	mut t0 := C.qw4_now_us()
	mut emitted := 0
	for _ in 0 .. n {
		last = rt.forward_token(last, f32(0))!
		println('TOK ${last}')
		C.qw4_flush_stdout()
		emitted++
	}
	dt := f64(C.qw4_now_us() - t0) / 1e6
	tps := f64(emitted) / if dt > 0 { dt } else { 1.0 }
	println('STAT tokens=${emitted} dt=${dt:.3f} tok_per_s=${tps:.2f}')
	println('DONE emitted=${emitted} pos=${rt.pos} stop=0 wall_s=${dt:.3f} vmswap_kb=${gguf_vmswap_kb()}')
}

pub fn cmd_gguf_profile(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-profile <model.gguf> <id,id,...> <n> [engram| -] [ctx]')
		exit(2)
	}
	engram := if rest.len > 3 { rest[3] } else { '-' }
	ctx := if rest.len > 4 { rest[4].int() } else { 64 }
	run_gguf_profile(rest[0], gguf_parse_ids(rest[1]), rest[2].int(), engram, ctx) or {
		eprintln('GGUF PROFILE FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_profile(path string, ids []int, n int, engram string, ctx int) ! {
	println('GGUF PROFILE')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, 6, ctx)!
	mut last := u32(0)
	for id in ids {
		last = rt.forward_token(u32(id), f32(0))!
	}
	rt.prof.prof_on = true
	mut t0 := C.qw4_now_us()
	for _ in 0 .. n {
		last = rt.forward_token(last, f32(0))!
		println('TOK ${last}')
	}
	dt := f64(C.qw4_now_us() - t0) / 1e6
	println('STAT tokens=${n} dt=${dt:.3f} tok_per_s=${f64(n) / if dt > 0 { dt } else { 1.0 }:.2f}')
	rt.profile_report(n)
	println('DONE pos=${rt.pos}')
}

// ------------------------------------------------------------------ bench CLI
//
// Isolated per-(type,n_in,n_out) GEMV bandwidth on the real GGUF weights: one
// representative tensor per signature, `iters` back-to-back launches on one
// stream, one sync. `ms/token` weights each signature by how many tensors share
// it, so the sum is the per-token GPU weight-read budget.

pub fn cmd_gguf_bench(rest []string) {
	if rest.len < 1 {
		println('usage: --gguf-bench <model.gguf> [iters]')
		exit(2)
	}
	iters := if rest.len > 1 { rest[1].int() } else { 40 }
	run_gguf_bench(rest[0], iters) or {
		eprintln('GGUF BENCH FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_bench(path string, iters int) ! {
	println('GGUF BENCH iters=${iters}')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!

	mut maxin := 32
	mut maxout := 1
	for t in m.tensors {
		if t.n_in > maxin {
			maxin = t.n_in
		}
		if t.n_out > maxout {
			maxout = t.n_out
		}
	}
	x := drv.mem_alloc(u64(maxin) * 4)!
	y := drv.mem_alloc(u64(maxout) * 4)!
	q8 := drv.mem_alloc(u64(maxin))!
	nb := u64(cdiv(maxin, 32))
	d8 := drv.mem_alloc(nb * 4)!
	s8 := drv.mem_alloc(nb * 4)!
	stream := drv.stream_create()!
	kt.qwen4_zero_f32(&drv, u32(cdiv(maxin, 256)), 1, 1, 256, 1, 1, 0, stream, x, i32(maxin))!
	kt.qwen4_quant_q8_1(&drv, u32(cdiv(maxin / 32, 256)), 1, 1, 256, 1, 1, 0, stream, x, q8,
		d8, s8, i32(maxin))!
	drv.stream_sync(stream)!

	mut group_of := map[string]int{}
	mut reps := []int{}
	mut counts := []int{}
	mut byts := []u64{}
	for i, t in m.tensors {
		if !t.gtype.is_gpu() {
			continue
		}
		key := '${t.gtype.id()}:${t.n_in}:${t.n_out}'
		if key in group_of {
			gi := group_of[key]
			counts[gi]++
			byts[gi] += t.nbytes
		} else {
			group_of[key] = reps.len
			reps << i
			counts << 1
			byts << t.nbytes
		}
	}

	println('  type      n_in    n_out   cnt     MiB    GB/s  ms/tok')
	mut tot_ms := f64(0)
	mut tot_mb := f64(0)
	for gi in 0 .. reps.len {
		t := m.tensors[reps[gi]]
		label := ggml_type_name(u32(t.gtype.id()))
		mut warm_ok := true
		for _ in 0 .. 2 {
			gguf_gemv(&drv, &kt, &t, x, q8, d8, s8, y, stream) or {
				println('  ${label} ${t.n_in}x${t.n_out} FAIL: ${err}')
				warm_ok = false
				break
			}
		}
		if !warm_ok {
			continue
		}
		drv.stream_sync(stream)!
		t0 := C.qw4_now_us()
		for _ in 0 .. iters {
			gguf_gemv(&drv, &kt, &t, x, q8, d8, s8, y, stream) or { break }
		}
		drv.stream_sync(stream)!
		dt_us := C.qw4_now_us() - t0
		mb := f64(byts[gi]) / 1048576.0
		gbs := if dt_us > 0 { f64(t.nbytes) * f64(iters) / (f64(dt_us) * 1e3) } else { f64(0) }
		gms := if gbs > 0 { f64(byts[gi]) / (gbs * 1e9) * 1e3 } else { f64(0) }
		tot_ms += gms
		tot_mb += mb
		println('  ${label:-8} ${t.n_in:>6} ${t.n_out:>7} ${counts[gi]:>5} ${mb:>7.1f} ${gbs:>6.1f} ${gms:>7.2f}')
	}
	tot_gbs := if tot_ms > 0 { tot_mb * 1048576.0 / (tot_ms * 1e6) } else { f64(0) }
	println('  TOTAL ${tot_mb:>7.1f} MiB  ${tot_ms:>7.2f} ms/token  (${tot_gbs:.1f} GB/s aggregate)')

	drv.mem_free(x)
	drv.mem_free(y)
	drv.mem_free(q8)
	drv.mem_free(d8)
	drv.mem_free(s8)
	m.free_host()
}

// ------------------------------------------------------------------ serve CLI

pub fn cmd_gguf_serve(rest []string) {
	model := if rest.len > 0 && rest[0] != '' { rest[0] } else { 'qwen4.gguf' }
	engram := if rest.len > 1 { rest[1] } else { '-' }
	threads := if rest.len > 2 { rest[2].int() } else { 6 }
	ctx := if rest.len > 3 { rest[3].int() } else { 4096 }
	mut drv := cuda_driver_open() or {
		println('CUDA init failed: ${err}')
		exit(1)
	}
	drv.load_module() or {
		println('module load failed: ${err}')
		exit(1)
	}
	mut kt := KernelTable{}
	kt.resolve(&drv) or {
		println('kernel resolve failed: ${err}')
		exit(1)
	}
	mut rt := gguf_runtime_open(mut drv, kt, model, engram, threads, ctx) or {
		println('runtime init failed: ${err}')
		exit(1)
	}
	println('READY engram=${rt.ple.has_engram} layers=${rt.layers.len} gdn=${rt.n_gdn} qsa=${rt.n_qsa}')
	C.qw4_flush_stdout()
	for {
		line := os.get_line()
		if line == '' {
			break
		}
		mut f := []string{}
		for p in line.trim_space().split(' ') {
			if p != '' {
				f << p
			}
		}
		if f.len == 0 {
			continue
		}
		match f[0].to_upper() {
			'QUIT', 'EXIT' {
				break
			}
			'RESET' {
				rt.reset() or {
					println('ERR reset: ${err}')
					continue
				}
				println('OK RESET pos=0')
			}
			'GEN' {
				if f.len < 5 {
					println('ERR GEN needs: GEN <n> <temp> <seed> <stop> <id...>')
					continue
				}
				mut ids := []u32{}
				for i in 5 .. f.len {
					for part in f[i].split(',') {
						if part != '' {
							ids << u32(part.int())
						}
					}
				}
				n := f[1].int()
				temp := f[2].f32()
				if f[3].u64() != 0 {
					rt.reseed(f[3].u64())
				}
				stop := f[4].int() != 0
				mut last := u32(0)
				for id in ids {
					last = rt.forward_token(id, f32(0)) or {
						println('ERR gen: ${err}')
						break
					}
				}
				mut emitted := 0
				mut stopped := false
				for _ in 0 .. n {
					last = rt.forward_token(last, temp) or {
						println('ERR gen: ${err}')
						break
					}
					if stop && (last == gen_eos_token || last == gen_im_end_token) {
						println('DONE emitted=${emitted} pos=${rt.pos} stop=${last} wall_s=0')
						stopped = true
						break
					}
					println('TOK ${last}')
					C.qw4_flush_stdout()
					emitted++
				}
				if !stopped {
					println('DONE emitted=${emitted} pos=${rt.pos} stop=0 wall_s=0')
				}
			}
			else {
				println('ERR unknown command: ${f[0]}')
			}
		}
		C.qw4_flush_stdout()
	}
}
