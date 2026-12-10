// gguf_model.v — GgufModel: the (d_ptr, n_in, n_out, gtype) dispatch table and
// the Arena-v2 streaming loader for the zero-copy IQ3_XXS path.
//
// This is additive: it never touches the `.q4e` arena.v/model.v hot paths or the
// 24-symbol libcuda surface. GPU tensors are streamed into one slab with
// POSIX_FADV_DONTNEED per chunk; host tensors (token_embd BF16, the routed
// `_exps.`) are mmap'd read-only; `blk.40.*` (MTP) is skipped.
module main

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
		.f32, .bf16, .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs { true }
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
		gguf_stream_to_device(drv, path, &t, d, stg, u64(4) * 1024 * 1024)!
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
	for i in routed_idx {
		tt := g.tensors[i]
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
		skipped_mtp: skipped_mtp
		type_counts: counts
		gpu_bytes:   weight_bytes
	}
}

// Dispatch one GGUF GEMV: y[n_out] = W[n_out, n_in] . act. Quantized inputs use
// Q8_1 (x_q8 int8, d8 scale, s8 = d8*sum) ; F32/BF16 use x_f32 directly.
pub fn gguf_gemv(drv &CudaDriver, kt &KernelTable, t &GpuTensor, x_f32 u64,
	x_q8 u64, d8 u64, s8 u64, y u64, stream voidptr) ! {
	rows := if t.gtype == .q6_k { 56 } else { 32 }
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
