// gguf.v — dependency-free GGUF v3 reader for the zero-copy IQ3_XXS loader.
//
// Phase 1 scope: parse the header + metadata KVs + tensor table, validate the
// Qwen4 tensor map, expose zero-copy host pointers (token_embd + routed experts)
// and a streamed upload path for GPU tensors. Nothing here changes the existing
// `.q4e` path; this module is additive.
module main

fn C.qw4_mmap_file(fd int, off u64, len u64) voidptr
fn C.qw4_munmap_file(p voidptr, len u64) int
fn C.qw4_lseek_size(fd int) u64
fn C.qw4_bits_to_f32(bits u32) f32
fn C.qw4_bits_to_f64(bits u64) f64

// ggml_type ids (llama.cpp ggml.h)
const ggml_f32 = u32(0)
const ggml_f16 = u32(1)
const ggml_q4_0 = u32(2)
const ggml_q8_0 = u32(8)
const ggml_q4_k = u32(12)
const ggml_q5_k = u32(13)
const ggml_q6_k = u32(14)
const ggml_iq2_xxs = u32(16)
const ggml_iq2_xs = u32(17)
const ggml_iq3_xxs = u32(18)
const ggml_iq3_s = u32(21)
const ggml_iq2_s = u32(22)
const ggml_iq4_xs = u32(23)
const ggml_iq1_m = u32(29)
const ggml_bf16 = u32(30)

// GGUF metadata value types
const gguf_u8 = u32(0)
const gguf_i8 = u32(1)
const gguf_u16 = u32(2)
const gguf_i16 = u32(3)
const gguf_u32 = u32(4)
const gguf_i32 = u32(5)
const gguf_f32 = u32(6)
const gguf_bool = u32(7)
const gguf_string = u32(8)
const gguf_array = u32(9)
const gguf_u64 = u32(10)
const gguf_i64 = u32(11)
const gguf_f64 = u32(12)

pub struct GgufTensor {
pub mut:
	name       string
	dims       [4]u64
	n_dims     int
	gtype      u32
	rel_offset u64
	abs_offset u64
	nbytes     u64
}

pub struct GgufFile {
pub mut:
	path       string
	version    u32
	n_tensors  u64
	n_kv       u64
	alignment  u64 = 32
	header_end u64
	data_start u64
	file_size  u64
	arch       string
	rope_freq_base f64
	eos_token_id   i64
	block_count    i64
	ple_layer_multipliers []i64
	ple_head_offsets     []i64
	ple_head_vocab_sizes []i64
	tensors    []GgufTensor
	by_name    map[string]int
}

fn gguf_align_up(x u64, a u64) u64 {
	return (x + a - 1) & ~(a - 1)
}

// bytes per block / elements per block for every type we touch.
fn ggml_block_bytes(t u32) u64 {
	return match t {
		ggml_f32 { 4 }
		ggml_f16 { 2 }
		ggml_bf16 { 2 }
		ggml_q4_0 { 18 }
		ggml_q8_0 { 34 }
		ggml_q4_k { 144 }
		ggml_q5_k { 176 }
		ggml_q6_k { 210 }
		ggml_iq2_xxs { 66 }
		ggml_iq2_xs { 74 }
		ggml_iq3_xxs { 98 }
		ggml_iq3_s { 110 }
		ggml_iq2_s { 82 }
		ggml_iq4_xs { 136 }
		ggml_iq1_m { 56 }
		else { 0 }
	}
}

fn ggml_block_elems(t u32) u64 {
	return match t {
		ggml_f32, ggml_f16, ggml_bf16 { 1 }
		ggml_q4_0, ggml_q8_0 { 32 }
		else { 256 }
	}
}

fn ggml_nbytes(t u32, dims [4]u64, n_dims int) u64 {
	mut n := u64(1)
	for i in 0 .. n_dims {
		n *= dims[i]
	}
	be := ggml_block_elems(t)
	bb := ggml_block_bytes(t)
	if be == 0 || bb == 0 || n % be != 0 {
		return 0
	}
	return (n / be) * bb
}

// ------------------------------------------------------------------ reader

struct GgufReader {
mut:
	fd        int
	pos       u64
	base      u64
	buf       []u8
	file_size u64
}

const gguf_chunk = u64(1 << 20)

fn (mut r GgufReader) fill(min u64) ! {
	sz := if min > gguf_chunk { min } else { gguf_chunk }
	left := if r.file_size > r.pos { r.file_size - r.pos } else { u64(0) }
	n := if left < sz { left } else { sz }
	if n == 0 {
		r.base = r.pos
		r.buf = []u8{}
		return
	}
	mut b := []u8{len: int(n)}
	got := C.qw4_pread(r.fd, unsafe { voidptr(&b[0]) }, n, i64(r.pos))
	if got < 0 {
		return error('gguf pread failed at ${r.pos}')
	}
	r.base = r.pos
	r.buf = b[..int(got)]
}

fn (mut r GgufReader) ensure(n u64) ! {
	if r.pos + n <= r.base + u64(r.buf.len) {
		return
	}
	r.fill(n)!
	if r.pos + n > r.base + u64(r.buf.len) {
		return error('gguf: unexpected EOF at ${r.pos} (need ${n})')
	}
}

fn (mut r GgufReader) read(n u64) ![]u8 {
	r.ensure(n)!
	i := int(r.pos - r.base)
	out := unsafe { r.buf[i..i + int(n)] }
	r.pos += n
	return out
}

fn (mut r GgufReader) skip(n u64) {
	r.pos += n
}

fn (mut r GgufReader) u32() !u32 {
	b := r.read(4)!
	return u32(b[0]) | (u32(b[1]) << 8) | (u32(b[2]) << 16) | (u32(b[3]) << 24)
}

fn (mut r GgufReader) u64() !u64 {
	b := r.read(8)!
	mut v := u64(0)
	for i in 0 .. 8 {
		v |= u64(b[i]) << (8 * i)
	}
	return v
}

fn (mut r GgufReader) gstr() !string {
	n := r.u64()!
	b := r.read(n)!
	return b.bytestr()
}

// Read a scalar (numeric or bool) as f64; NaN if not numeric.
fn (mut r GgufReader) num(t u32) !f64 {
	match t {
		gguf_u8, gguf_bool {
			b := r.read(1)!
			return f64(b[0])
		}
		gguf_i8 {
			b := r.read(1)!
			return f64(i8(b[0]))
		}
		gguf_u16 {
			b := r.read(2)!
			return f64(u16(b[0]) | (u16(b[1]) << 8))
		}
		gguf_i16 {
			b := r.read(2)!
			return f64(i16(u16(b[0]) | (u16(b[1]) << 8)))
		}
		gguf_u32 {
			return f64(r.u32()!)
		}
		gguf_i32 {
			return f64(i32(r.u32()!))
		}
		gguf_u64 {
			return f64(r.u64()!)
		}
		gguf_i64 {
			return f64(i64(r.u64()!))
		}
		gguf_f32 {
			b := r.read(4)!
			bits := u32(b[0]) | (u32(b[1]) << 8) | (u32(b[2]) << 16) | (u32(b[3]) << 24)
			return f64(C.qw4_bits_to_f32(bits))
		}
		gguf_f64 {
			b := r.read(8)!
			mut bits := u64(0)
			for i in 0 .. 8 {
				bits |= u64(b[i]) << (8 * i)
			}
			return C.qw4_bits_to_f64(bits)
		}
		else {
			return error('gguf: unknown scalar type ${t}')
		}
	}
}

fn (mut r GgufReader) skip_numeric_array(et u32, cnt u64) ! {
	sz := match et {
		gguf_u8, gguf_i8, gguf_bool { u64(1) }
		gguf_u16, gguf_i16 { u64(2) }
		gguf_u32, gguf_i32, gguf_f32 { u64(4) }
		gguf_u64, gguf_i64, gguf_f64 { u64(8) }
		else { u64(0) }
	}
	if sz == 0 {
		return error('gguf: bad array elem type ${et}')
	}
	r.skip(sz * cnt)
}

fn (mut r GgufReader) read_i64_array(et u32, cnt u64) ![]i64 {
	mut out := []i64{len: int(cnt)}
	for i in 0 .. int(cnt) {
		out[i] = i64(r.num(et)!)
	}
	return out
}

fn gguf_parse_kv(mut r GgufReader, mut g GgufFile) ! {
	key := r.gstr()!
	vt := r.u32()!
	if vt == gguf_string {
		s := r.gstr()!
		if key == 'general.architecture' {
			g.arch = s
		}
		return
	}
	if vt == gguf_array {
		et := r.u32()!
		cnt := r.u64()!
		if et == gguf_string {
			// tokenizer token/merge lists etc.: walk lengths but do not read bodies.
			for _ in 0 .. cnt {
				l := r.u64()!
				r.skip(l)
			}
			return
		}
		match key {
			'qwen4exp.ple.layer_multipliers', 'qwen4exp.ple.head_offsets',
			'qwen4exp.ple.head_vocab_sizes' {
				arr := r.read_i64_array(et, cnt)!
				if key == 'qwen4exp.ple.layer_multipliers' {
					g.ple_layer_multipliers = arr
				} else if key == 'qwen4exp.ple.head_offsets' {
					g.ple_head_offsets = arr
				} else {
					g.ple_head_vocab_sizes = arr
				}
				return
			}
			else {
				r.skip_numeric_array(et, cnt)!
				return
			}
		}
	}
	// scalar
	v := r.num(vt)!
	match key {
		'general.alignment' { g.alignment = u64(v) }
		'qwen4exp.rope.freq_base' { g.rope_freq_base = v }
		'tokenizer.ggml.eos_token_id' { g.eos_token_id = i64(v) }
		'qwen4exp.block_count' { g.block_count = i64(v) }
		else {}
	}
}

pub fn gguf_open(path string) !GgufFile {
	fd := C.qw4_open_rdonly(path.str)
	if fd < 0 {
		return error('gguf: open(${path}) failed')
	}
	defer {
		C.close(fd)
	}
	fsz := C.qw4_lseek_size(fd)
	mut r := GgufReader{
		fd:        fd
		pos:       0
		base:      0
		file_size: fsz
	}
	magic := r.read(4)!
	if magic[0] != 0x47 || magic[1] != 0x47 || magic[2] != 0x55 || magic[3] != 0x46 {
		return error('gguf: bad magic in ${path}')
	}
	ver := r.u32()!
	if ver != 3 {
		return error('gguf: unsupported version ${ver} (need 3)')
	}
	nt := r.u64()!
	nkv := r.u64()!
	mut g := GgufFile{
		path:      path
		version:   ver
		n_tensors: nt
		n_kv:      nkv
		file_size: fsz
		alignment: 32
	}
	for _ in 0 .. nkv {
		gguf_parse_kv(mut r, mut g)!
	}
	for _ in 0 .. nt {
		nm := r.gstr()!
		nd := r.u32()!
		mut dims := [4]u64{}
		for d in 0 .. int(nd) {
			dims[d] = r.u64()!
		}
		gt := r.u32()!
		rel := r.u64()!
		g.tensors << GgufTensor{
			name:       nm
			dims:       dims
			n_dims:     int(nd)
			gtype:      gt
			rel_offset: rel
		}
	}
	// header_end is the end of the *tensor-info table*, not the end of the KV
	// section; the data section is padding-aligned after it.
	g.header_end = r.pos
	g.data_start = gguf_align_up(g.header_end, g.alignment)
	for i in 0 .. g.tensors.len {
		unsafe {
			mut t := &g.tensors[i]
			t.abs_offset = g.data_start + t.rel_offset
			t.nbytes = ggml_nbytes(t.gtype, t.dims, t.n_dims)
			g.by_name[t.name] = i
		}
	}
	return g
}

pub fn (g &GgufFile) find(name string) int {
	return g.by_name[name] or { -1 }
}

// Qwen4 architecture validation (layers 0..39 + globals; blk.40 MTP ignored).
pub fn gguf_validate_qwen4(g &GgufFile) ! {
	if !g.arch.starts_with('qwen4') {
		return error('gguf: architecture "${g.arch}" is not qwen4*')
	}
	if g.block_count < 41 {
		return error('gguf: block_count ${g.block_count} < 41')
	}
	gguf_check_ple(g)!
	// global tensors
	gguf_expect2(g, 'output.weight', 2048, 248320)!
	gguf_expect2(g, 'token_embd.weight', 2048, 248320)!
	gguf_expect2(g, 'output_hc_down.weight', 8192, 256)!
	gguf_expect2(g, 'output_hc_up.weight', 256, 8192)!
	if g.find('output_hc_norm.weight') < 0 {
		return error('gguf: missing output_hc_norm.weight')
	}
	for l in 0 .. 40 {
		p := 'blk.${l}.'
		is_qsa := (l % 4) == 3
		if is_qsa {
			gguf_expect(g, p + 'attn_q.weight', [u64(2048), u64(8192)])!
			gguf_expect(g, p + 'attn_k.weight', [u64(2048), u64(512)])!
			gguf_expect(g, p + 'attn_v.weight', [u64(2048), u64(512)])!
			gguf_expect(g, p + 'attn_output.weight', [u64(4096), u64(2048)])!
			gguf_expect(g, p + 'attn_q_norm.weight', [u64(256)])!
			gguf_expect(g, p + 'attn_k_norm.weight', [u64(256)])!
			gguf_expect(g, p + 'indexer.q_proj.weight', [u64(2048), u64(512)])!
			gguf_expect(g, p + 'indexer.k_proj.weight', [u64(2048), u64(128)])!
			gguf_expect(g, p + 'indexer.q_norm.weight', [u64(128)])!
			gguf_expect(g, p + 'indexer.k_norm.weight', [u64(128)])!
		} else {
			gguf_expect(g, p + 'attn_qkv_gate.weight', [u64(2048), u64(12288)])!
			gguf_expect(g, p + 'ssm_out.weight', [u64(4096), u64(2048)])!
			gguf_expect(g, p + 'ssm_conv1d.weight', [u64(4), u64(8192)])!
			gguf_expect(g, p + 'ssm_beta_alpha.weight', [u64(2048), u64(64)])!
			gguf_expect(g, p + 'ssm_a', [u64(32)])!
			gguf_expect(g, p + 'ssm_dt.bias', [u64(32)])!
			gguf_expect(g, p + 'ssm_norm.weight', [u64(128)])!
		}
		gguf_expect(g, p + 'ffn_gate_exps.weight', [u64(2048), u64(512), u64(256)])!
		gguf_expect(g, p + 'ffn_up_exps.weight', [u64(2048), u64(512), u64(256)])!
		gguf_expect(g, p + 'ffn_down_exps.weight', [u64(512), u64(2048), u64(256)])!
		gguf_expect(g, p + 'ffn_gate_shexp.weight', [u64(2048), u64(512)])!
		gguf_expect(g, p + 'ffn_up_shexp.weight', [u64(2048), u64(512)])!
		gguf_expect(g, p + 'ffn_down_shexp.weight', [u64(512), u64(2048)])!
		gguf_expect(g, p + 'ffn_gate_inp.weight', [u64(2048), u64(256)])!
		gguf_expect(g, p + 'ffn_gate_inp_shexp.weight', [u64(2048)])!
		gguf_expect(g, p + 'hc_attn_norm.weight', [u64(8192)])!
		gguf_expect(g, p + 'hc_attn_down_inject.weight', [u64(8192), u64(260)])!
		gguf_expect(g, p + 'hc_attn_up.weight', [u64(256), u64(8192)])!
		gguf_expect(g, p + 'hc_ffn_norm.weight', [u64(8192)])!
		gguf_expect(g, p + 'hc_ffn_down_inject.weight', [u64(8192), u64(260)])!
		gguf_expect(g, p + 'hc_ffn_up.weight', [u64(256), u64(8192)])!
		if l == 1 {
			gguf_expect(g, p + 'ple_key.weight', [u64(2048), u64(8192)])!
			gguf_expect(g, p + 'ple_value.weight', [u64(2048), u64(2048)])!
			gguf_expect(g, p + 'ple_conv1d.weight', [u64(4), u64(8192)])!
			gguf_expect(g, p + 'ple_norm_key.weight', [u64(8192)])!
			gguf_expect(g, p + 'ple_norm_query.weight', [u64(8192)])!
			gguf_expect(g, p + 'ple_norm_conv.weight', [u64(8192)])!
		}
	}
}

fn gguf_expect2(g &GgufFile, name string, d0 u64, d1 u64) ! {
	gguf_expect(g, name, [d0, d1])!
}

// True when the GGUF carries the PLE hash constants and they agree with the
// engine's compiled-in tables (`src/consts.v`). Absent arrays count as a match
// (the main model GGUF has them; a bare ngram file does not).
pub fn gguf_ple_matches(g &GgufFile) bool {
	if g.ple_layer_multipliers.len != ple_layer_multipliers.len
		|| g.ple_head_offsets.len != ngram_head_offsets.len
		|| g.ple_head_vocab_sizes.len != ngram_head_vocab_sizes.len {
		return false
	}
	return i64_arr_eq(g.ple_layer_multipliers, ple_layer_multipliers)
		&& i64_arr_eq(g.ple_head_offsets, ngram_head_offsets)
		&& i64_arr_eq(g.ple_head_vocab_sizes, ngram_head_vocab_sizes)
}

fn gguf_check_ple(g &GgufFile) ! {
	if g.ple_layer_multipliers.len == 0 && g.ple_head_offsets.len == 0
		&& g.ple_head_vocab_sizes.len == 0 {
		return
	}
	if !gguf_ple_matches(g) {
		return error('gguf: PLE hash constants disagree with src/consts.v')
	}
}

fn i64_arr_eq(a []i64, b []i64) bool {
	if a.len != b.len {
		return false
	}
	for i in 0 .. a.len {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn gguf_expect(g &GgufFile, name string, dims []u64) ! {
	idx := g.find(name)
	if idx < 0 {
		return error('gguf: missing tensor ${name}')
	}
	t := g.tensors[idx]
	if t.n_dims != dims.len {
		return error('gguf: ${name} has ${t.n_dims} dims, expected ${dims.len}')
	}
	for i in 0 .. dims.len {
		if t.dims[i] != dims[i] {
			return error('gguf: ${name} dim ${i} = ${t.dims[i]}, expected ${dims[i]}')
		}
	}
}

// ------------------------------------------------------------------ access

// Zero-copy read-only pointer to a host tensor (page-aligned mapping covering
// the tensor). Caller stores the mmap length to unmap later.
pub struct GgufTensorMap {
pub mut:
	ptr     voidptr // tensor start (raw + head)
	raw     voidptr // raw mmap base (for munmap)
	len     u64     // tensor byte length
	map_off u64
	map_len u64
}

pub fn gguf_mmap_tensor(path string, t &GgufTensor) !GgufTensorMap {
	fd := C.qw4_open_rdonly(path.str)
	if fd < 0 {
		return error('gguf: open(${path}) failed for mmap')
	}
	page := u64(4096)
	map_off := t.abs_offset & ~(page - 1)
	head := t.abs_offset - map_off
	map_len := gguf_align_up(head + t.nbytes, page)
	p := C.qw4_mmap_file(fd, map_off, map_len)
	C.close(fd)
	if p == voidptr(0) {
		return error('gguf: mmap(${t.name}) failed')
	}
	return GgufTensorMap{
		ptr:     unsafe { voidptr(u64(p) + head) }
		raw:     p
		len:     t.nbytes
		map_off: map_off
		map_len: map_len
	}
}

pub fn (m &GgufTensorMap) munmap() {
	if m.raw != voidptr(0) {
		C.qw4_munmap_file(m.raw, m.map_len)
	}
}

// Stream a GPU tensor to device memory in chunks through a pinned staging buffer,
// dropping each chunk from the page cache so Linux never double-caches the file.
pub fn gguf_stream_to_device(drv &CudaDriver, path string, t &GgufTensor, dst u64, stg voidptr, stg_bytes u64) ! {
	fd := C.qw4_open_rdonly(path.str)
	if fd < 0 {
		return error('gguf: open(${path}) failed for stream')
	}
	defer {
		C.close(fd)
	}
	chunk := if stg_bytes < t.nbytes { stg_bytes } else { t.nbytes }
	mut off := u64(0)
	for off < t.nbytes {
		c := if t.nbytes - off < chunk { t.nbytes - off } else { chunk }
		got := C.qw4_pread(fd, stg, c, i64(t.abs_offset + off))
		if u64(got) != c {
			return error('gguf: pread ${t.name} +${off}: ${got}/${c}')
		}
		drv.memcpy_htod(dst + off, stg, c)!
		C.qw4_fadvise_dontneed(fd, t.abs_offset + off, c)
		off += c
	}
}

// ------------------------------------------------------------------- CLI

pub fn cmd_gguf_check(rest []string) {
	if rest.len < 1 {
		println('usage: --gguf-check <file.gguf> [--validate]')
		exit(2)
	}
	g := gguf_open(rest[0]) or {
		println('gguf-check: ${err}')
		exit(1)
	}
	mut counts := map[u32]int{}
	mut tot := u64(0)
	mut cpu_experts := u64(0)
	for t in g.tensors {
		counts[t.gtype]++
		tot += t.nbytes
		if t.name.contains('_exps.') {
			cpu_experts += t.nbytes
		}
	}
	println('gguf-check: v${g.version} tensors=${g.n_tensors} kv=${g.n_kv} align=${g.alignment} header_end=${g.header_end} data_start=${g.data_start} file_size=${g.file_size}')
	println('gguf-check: arch=${g.arch} rope_freq_base=${g.rope_freq_base} eos=${g.eos_token_id} block_count=${g.block_count}')
	println('gguf-check: tensor_data=${tot} bytes (${f64(tot) / (1024.0 * 1024.0):.1f} MiB), routed_exps=${cpu_experts} bytes')
	mut types := counts.keys()
	types.sort()
	mut parts := []string{}
	for t in types {
		parts << '${ggml_type_name(t)}:${counts[t]}'
	}
	println('gguf-check: types ' + parts.join(' '))
	if g.ple_layer_multipliers.len > 0 || g.ple_head_offsets.len > 0 || g.ple_head_vocab_sizes.len > 0 {
		println('gguf-check: ple layers=${g.ple_layer_multipliers.len} offsets=${g.ple_head_offsets.len} sizes=${g.ple_head_vocab_sizes.len} consts_match=${gguf_ple_matches(g)}')
	}
	if rest.len > 1 && rest[1] == '--validate' {
		gguf_validate_qwen4(g) or {
			println('gguf-validate: FAIL ${err}')
			exit(1)
		}
		println('gguf-validate: OK')
	}
}

pub fn ggml_type_name(t u32) string {
	return match t {
		ggml_f32 { 'F32' }
		ggml_f16 { 'F16' }
		ggml_bf16 { 'BF16' }
		ggml_q4_0 { 'Q4_0' }
		ggml_q8_0 { 'Q8_0' }
		ggml_q4_k { 'Q4_K' }
		ggml_q5_k { 'Q5_K' }
		ggml_q6_k { 'Q6_K' }
		ggml_iq2_xxs { 'IQ2_XXS' }
		ggml_iq2_xs { 'IQ2_XS' }
		ggml_iq3_xxs { 'IQ3_XXS' }
		ggml_iq3_s { 'IQ3_S' }
		ggml_iq2_s { 'IQ2_S' }
		ggml_iq4_xs { 'IQ4_XS' }
		ggml_iq1_m { 'IQ1_M' }
		else { 'T${t}' }
	}
}
