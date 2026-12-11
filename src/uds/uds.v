// UDS control-plane bridge for the bare-metal engine.
//
// The gateway (`Bun.connect`) is the client; this module owns the listening
// socket. The decode loop only calls `send_token` with a token ID, which pushes
// a small struct into a bounded channel. A dedicated writer thread detokenizes
// the ID, buffers incomplete UTF-8, formats NDJSON and writes the socket, so
// the CUDA/decode thread never blocks on I/O or JSON.
//
// Wire contract: ../../harness/docs/PROTOCOL.md (op/meta/tok/done/err).
module uds

import json2
import net.unix
import os
import strings
import sync
import sync.stdatomic
import time

pub const im_end_id = u32(248046)
pub const eos_id = u32(248044)
pub const think_open_id = u32(248068)
pub const think_close_id = u32(248069)

pub struct Meta {
pub:
	model_id       string
	quant          string
	max_ctx        int
	engine_version string
	think_open     string
	think_close    string
}

pub struct GenerateRequest {
pub:
	req_id            string
	prompt            string
	prompt_ids        []u32
	snapshot_at       int
	temperature       f32
	top_p             f32
	top_k             int
	max_tokens        int
	preserve_thinking bool
}

pub struct Config {
pub:
	socket_path      string
	tokenizer_path   string
	meta             Meta
	channel_capacity int = 2048
}

enum FrameKind {
	meta
	token
	done
	err
}

struct Frame {
	kind            FrameKind
	req_id          string
	id              u32
	is_prefill_done bool
	kv_used         int
	kv_hit_pct      int
	reason          string
	code            string
	message         string
	tokens          int
	prompt_tokens   int
	elapsed_ms      int
}

@[heap]
pub struct Detokenizer {
mut:
	data    []u8
	offsets []u64
	lens    []u32
	flags   []u8
	decoder [512]u8
	size    int
}

@[heap]
pub struct Utf8Buffer {
mut:
	pending []u8
}

pub struct Server {
pub:
	meta Meta
mut:
	listener   &unix.StreamListener
	conn       ?&unix.StreamConn
	conn_mu    sync.Mutex
	conn_seq   u64
	out_ch     chan Frame
	req_ch     chan GenerateRequest
	cancel     stdatomic.AtomicVal[bool]
	disconnect stdatomic.AtomicVal[bool]
	overflow   stdatomic.AtomicVal[bool]
	stopped    stdatomic.AtomicVal[bool]
	active_id  string
	active_mu  sync.Mutex
	detok      Detokenizer
	utf8       Utf8Buffer
	pending_hit int
}

struct WireFrame {
	op                string
	req_id            string
	prompt            string
	prompt_ids        []u32
	snapshot_at       int
	temperature       f32
	top_p             f32
	top_k             int
	max_tokens        int
	stop              []string
	preserve_thinking bool
	protocol          int
}

pub fn new_server(config Config) !&Server {
	mut detok := Detokenizer{}
	if config.tokenizer_path != '' {
		detok = Detokenizer.load(config.tokenizer_path)!
	}
	mut listener := unix.listen_stream(config.socket_path)!
	listener.set_accept_timeout(1 * time.second)
	mut s := &Server{
		meta:       config.meta
		listener:   listener
		out_ch:     chan Frame{cap: config.channel_capacity}
		req_ch:     chan GenerateRequest{cap: 1}
		detok:      detok
		cancel:     stdatomic.AtomicVal[bool]{}
		disconnect: stdatomic.AtomicVal[bool]{}
		overflow:   stdatomic.AtomicVal[bool]{}
		stopped:    stdatomic.AtomicVal[bool]{}
		utf8:       Utf8Buffer{}
		pending_hit: -1
	}
	spawn writer_loop(mut s)
	spawn accept_loop(mut s)
	return s
}

pub fn (mut s Server) stop() {
	s.stopped.store(true)
	s.cancel.store(true)
	s.listener.close() or {}
	s.conn_mu.lock()
	if mut c := s.conn {
		c.close() or {}
		s.conn = none
	}
	s.conn_mu.unlock()
}

/// True once the client cancels, disconnects, or the writer cannot keep up.
pub fn (mut s Server) cancelled() bool {
	return s.cancel.load() || s.disconnect.load() || s.overflow.load()
}

/// Blocks until the next request. Returns none when the server is stopping.
pub fn (mut s Server) next_request() ?GenerateRequest {
	for {
		if s.stopped.load() {
			return none
		}
		mut req := GenerateRequest{}
		if s.req_ch.try_pop(mut req) == .success {
			s.active_mu.lock()
			s.active_id = req.req_id
			s.cancel.store(false)
			s.active_mu.unlock()
			return req
		}
		time.sleep(1 * time.millisecond)
	}
}

/// Non-blocking token emission from the decode loop. Never does I/O.
/// `kv_hit_pct` is sent on the first frame of a request; -1 omits it.
pub fn (mut s Server) send_token(req_id string, id u32, is_prefill_done bool, kv_used int, kv_hit_pct int) {
	frame := Frame{
		kind:            .token
		req_id:          req_id
		id:              id
		is_prefill_done: is_prefill_done
		kv_used:         kv_used
		kv_hit_pct:      kv_hit_pct
	}
	if s.out_ch.try_push(frame) != .success {
		s.overflow.store(true)
	}
}

pub fn (mut s Server) send_done(req_id string, reason string, tokens int, prompt_tokens int, elapsed_ms int) {
	s.out_ch <- Frame{
		kind:          .done
		req_id:        req_id
		reason:        reason
		tokens:        tokens
		prompt_tokens: prompt_tokens
		elapsed_ms:    elapsed_ms
	}
}

pub fn (mut s Server) send_error(req_id string, code string, message string) {
	s.out_ch <- Frame{
		kind:    .err
		req_id:  req_id
		code:    code
		message: message
	}
}

// ------------------------------------------------------------------ threads

fn accept_loop(mut s Server) {
	for {
		if s.stopped.load() {
			break
		}
		mut conn := s.listener.accept() or {
			if s.stopped.load() {
				break
			}
			continue
		}
		s.conn_mu.lock()
		if old := s.conn {
			old.close() or {}
		}
		s.conn = conn
		s.conn_seq++
		seq := s.conn_seq
		s.conn_mu.unlock()
		s.disconnect.store(false)
		s.cancel.store(false)
		s.overflow.store(false)
		s.out_ch <- Frame{kind: .meta}
		spawn reader_loop(mut s, mut conn, seq)
	}
}

fn reader_loop(mut s Server, mut conn &unix.StreamConn, seq u64) {
	mut c := conn
	mut rx := ''
	mut buf := []u8{len: 8192}
	for {
		if s.stopped.load() {
			break
		}
		n := c.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		rx += buf[..n].bytestr()
		for {
			idx := rx.index_u8(`\n`)
			if idx < 0 {
				break
			}
			line := rx[..idx]
			rx = rx[idx + 1..]
			s.handle_line(line)
		}
		if rx.len > 8 * 1024 * 1024 {
			s.send_error('', 'invalid_request', 'frame exceeds 8 MiB')
			break
		}
	}
	s.conn_mu.lock()
	if s.conn_seq == seq && !s.stopped.load() {
		s.disconnect.store(true)
		s.cancel.store(true)
	}
	s.conn_mu.unlock()
}

fn (mut s Server) handle_line(line string) {
	trimmed := line.trim_space()
	if trimmed == '' {
		return
	}
	wf := json2.decode[WireFrame](trimmed) or {
		s.send_error('', 'invalid_request', 'invalid NDJSON: ${err.msg()}')
		return
	}
	match wf.op {
		'generate' {
			if wf.req_id == '' {
				s.send_error('', 'invalid_request', 'generate requires req_id')
				return
			}
			if wf.prompt_ids.len == 0 {
				s.send_error(wf.req_id, 'unsupported',
					'prompt_ids required: start the gateway with QWEN4_TOKENIZER')
				return
			}
			if wf.max_tokens <= 0 {
				s.send_error(wf.req_id, 'invalid_request', 'max_tokens must be > 0')
				return
			}
			req := GenerateRequest{
				req_id:            wf.req_id
				prompt:            wf.prompt
				prompt_ids:        wf.prompt_ids
				snapshot_at:       wf.snapshot_at
				temperature:       wf.temperature
				top_p:             wf.top_p
				top_k:             wf.top_k
				max_tokens:        wf.max_tokens
				preserve_thinking: wf.preserve_thinking
			}
			if s.req_ch.try_push(req) != .success {
				s.send_error(wf.req_id, 'busy', 'engine is busy with another request')
			}
		}
		'cancel' {
			s.active_mu.lock()
			if s.active_id == wf.req_id {
				s.cancel.store(true)
			}
			s.active_mu.unlock()
		}
		else {
			s.send_error(wf.req_id, 'invalid_request', 'unknown op ${wf.op}')
		}
	}
}

fn writer_loop(mut s Server) {
	mut last_req := ''
	for {
		mut frame := Frame{}
		if s.out_ch.try_pop(mut frame) == .success {
			if frame.req_id != '' && frame.req_id != last_req {
				s.utf8.reset()
				s.pending_hit = -1
				last_req = frame.req_id
			}
			s.write_frame(frame)
			continue
		}
		if s.stopped.load() {
			break
		}
		time.sleep(1 * time.millisecond)
	}
}

fn (mut s Server) write_frame(f Frame) {
	line := match f.kind {
		.meta {
			'{"op":"meta","model_id":"${json_escape(s.meta.model_id)}","quant":"${json_escape(s.meta.quant)}","max_ctx":${s.meta.max_ctx},"engine_version":"${json_escape(s.meta.engine_version)}","think_open":"${json_escape(s.meta.think_open)}","think_close":"${json_escape(s.meta.think_close)}"}\n'
		}
		.token {
			if f.kv_hit_pct >= 0 {
				s.pending_hit = f.kv_hit_pct
			}
			if f.id == eos_id || f.id == im_end_id {
				''
			} else {
				bytes := s.detok.decode_id(f.id)
				text := s.utf8.feed(bytes)
				if text.len == 0 {
					''
				} else {
					hit := s.pending_hit
					s.pending_hit = -1
					if hit >= 0 {
						'{"op":"tok","req_id":"${json_escape(f.req_id)}","text":"${json_escape(text.bytestr())}","is_prefill_done":${f.is_prefill_done},"kv_used":${f.kv_used},"kv_hit_pct":${hit}}\n'
					} else {
						'{"op":"tok","req_id":"${json_escape(f.req_id)}","text":"${json_escape(text.bytestr())}","is_prefill_done":${f.is_prefill_done},"kv_used":${f.kv_used}}\n'
					}
				}
			}
		}
		.done {
			'{"op":"done","req_id":"${json_escape(f.req_id)}","reason":"${json_escape(f.reason)}","tokens":${f.tokens},"prompt_tokens":${f.prompt_tokens},"elapsed_ms":${f.elapsed_ms}}\n'
		}
		.err {
			'{"op":"err","req_id":"${json_escape(f.req_id)}","code":"${json_escape(f.code)}","message":"${json_escape(f.message)}","fatal":true}\n'
		}
	}
	if line != '' {
		s.write_line(line)
	}
}

fn (mut s Server) write_line(line string) {
	s.conn_mu.lock()
	defer {
		s.conn_mu.unlock()
	}
	if mut c := s.conn {
		c.write_string(line) or {
			s.disconnect.store(true)
			c.close() or {}
			s.conn = none
		}
	}
}

// -------------------------------------------------------------- detokenizer

pub fn Detokenizer.load(path string) !Detokenizer {
	raw := os.read_bytes(path)!
	if raw.len < 20 {
		return error('tokenizer.bin too short: ${raw.len} bytes')
	}
	if raw[0..8].bytestr() != 'QWEN4TK1' {
		return error('bad tokenizer.bin magic')
	}
	version := read_u32(raw, 8)
	if version != 1 {
		return error('unsupported tokenizer.bin version ${version}')
	}
	count := int(read_u32(raw, 12))

	// First pass: find the maximum id so the id->offset table can be dense.
	mut pos := 20
	mut max_id := -1
	for _ in 0 .. count {
		id := int(read_u32(raw, pos))
		pos += 4
		flags := read_u32(raw, pos)
		pos += 4
		length := int(read_u32(raw, pos))
		pos += 4
		_ = flags
		if pos + length > raw.len {
			return error('truncated tokenizer.bin entry at byte ${pos}')
		}
		if id > max_id {
			max_id = id
		}
		pos += length
	}
	if pos != raw.len {
		return error('tokenizer.bin has ${raw.len - pos} trailing bytes')
	}

	mut d := Detokenizer{
		decoder: build_decoder()
		size:    max_id + 1
		offsets: []u64{len: max_id + 1}
		lens:    []u32{len: max_id + 1}
		flags:   []u8{len: max_id + 1}
	}
	mut payload := []u8{cap: raw.len}
	pos = 20
	for _ in 0 .. count {
		id := int(read_u32(raw, pos))
		pos += 4
		flags := u8(read_u32(raw, pos))
		pos += 4
		length := int(read_u32(raw, pos))
		pos += 4
		if id >= 0 && id < d.size {
			d.offsets[id] = u64(payload.len)
			d.lens[id] = u32(length)
			d.flags[id] = flags
		}
		payload << raw[pos..pos + length]
		pos += length
	}
	d.data = payload
	return d
}

/// Decode one token id. Ordinary tokens are byte-level Unicode; added tokens
/// are literal UTF-8 bytes.
pub fn (d &Detokenizer) decode_id(id u32) []u8 {
	idx := int(id)
	if idx < 0 || idx >= d.size || d.lens[idx] == 0 {
		return []u8{}
	}
	off := int(d.offsets[idx])
	length := int(d.lens[idx])
	payload := d.data[off..off + length]
	if (d.flags[idx] & 1) != 0 {
		return payload.clone()
	}
	mut out := []u8{cap: length}
	for ch in payload.bytestr().runes() {
		cp := int(ch)
		if cp >= 0 && cp < 512 && d.decoder[cp] != 0xff {
			out << d.decoder[cp]
		} else {
			out << ch.str().bytes()
		}
	}
	return out
}

pub fn (mut b Utf8Buffer) reset() {
	b.pending = []u8{}
}

/// Emit only complete UTF-8 sequences; hold the <=3-byte tail until next time.
pub fn (mut b Utf8Buffer) feed(bytes []u8) []u8 {
	if bytes.len == 0 {
		return []u8{}
	}
	b.pending << bytes
	if b.pending.len > 8 {
		// Invalid or absurd sequence: never buffer without bound.
		out := b.pending.clone()
		b.pending = []u8{}
		return out
	}
	n := complete_utf8_prefix(b.pending)
	if n <= 0 {
		return []u8{}
	}
	out := b.pending[..n].clone()
	b.pending = b.pending[n..].clone()
	return out
}

fn complete_utf8_prefix(b []u8) int {
	mut i := 0
	for i < b.len {
		c := b[i]
		need := if c < 0x80 {
			1
		} else if (c & 0xe0) == 0xc0 {
			2
		} else if (c & 0xf0) == 0xe0 {
			3
		} else if (c & 0xf8) == 0xf0 {
			4
		} else {
			1
		}
		if i + need > b.len {
			return i
		}
		i += need
	}
	return i
}

fn build_decoder() [512]u8 {
	mut table := [512]u8{init: 0xff}
	mut extra := u32(0)
	for b in 0 .. 256 {
		printable := (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac)
			|| (b >= 0xae && b <= 0xff)
		mut cp := u32(0)
		if printable {
			cp = u32(b)
		} else {
			cp = 256 + extra
			extra++
		}
		table[int(cp)] = u8(b)
	}
	return table
}

@[inline]
fn read_u32(b []u8, off int) u32 {
	return u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24)
}

const hex_chars = '0123456789abcdef'

fn json_escape(s string) string {
	mut out := strings.new_builder(s.len + 8)
	for ch in s.runes() {
		match ch {
			`"` {
				out.write_string('\\"')
			}
			`\\` {
				out.write_string('\\\\')
			}
			`\n` {
				out.write_string('\\n')
			}
			`\r` {
				out.write_string('\\r')
			}
			`\t` {
				out.write_string('\\t')
			}
			else {
				if u32(ch) < 0x20 {
					out.write_string('\\u00')
					out.write_string(hex_chars[int((u8(ch) >> 4) & 0xf)].str())
					out.write_string(hex_chars[int(u8(ch) & 0xf)].str())
				} else {
					out.write_rune(ch)
				}
			}
		}
	}
	return out.str()
}
