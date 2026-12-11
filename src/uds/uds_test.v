module uds

import net.unix
import os
import time

const test_socket = '/tmp/qwen4-uds-test.sock'
const test_tokenizer = '/tmp/qwen4-uds-test.bin'

fn u32_bytes(value u32) []u8 {
	return [u8(value & 0xff), u8((value >> 8) & 0xff), u8((value >> 16) & 0xff), u8((value >> 24) & 0xff)]
}

fn entry_bytes(id u32, flags u32, payload []u8) []u8 {
	mut out := u32_bytes(id)
	out << u32_bytes(flags)
	out << u32_bytes(u32(payload.len))
	out << payload
	return out
}

fn write_test_tokenizer() ! {
	mut blob := 'QWEN4TK1'.bytes()
	blob << u32_bytes(1) // version
	blob << u32_bytes(5) // entry count
	blob << u32_bytes(0) // reserved
	// Ordinary byte-level token "H" -> 0x48.
	blob << entry_bytes(10, 0, 'H'.bytes())
	// Ordinary byte-level token for space: U+0120 maps back to 0x20.
	blob << entry_bytes(11, 0, [u8(0xc4), 0xa0])
	// Added tokens: split the UTF-8 encoding of U+4E16 (E4 B8 96) across two.
	blob << entry_bytes(100, 1, [u8(0xe4), u8(0xb8)])
	blob << entry_bytes(101, 1, [u8(0x96)])
	blob << entry_bytes(102, 1, 'hi'.bytes())
	os.write_bytes(test_tokenizer, blob)!
}

fn read_line(mut c unix.StreamConn) string {
	mut out := ''
	mut byte := []u8{len: 1}
	for {
		n := c.read(mut byte) or { return out }
		if n <= 0 {
			return out
		}
		out += byte[..n].bytestr()
		if out.contains('\n') {
			return out
		}
	}
	return out
}

fn test_utf8_buffer_joins_split_sequences() {
	mut b := Utf8Buffer{}
	first := b.feed([u8(0xe4), u8(0xb8)])
	assert first.len == 0
	second := b.feed([u8(0x96)])
	assert second.bytestr() == '世'
	third := b.feed('ok'.bytes())
	assert third.bytestr() == 'ok'
}

fn test_detokenizer_reads_binary_vocab() ! {
	write_test_tokenizer()!
	d := Detokenizer.load(test_tokenizer)!
	assert d.decode_id(10).bytestr() == 'H'
	assert d.decode_id(11).bytestr() == ' '
	assert d.decode_id(100) == [u8(0xe4), u8(0xb8)]
	assert d.decode_id(101) == [u8(0x96)]
	assert d.decode_id(102).bytestr() == 'hi'
	os.rm(test_tokenizer) or {}
}

fn test_real_tokenizer_if_present() ! {
	mut path := 'build/tokenizer.bin'
	if !os.exists(path) {
		path = '../build/tokenizer.bin'
		if !os.exists(path) {
			return
		}
	}
	d := Detokenizer.load(path)!
	mut b := Utf8Buffer{}
	mut out := ''
	for id in [9419, 11, 1814, 0] {
		out += b.feed(d.decode_id(u32(id))).bytestr()
	}
	assert out == 'Hello, world!'

	// Unicode, emoji and a special-token triple through the real vocabulary.
	mut b2 := Utf8Buffer{}
	mut out2 := ''
	for id in [71, 17951, 379, 220, 96748, 10838, 248, 222, 220, 248068, 19290, 248069] {
		out2 += b2.feed(d.decode_id(u32(id))).bytestr()
	}
	assert out2 == 'héllo 世界 🚀 <think>reason</think>'
}

fn test_server_emits_meta_tokens_and_done() ! {
	write_test_tokenizer()!
	defer {
		os.rm(test_tokenizer) or {}
		os.rm(test_socket) or {}
	}
	mut s := new_server(Config{
		socket_path:    test_socket
		tokenizer_path: test_tokenizer
		meta:           Meta{
			model_id:       'qwen4-test'
			quant:          'Q4_0'
			max_ctx:        8192
			engine_version: 'test'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	})!
	defer {
		s.stop()
	}

	time.sleep(50 * time.millisecond)
	mut c := unix.connect_stream(test_socket)!
	defer {
		c.close() or {}
	}

	meta := read_line(mut c)
	assert meta.contains('"op":"meta"')
	assert meta.contains('"model_id":"qwen4-test"')

	c.write_string('{"op":"generate","req_id":"r1","prompt_ids":[1,2,3],"temperature":0.7,"max_tokens":8,"protocol":1}\n')!
	req := s.next_request() or { panic('no request') }
	assert req.req_id == 'r1'
	assert req.prompt_ids == [u32(1), u32(2), u32(3)]
	assert req.max_tokens == 8

	s.send_token(req.req_id, 100, true, 10, 50)
	s.send_token(req.req_id, 101, true, 11, -1)
	s.send_token(req.req_id, 102, true, 12, -1)
	s.send_done(req.req_id, 'stop', 3, 3, 5)

	mut frames := []string{}
	for {
		line := read_line(mut c)
		frames << line
		if line.contains('"op":"done"') {
			break
		}
	}
	joined := frames.join('')
	assert joined.contains('"text":"世"')
	assert joined.contains('"kv_hit_pct":50')
	assert joined.contains('"text":"hi"')
	assert joined.contains('"reason":"stop"')

	// Cancellation targets only the active request id.
	c.write_string('{"op":"generate","req_id":"r2","prompt_ids":[4],"temperature":0.7,"max_tokens":8}\n')!
	req2 := s.next_request() or { panic('no second request') }
	assert req2.req_id == 'r2'
	c.write_string('{"op":"cancel","req_id":"r2"}\n')!
	time.sleep(50 * time.millisecond)
	assert s.cancelled()
}
