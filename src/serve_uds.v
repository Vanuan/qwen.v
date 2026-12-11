// --serve-uds: the agentic harness transport.
//
// Unlike `--serve` (stdin token ids), this command listens on a Unix socket and
// speaks the NDJSON control protocol in harness/docs/PROTOCOL.md. The gateway
// sends `prompt_ids` from its exact BPE encoder; this side prefills, decodes,
// and hands ids to the UDS writer thread, which detokenizes and frames them.
//
// Prefix caching note: every request currently resets the recurrent state
// because the gateway sends the full rendered conversation. That is correct
// but forfeits cross-turn prefix reuse; see the TODO in run_uds_request.
module main

import os
import uds

fn uds_elapsed_ms(t0 u64) int {
	return int((C.qw4_now_us() - t0) / 1000)
}

fn (mut m Model) run_uds_request(mut server uds.Server, req uds.GenerateRequest) ! {
	if req.prompt_ids.len == 0 {
		server.send_error(req.req_id, 'unsupported',
			'prompt_ids required: start the gateway with QWEN4_TOKENIZER')
		return
	}

	// Resume as far into the prompt as the cache safely allows. Partial matches
	// restore the highest snapshot <= lcp; an exact continuation keeps the live
	// state and skips the cached prefix entirely.
	plan := m.prepare_prefix(req.prompt_ids)!
	hit_pct := int(f64(plan.hit) * 100.0 / f64(req.prompt_ids.len))

	mut next := u32(0)
	mut system_taken := false
	if req.snapshot_at > plan.start && req.snapshot_at < req.prompt_ids.len {
		m.prefill_prefix(req.prompt_ids[plan.start..req.snapshot_at])!
		if !m.prefix.index.has(req.snapshot_at, true) {
			m.take_prefix_snapshot(req.snapshot_at, true)!
		}
		system_taken = true
		next = m.prefill_chunk(req.prompt_ids[req.snapshot_at..], f32(0))!
	} else {
		next = m.prefill_chunk(req.prompt_ids[plan.start..], f32(0))!
	}
	if req.snapshot_at > 0 && req.snapshot_at == req.prompt_ids.len && !system_taken {
		if !m.prefix.index.has(req.snapshot_at, true) {
			m.take_prefix_snapshot(req.snapshot_at, true)!
		}
	}
	m.remember_prompt(req.prompt_ids)

	mut emitted := 0
	mut first := true
	mut completed := false
	t0 := C.qw4_now_us()
	for {
		if server.cancelled() {
			server.send_done(req.req_id, 'abort', emitted, req.prompt_ids.len, uds_elapsed_ms(t0))
			return
		}
		if next == gen_eos_token || next == gen_im_end_token {
			completed = true
			server.send_done(req.req_id, 'stop', emitted, req.prompt_ids.len, uds_elapsed_ms(t0))
			break
		}
		// The token was sampled but not forwarded yet; emit it, then forward it
		// only if generation continues. It is appended to cached_ids only after
		// forward_token() has actually consumed it.
		server.send_token(req.req_id, next, true, m.pos, if first { hit_pct } else { -1 })
		first = false
		emitted++
		if emitted >= req.max_tokens {
			completed = true
			server.send_done(req.req_id, 'length', emitted, req.prompt_ids.len, uds_elapsed_ms(t0))
			break
		}
		prev := next
		next = m.forward_token(prev, req.temperature)!
		m.remember_forwarded(prev)
	}

	if completed && m.pos > 0 {
		// Stop tokens and a max_tokens-truncated tail are deliberately not in
		// cached_ids, so the snapshot position matches m.pos exactly.
		if !m.prefix.index.has(m.pos, false) && !m.prefix.index.has(m.pos, true) {
			m.take_prefix_snapshot(m.pos, false)!
		}
	}
}

fn run_uds_session(core string, tokenizer_path string, threads int, socket_path string) {
	hdr := read_core_header(core) or {
		println('header: ${err}')
		exit(1)
	}
	theta := if hdr.rope_theta_bits != 0 {
		f64(C.qw4_bits_to_f32(hdr.rope_theta_bits))
	} else {
		default_rope_theta
	}
	quant_name := if hdr.expert_stride == u32(expert_q3k_bytes) { 'Q3_K' } else { 'Q4_0' }
	println('artifact: ${hdr.n_layers} layers, experts ${quant_name}, rope_theta ${theta}, threads=${threads}')

	engram_path := core.replace('qwen4_core.q4e', 'qwen4_engram.bin')
	mut drv := cuda_driver_open() or {
		println('CUDA init failed: ${err}')
		exit(1)
	}
	drv.load_module() or {
		println('module load failed: ${err}')
		exit(1)
	}
	mut arena := arena_init(mut drv, hdr.sec_experts_len, u64(hdr.expert_bytes),
		u64(hdr.expert_stride)) or {
		println('arena init failed: ${err}')
		exit(1)
	}
	load_artifact(mut drv, arena, core) or {
		println('artifact load failed: ${err}')
		exit(1)
	}
	reset_state(&drv, &arena) or {
		println('state reset failed: ${err}')
		exit(1)
	}

	mut eng := engram_io_open(engram_path, arena.h_engram_ring) or { EngramIo{} }
	has_engram := eng.fd >= 0

	mut m := model_init(&drv, &arena, &eng, has_engram, theta, threads) or {
		println('model init failed: ${err}')
		exit(1)
	}
	m.route_enabled = true
	m.setup_pinning(core) or { println('pin setup: ${err}') }
	m.prefix.init(m.arena.plan.ctx) or {
		println('prefix cache init failed: ${err}')
		m.destroy()
		arena_free(mut arena, &drv)
		eng.close()
		exit(1)
	}
	if os.getenv('QWEN4_PREFIX_SELFTEST') == '1' {
		run_prefix_selftest(mut m) or {
			println('PREFIX SELFTEST FAIL: ${err}')
			m.destroy()
			arena_free(mut arena, &drv)
			eng.close()
			exit(1)
		}
		m.destroy()
		arena_free(mut arena, &drv)
		eng.close()
		exit(0)
	}

	mut server := uds.new_server(uds.Config{
		socket_path:    socket_path
		tokenizer_path: tokenizer_path
		meta:           uds.Meta{
			model_id:       'qwen4-35b-a3b'
			quant:          quant_name
			max_ctx:        max_ctx
			engine_version: 'uds-0.1.0'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	}) or {
		println('uds init failed: ${err}')
		m.destroy()
		arena_free(mut arena, &drv)
		eng.close()
		exit(1)
	}
	println('READY uds=${socket_path} tokenizer=${tokenizer_path} engram=${has_engram}')
	C.qw4_flush_stdout()

	for {
		req := server.next_request() or { break }
		m.run_uds_request(mut server, req) or {
			// A partially-forwarded request may have left the recurrent state in an
			// unknown position; force the next request to cold-prefill.
			m.clear_prefix_cache()
			server.send_error(req.req_id, 'internal', err.str())
		}
	}

	server.stop()
	m.destroy()
	arena_free(mut arena, &drv)
	eng.close()
}

// --uds-echo [socket] [tokenizer.bin]
//
// CUDA-free protocol smoke test: answers every generate with the token ids for
// "Hello, world!" so the Bun side can verify framing and detokenization
// end-to-end without loading weights.
pub fn cmd_uds_echo(rest []string) {
	socket_path := if rest.len > 0 && rest[0] != '' { rest[0] } else { '/tmp/qwen4-uds-echo.sock' }
	tokenizer := if rest.len > 1 && rest[1] != '' { rest[1] } else { 'build/tokenizer.bin' }
	mut server := uds.new_server(uds.Config{
		socket_path:    socket_path
		tokenizer_path: tokenizer
		meta:           uds.Meta{
			model_id:       'qwen4-echo'
			quant:          'none'
			max_ctx:        max_ctx
			engine_version: 'echo'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	}) or {
		println('uds echo: ${err}')
		exit(1)
	}
	println('READY echo uds=${socket_path}')
	C.qw4_flush_stdout()
	for {
		req := server.next_request() or { break }
		// [9419, 11, 1814, 0] == "Hello, world!" in this tokenizer.
		server.send_token(req.req_id, 9419, true, req.prompt_ids.len, -1)
		server.send_token(req.req_id, 11, true, req.prompt_ids.len + 1, -1)
		server.send_token(req.req_id, 1814, true, req.prompt_ids.len + 2, -1)
		server.send_token(req.req_id, 0, true, req.prompt_ids.len + 3, -1)
		server.send_done(req.req_id, 'stop', 4, req.prompt_ids.len, 1)
	}
	server.stop()
}

// --serve-uds [core] [tokenizer.bin] [threads] [socket]
pub fn cmd_serve_uds(rest []string) {
	core := if rest.len > 0 && rest[0] != '' { rest[0] } else { 'build/full/qwen4_core.q4e' }
	tokenizer := if rest.len > 1 && rest[1] != '' { rest[1] } else { 'build/tokenizer.bin' }
	threads := if rest.len > 2 { rest[2].int() } else { 6 }
	socket_path := if rest.len > 3 && rest[3] != '' {
		rest[3]
	} else {
		os.getenv_opt('QWEN4_ENGINE_SOCKET') or { '/tmp/engine.sock' }
	}
	run_uds_session(core, tokenizer, threads, socket_path)
}
