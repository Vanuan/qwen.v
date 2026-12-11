// cuda_drv.v — the only door to the GPU.
//
// Closed surface of versioned Driver API entry points. The unversioned
// cuMemAlloc / cuMemGetInfo / cuMemcpy*Async symbols are the CUDA 3.0 32-bit
// ABI (verified on this host: libcuda.so exports both), so every call here is
// _v2 and every device pointer is a u64 — never voidptr, which makes gcc's
// pointer-type checks fail.
//
// cuda.h is included for prototypes only: V emits no C prototypes for `fn C.*`
// and GCC 15 rejects implicit declarations. The _v2 entry points are still
// named explicitly; the cuMemAlloc/cuMemGetInfo macro remapping is never used.
// Note that cuMemGetInfo_v2/cuMemAlloc_v2 take size_t, so they are bound as
// u64 — a u32 binding makes cuMemGetInfo write 8 bytes into a 4-byte slot.
//
// No libcudart, no cuBLAS, no nvrtc. Kernels ship as an embedded cubin with an
// embedded PTX fallback for drivers newer than the toolkit's SASS.
//
// Build: v -prod -gc none -cc gcc -o bin/qwen4_gp107 src/

module main

import os

#include <cuda.h>
#include "cuda_sys.h"

#flag -lcuda

const cu_success = 0
const cu_memhostalloc_portable = u32(0x01)
const cu_memhostalloc_devicemap = u32(0x02)

// ------------------------------------------------------------------- ffi
// Hardware handles are opaque host pointers; device addresses are u64.

fn C.cuInit(flags u32) int
fn C.cuDeviceGet(dev &int, ordinal int) int
fn C.cuDeviceGetAttribute(value &int, attrib int, dev int) int
fn C.cuDevicePrimaryCtxRetain(ctx &voidptr, dev int) int
fn C.cuCtxSetCurrent(ctx voidptr) int

fn C.cuMemGetInfo_v2(free_bytes &u64, total_bytes &u64) int
fn C.cuMemAlloc_v2(dptr &u64, nbytes u64) int
fn C.cuMemFree_v2(dptr u64) int
fn C.cuMemcpyHtoD_v2(dst u64, src voidptr, nbytes u64) int
fn C.cuMemcpyDtoH_v2(dst voidptr, src u64, nbytes u64) int
fn C.cuMemcpyHtoDAsync_v2(dst u64, src voidptr, nbytes u64, stream voidptr) int
fn C.cuMemcpyDtoHAsync_v2(dst voidptr, src u64, nbytes u64, stream voidptr) int
fn C.cuMemHostAlloc(p &voidptr, nbytes u64, flags u32) int
fn C.cuMemHostGetDevicePointer_v2(pdptr &u64, p voidptr, flags u32) int

fn C.cuModuleLoadData(module &voidptr, image voidptr) int
fn C.cuModuleGetFunction(fn_h &voidptr, module voidptr, name &char) int
fn C.cuLaunchKernel(fn_h voidptr, gx u32, gy u32, gz u32, bx u32, by u32, bz u32, smem u32, stream voidptr, args voidptr, extra voidptr) int

fn C.cuStreamCreate(stream &voidptr, flags u32) int
fn C.cuStreamSynchronize(stream voidptr) int
fn C.cuEventCreate(ev &voidptr, flags u32) int
fn C.cuEventRecord(ev voidptr, stream voidptr) int
fn C.cuEventSynchronize(ev voidptr) int
// The dual-stream overlap cannot be expressed without cuStreamWaitEvent; the
// earlier "22-symbol surface" was one short.
fn C.cuStreamWaitEvent(stream voidptr, ev voidptr, flags u32) int
// 24th symbol: pinned staging is ~5.3 MiB and would otherwise leak at teardown.
fn C.cuMemFreeHost(p voidptr) int

// libc, via a header inline (struct rlimit is not visible to V's type checker).
fn C.qw4_memlock_limit() u64

const cu_driver_symbols = 24

// -------------------------------------------------------------- embedded

const cubin_blob = $embed_file('qwen4_sm61.cubin')
const ptx_blob = $embed_file('qwen4_sm61.ptx')

// ---------------------------------------------------------------- driver
//
// A thin owner for the device, primary context and module, plus the launch and
// memory calls the engine uses. It deliberately tracks no allocations: the
// arena owns its slab and its pinned staging, and frees them through here.
// That makes `close()` cheap and impossible to double-free.

pub struct CudaDriver {
pub mut:
	device   int
	ctx      voidptr
	mod_h    voidptr
	mod_kind string
}

pub struct MemInfo {
pub:
	free  u64
	total u64
}

pub fn (mut d CudaDriver) attach() ! {
	mut dev := 0
	rc := C.cuDeviceGet(&dev, 0)
	if rc != cu_success {
		return error('cuDeviceGet rc=${rc}')
	}
	mut ctx := voidptr(0)
	rc2 := C.cuDevicePrimaryCtxRetain(&ctx, dev)
	if rc2 != cu_success {
		return error('cuDevicePrimaryCtxRetain rc=${rc2}')
	}
	rc3 := C.cuCtxSetCurrent(ctx)
	if rc3 != cu_success {
		return error('cuCtxSetCurrent rc=${rc3}')
	}
	d.device = dev
	d.ctx = ctx
}

pub fn cuda_driver_open() !CudaDriver {
	rc := C.cuInit(u32(0))
	if rc != cu_success {
		return error('cuInit rc=${rc}')
	}
	mut d := CudaDriver{}
	d.attach()!
	return d
}

// cubin only. Driver 580 ships the CUDA 13 runtime, whose JIT rejects sm_61
// PTX with CUDA_ERROR_INVALID_PTX (218), so a PTX fallback would only ever fail
// on this host. The .ptx is still generated for the kernel-compile gate.
pub fn (mut d CudaDriver) load_module() ! {
	mut m := voidptr(0)
	rc := unsafe { C.cuModuleLoadData(&m, voidptr(cubin_blob.data())) }
	if rc != cu_success {
		return error('cuModuleLoadData(cubin) rc=${rc} (PTX fallback disabled: the CUDA 13 driver JIT rejects sm_61 PTX)')
	}
	d.mod_h = m
	d.mod_kind = 'cubin'
}

pub fn (d &CudaDriver) get_func(name string) !voidptr {
	mut f := voidptr(0)
	rc := C.cuModuleGetFunction(&f, d.mod_h, unsafe { &char(name.str) })
	if rc != cu_success {
		return error('cuModuleGetFunction(${name}) rc=${rc}')
	}
	return f
}

pub fn (d &CudaDriver) launch_kernel(fn_h voidptr, gx u32, gy u32, gz u32, bx u32, by u32, bz u32, smem u32, stream voidptr, params voidptr) ! {
	rc := C.cuLaunchKernel(fn_h, gx, gy, gz, bx, by, bz, smem, stream, params, nil)
	if rc != cu_success {
		return error('cuLaunchKernel rc=${rc}')
	}
}

pub fn (d &CudaDriver) mem_get_info() !MemInfo {
	mut free_bytes := u64(0)
	mut total_bytes := u64(0)
	rc := C.cuMemGetInfo_v2(&free_bytes, &total_bytes)
	if rc != cu_success {
		return error('cuMemGetInfo_v2 rc=${rc}')
	}
	return MemInfo{
		free:  free_bytes
		total: total_bytes
	}
}

pub fn (d &CudaDriver) mem_alloc(bytes u64) !u64 {
	mut p := u64(0)
	rc := C.cuMemAlloc_v2(&p, bytes)
	if rc != cu_success {
		return error('cuMemAlloc_v2(${bytes} B) rc=${rc}')
	}
	return p
}

pub fn (d &CudaDriver) mem_free(p u64) {
	if p != 0 {
		C.cuMemFree_v2(p)
	}
}

pub fn (d &CudaDriver) host_alloc(bytes u64, flags u32) !voidptr {
	mut p := voidptr(0)
	rc := C.cuMemHostAlloc(&p, bytes, flags)
	if rc != cu_success {
		limit := C.qw4_memlock_limit()
		return error('cuMemHostAlloc(${bytes} B) rc=${rc}; RLIMIT_MEMLOCK=${limit} (raise it to >= ${bytes})')
	}
	return p
}

pub fn (d &CudaDriver) host_free(p voidptr) {
	if p != voidptr(0) {
		C.cuMemFreeHost(p)
	}
}

pub fn (d &CudaDriver) host_device_ptr(p voidptr) !u64 {
	mut dp := u64(0)
	rc := C.cuMemHostGetDevicePointer_v2(&dp, p, 0)
	if rc != cu_success {
		return error('cuMemHostGetDevicePointer_v2 rc=${rc}')
	}
	return dp
}

pub fn (d &CudaDriver) memcpy_htod(dst u64, src voidptr, n u64) ! {
	rc := C.cuMemcpyHtoD_v2(dst, src, n)
	if rc != cu_success {
		return error('cuMemcpyHtoD_v2(${n} B) rc=${rc}')
	}
}

pub fn (d &CudaDriver) memcpy_dtoh(dst voidptr, src u64, n u64) ! {
	rc := C.cuMemcpyDtoH_v2(dst, src, n)
	if rc != cu_success {
		return error('cuMemcpyDtoH_v2(${n} B) rc=${rc}')
	}
}

pub fn (d &CudaDriver) memcpy_htod_async(dst u64, src voidptr, n u64, stream voidptr) ! {
	rc := C.cuMemcpyHtoDAsync_v2(dst, src, n, stream)
	if rc != cu_success {
		return error('cuMemcpyHtoDAsync_v2(${n} B) rc=${rc}')
	}
}

pub fn (d &CudaDriver) memcpy_dtoh_async(dst voidptr, src u64, n u64, stream voidptr) ! {
	rc := C.cuMemcpyDtoHAsync_v2(dst, src, n, stream)
	if rc != cu_success {
		return error('cuMemcpyDtoHAsync_v2(${n} B) rc=${rc}')
	}
}

pub fn (d &CudaDriver) stream_create() !voidptr {
	mut s := voidptr(0)
	rc := C.cuStreamCreate(&s, 0)
	if rc != cu_success {
		return error('cuStreamCreate rc=${rc}')
	}
	return s
}

pub fn (d &CudaDriver) stream_sync(s voidptr) ! {
	rc := C.cuStreamSynchronize(s)
	if rc != cu_success {
		return error('cuStreamSynchronize rc=${rc}')
	}
}

pub fn (d &CudaDriver) event_create() !voidptr {
	mut e := voidptr(0)
	rc := C.cuEventCreate(&e, 0)
	if rc != cu_success {
		return error('cuEventCreate rc=${rc}')
	}
	return e
}

pub fn (d &CudaDriver) event_record(e voidptr, s voidptr) ! {
	rc := C.cuEventRecord(e, s)
	if rc != cu_success {
		return error('cuEventRecord rc=${rc}')
	}
}

pub fn (d &CudaDriver) event_sync(e voidptr) ! {
	rc := C.cuEventSynchronize(e)
	if rc != cu_success {
		return error('cuEventSynchronize rc=${rc}')
	}
}

pub fn (d &CudaDriver) stream_wait_event(s voidptr, e voidptr) ! {
	rc := C.cuStreamWaitEvent(s, e, 0)
	if rc != cu_success {
		return error('cuStreamWaitEvent rc=${rc}')
	}
}

// The module and the primary context are process-lifetime objects; pinned
// memory belongs to the arena and must be released with host_free().
pub fn (mut d CudaDriver) close() {
	d.mod_h = voidptr(0)
	d.ctx = voidptr(0)
	d.mod_kind = ''
}

// -------------------------------------------------------------- kv policy

pub struct KvPlan {
pub:
	ctx         int
	kv_q4       bool
	kv_bytes    u64
	idx_k_bytes u64
	total_bytes u64
	fixed_mib   f64
}

// Per token, per QSA layer: K and V for every KV head.
fn kv_size(ctx int, q4 bool) i64 {
	per_token_layer := i64(2 * qsa_hkv * qsa_head_dim)
	layers := i64(n_blocks * qsa_per_block)
	bpb := if q4 { 18.0 / 32.0 } else { 34.0 / 32.0 }
	return i64(f64(layers * per_token_layer * i64(ctx)) * bpb)
}

// The indexer cache is one 128-dim key per group, so it scales with ctx too.
fn idx_k_size(ctx int) i64 {
	n_qsa := i64(n_blocks * qsa_per_block)
	groups := i64((ctx + indexer_ratio - 1) / indexer_ratio)
	return n_qsa * groups * i64(indexer_head_dim) * 4
}

// fixed_bytes is generated for max_ctx at Q8_0, so rebase BOTH slices that
// scale with context. Rebasing only the KV cache under-allocates the indexer
// by 10 MiB at 16k and 30 MiB at 32k, which runs into scratch.
fn fixed_at(ctx int, q4 bool) i64 {
	return i64(fixed_bytes) - i64(kv_bytes) - i64(indexer_k_bytes) + kv_size(ctx, q4)
		+ idx_k_size(ctx)
}

// Largest context that actually fits, leaving 64 MiB of slab headroom.
// Weight quants are never degraded to buy context.
pub fn plan_kv(free_mib f64) !KvPlan {
	for ctx in [32768, 16384, 8192, 4096] {
		q4 := ctx == 4096
		total := u64(fixed_at(ctx, q4))
		f := f64(total) / 1048576.0
		if free_mib >= f + 64.0 {
			return KvPlan{
				ctx:         ctx
				kv_q4:       q4
				kv_bytes:    u64(kv_size(ctx, q4))
				idx_k_bytes: u64(idx_k_size(ctx))
				total_bytes: total
				fixed_mib:   f
			}
		}
	}
	need := f64(fixed_at(4096, true)) / 1048576.0 + 64.0
	return error('insufficient VRAM: need ${need:.1f} MiB free, have ${free_mib:.1f}')
}

fn kv_name(q4 bool) string {
	return if q4 { 'Q4_0' } else { 'Q8_0' }
}

// ------------------------------------------------------------------- cli

fn usage() {
	print('usage: qwen4_gp107 [--plan [free_mib ...]] [--mem-plan [free_mib ...]] [--host-check [quant]] [--probe] [--selftest] [--test-engram [dir]] [--load-check [core]] [--ple-rows <pos> <s0..s7>] [--rng-check [seed]] [--gpu-smoke] [--bench-gemv [iters]] [--gen <core> <ids> <n> [temp] [theta] [stop]] [--prefill <core> <ids> <n> [temp] [theta] [stop]] [--serve [core] [threads]] [--serve-uds [core] [tokenizer.bin] [threads] [socket]] [--uds-echo [socket] [tokenizer.bin]] [--allow-swap] [--bench-pcie [n]] [--profile-stages <core> <ids> <n> [temp]] [--version]')
}

fn cmd_plan(rest []string) {
	if rest.len == 0 {
		println('free_mib -> ctx / kv / fixed')
		for f in [1344.0, 1440.0, 1500.0, 1600.0, 1792.0, 2100.0] {
			if p := plan_kv(f) {
				println('${f} -> ctx ${p.ctx} ${kv_name(p.kv_q4)} fixed ${p.fixed_mib:.1f} MiB')
			} else {
				println('${f} -> abort')
			}
		}
		return
	}
	for s in rest {
		f := s.f64()
		if p := plan_kv(f) {
			println('${f} -> ctx ${p.ctx} ${kv_name(p.kv_q4)} fixed ${p.fixed_mib:.1f} MiB')
		} else {
			println('${f} -> abort')
		}
	}
}

fn cmd_probe() {
	rc := C.cuInit(u32(0))
	println('cuInit: ${rc}')
	if rc != cu_success {
		println('no device reachable (expected without a loaded kernel driver)')
		return
	}

	mut drv := CudaDriver{}
	drv.attach() or {
		println('attach failed: ${err}')
		return
	}

	for name, attrib in {
		'multiProcessorCount':    16
		'computeCapabilityMajor': 75
		'computeCapabilityMinor': 76
		'maxThreadsPerBlock':     1
	} {
		mut v := 0
		C.cuDeviceGetAttribute(&v, attrib, drv.device)
		println('${name}: ${v}')
	}

	info := drv.mem_get_info() or {
		println('mem_get_info failed: ${err}')
		return
	}
	free_mib := f64(info.free) / 1048576.0
	total_mib := f64(info.total) / 1048576.0
	if p := plan_kv(free_mib) {
		println('vram: ${free_mib:.0f} / ${total_mib:.0f} MiB free -> ctx ${p.ctx} ${kv_name(p.kv_q4)}')
	} else {
		println('vram: ${free_mib:.0f} / ${total_mib:.0f} MiB free -> no viable plan')
	}
}

fn cmd_selftest() {
	mut ok := true
	cb := cubin_blob.to_bytes()
	pt := ptx_blob.to_bytes().bytestr()
	println('embedded cubin: ${cb.len} bytes')
	println('embedded ptx:   ${pt.len} bytes')

	if cb.len < 1024 {
		println('FAIL: cubin too small')
		ok = false
	} else if cb[0] != 0x7f || cb[1] != 0x45 || cb[2] != 0x4c || cb[3] != 0x46 {
		println('FAIL: cubin is not an ELF image')
		ok = false
	}
	if pt.len < 1024 || !pt.contains('.version') {
		println('FAIL: ptx blob does not look like PTX')
		ok = false
	}
	if !pt.contains('dp4a') {
		println('FAIL: ptx does not use dp4a')
		ok = false
	}
	if cu_driver_symbols != 24 {
		println('FAIL: expected a closed 24-symbol libcuda surface')
		ok = false
	}

	if p := plan_kv(1792.0) {
		println('plan(1792 MiB): ctx ${p.ctx} ${kv_name(p.kv_q4)}')
		if p.ctx < 8192 {
			println('FAIL: 1792 MiB should unlock at least 8k context')
			ok = false
		}
	} else {
		println('FAIL: 1792 MiB should be plan-able')
		ok = false
	}

	if p := plan_kv(1200.0) {
		println('FAIL: 1200 MiB must not be plan-able (got ctx ${p.ctx})')
		ok = false
	} else {
		println('plan(1200 MiB): refused, as intended')
	}

	status := if ok { 'PASS' } else { 'FAIL' }
	println('SELFTEST ${status}')
	if !ok {
		exit(1)
	}
}

fn main() {
	mut args := os.args.clone()
	if args.contains('--allow-swap') {
		os.setenv('QWEN4_NO_RAM_GUARD', '1', true)
		args = args.filter(it != '--allow-swap')
	}
	if args.len < 2 {
		usage()
		exit(2)
	}
	match args[1] {
		'--plan' { cmd_plan(args[2..]) }
		'--mem-plan' { cmd_mem_plan(args[2..]) }
		'--host-check' { cmd_host_check(args[2..]) }
		'--probe' { cmd_probe() }
		'--selftest' { cmd_selftest() }
		'--test-engram' { cmd_test_engram(args[2..]) }
		'--load-check' { cmd_load_check(args[2..]) }
		'--ple-rows' { cmd_ple_rows(args[2..]) }
		'--rng-check' { cmd_rng_check(args[2..]) }
		'--gpu-smoke' { cmd_gpu_smoke() }
		'--bench-gemv' { cmd_bench_gemv(args[2..]) }
		'--gen' { cmd_gen(args[2..]) }
		'--prefill' { cmd_prefill(args[2..]) }
		'--serve' { cmd_serve(args[2..]) }
		'--serve-uds' { cmd_serve_uds(args[2..]) }
		'--uds-echo' { cmd_uds_echo(args[2..]) }
		'--profile-stages' { cmd_profile_stages(args[2..]) }
		'--bench-pcie' { cmd_bench_pcie(args[2..]) }
		'--gguf-check' { cmd_gguf_check(args[2..]) }
		'--gguf-load' { cmd_gguf_load(args[2..]) }
		'--gguf-hc' { cmd_gguf_hc(args[2..]) }
		'--gguf-gdn' { cmd_gguf_gdn(args[2..]) }
		'--gguf-qsa' { cmd_gguf_qsa(args[2..]) }
		'--gguf-ple' { cmd_gguf_ple(args[2..]) }
		'--gguf-moe' { cmd_gguf_moe(args[2..]) }
		'--gguf-logits' { cmd_gguf_logits(args[2..]) }
		'--gguf-gen' { cmd_gguf_gen(args[2..]) }
		'--gguf-profile' { cmd_gguf_profile(args[2..]) }
		'--gguf-bench' { cmd_gguf_bench(args[2..]) }
		'--gguf-serve' { cmd_gguf_serve(args[2..]) }
		'--gguf-engram-test' { cmd_gguf_engram_test(args[2..]) }
		'--version' {
			println('qwen4_gp107 v${qwen4_version} fixed ${f64(fixed_bytes) / 1048576.0:.1f} MiB')
		}
		else {
			usage()
			exit(2)
		}
	}
}
