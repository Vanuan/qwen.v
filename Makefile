# Development gates. The release build (build.sh) belongs to Sprint 2.
V   ?= .toolchain/v/v/v
PY  ?= python3
CU  ?= nvcc
CC  ?= gcc

CSRC_OBJ := src/avx2_moe.o

CU_SRCS := csrc/kernels_all.cu csrc/gemv_sm61.cu csrc/hc_mix_sm61.cu \
           csrc/router_sm61.cu csrc/gdn_sm61.cu csrc/prefill_sm61.cu \
           csrc/ple_sm61.cu csrc/gguf_sm61.cu \
           csrc/qsa_sm61.cu csrc/aux_sm61.cu \
           csrc/common_sm61.cuh csrc/moe_packet.cuh csrc/qwen4_dims.cuh csrc/api.h

.PHONY: all preflight consts kernels gate0 gate0-params cubin driver test-engram bench-gemv clean test-parity-build test-hc-ple test-gdn test-qsa test-moe test-prefill-kernels test-gguf-kernels probe-vram parity determinism check-ckpt pack pack-hf check-hf synthetic-full tokenizer-bin serve-uds test-uds test-prefix

all: gate0

preflight:
	@$(V) version
	@command -v nvcc >/dev/null && nvcc --version | tail -1 || echo "nvcc: MISSING"
	@ldconfig -p 2>/dev/null | grep -q 'libcuda\.so' && echo "libcuda: ok" || echo "libcuda: MISSING"

consts:
	$(PY) tools/repack.py --emit-consts

# Gate 0.2: csrc/api.h -> src/kernels.v (kernel handles + zero-alloc launchers).
kernels:
	$(PY) tools/gen_kernels.py

# Gate 0.0 is expected to FAIL until the parameter closure is resolved.
gate0-params:
	-$(PY) tools/repack.py --check-params

# cubin first (deterministic SASS), PTX as the driver-version fallback.
src/qwen4_sm61.cubin: $(CU_SRCS)
	$(CU) --cubin -O3 -arch=sm_61 -I csrc -o $@ csrc/kernels_all.cu

src/qwen4_sm61.ptx: $(CU_SRCS)
	$(CU) --ptx -O3 -arch=sm_61 -I csrc -o $@ csrc/kernels_all.cu

cubin: src/qwen4_sm61.cubin src/qwen4_sm61.ptx

# Routed-expert CPU path, linked into the V binary via `#flag @VMODROOT/avx2_moe.o`.
$(CSRC_OBJ): csrc/avx2_moe.c csrc/avx2_moe.h csrc/qwen4_dims.cuh csrc/moe_packet.cuh
	$(CC) -O3 -mavx2 -mfma -mf16c -pthread -std=c11 -Icsrc -c -o $@ csrc/avx2_moe.c

V_SRCS := $(wildcard src/*.v) $(wildcard src/uds/*.v) $(wildcard src/prefix/*.v) $(wildcard src/*.h)

bin/qwen4_gp107: $(V_SRCS) src/qwen4_sm61.cubin src/qwen4_sm61.ptx $(CSRC_OBJ)
	@mkdir -p bin
	$(V) -prod -gc none -cc gcc -o $@ src/

# Long-lived harness server: the control threads allocate (JSON framing,
# detokenization), so this build keeps V's GC. The decode loop itself is still
# the same zero-allocation forward_token() used by the -gc none gates.
bin/qwen4_serve: $(V_SRCS) src/qwen4_sm61.cubin src/qwen4_sm61.ptx $(CSRC_OBJ)
	@mkdir -p bin
	$(V) -prod -cc gcc -o $@ src/

# Gate G1.1: libcuda.so.1 only, no libcudart, no stubs rpath.
driver: bin/qwen4_gp107
	@./bin/qwen4_gp107 --selftest
	@readelf -d bin/qwen4_gp107 | grep -q 'libcuda.so.1' && echo "G1.1 libcuda.so.1: ok"
	@! readelf -d bin/qwen4_gp107 | grep -q 'libcudart' && echo "G1.1 no libcudart: ok"
	@! readelf -d bin/qwen4_gp107 | grep -q 'libcublas' && echo "G1.1 no libcublas: ok"

gate0: consts kernels
	$(PY) -m pytest tools/tests -q

# Gate G1.2: Q4_0 dp4a GEMV effective GDDR5 bandwidth (synthetic ~512 MiB).
bench-gemv: bin/qwen4_gp107
	./bin/qwen4_gp107 --bench-gemv 20

# Tier-A kernel parity on the real GPU (test-only: links cudart, uses <<<>>>).
build/gpu_parity: csrc/gpu_parity.cu $(CU_SRCS) csrc/avx2_moe.c
	@mkdir -p build
	$(CC) -O3 -mavx2 -mfma -mf16c -pthread -std=c11 -Icsrc -c -o build/avx2_moe_gp.o csrc/avx2_moe.c
	$(CU) -O3 -arch=sm_61 -std=c++17 -I csrc -o $@ csrc/gpu_parity.cu build/avx2_moe_gp.o

test-parity-build: build/gpu_parity
	@true

test-hc-ple: build/gpu_parity
	./build/gpu_parity hcple

test-gdn: build/gpu_parity
	./build/gpu_parity gdn

test-qsa: build/gpu_parity
	./build/gpu_parity qsa

test-moe: build/gpu_parity
	./build/gpu_parity moe

# Step 2 prefill kernels: tier-A parity on the batched GEMM/quant/gdn kernels.
test-prefill-kernels: build/gpu_parity
	./build/gpu_parity prefill

# Phase 2a GGUF GEMV kernels: parity vs gguf.quants.dequantize + bandwidth report.
test-gguf-kernels: build/gpu_parity
	PYTHONPATH=build/pydeps $(PY) tools/gen_gguf_parity.py --out build/gguf_parity.bin
	./build/gpu_parity ggufk build/gguf_parity.bin

# G4.4 / G5.1 / G5.2 — need the Option-2 artifacts (and, for parity, oracle dumps).
CORE_BIN   ?= build/full/qwen4_core.q4e
ENGRAM_BIN ?= build/full/qwen4_engram.bin
IDS        ?= 1,2,3,4,5,6,7,8
CKPT       ?= build/checkpoint
EXPERT_QUANT ?= q4
PARITY_TOKENS ?= 64

# Option 2: validate the HF checkpoint's tensor set from headers only, then pack.
# (GPU sections SoA, experts/embed AoS; see BLUEPRINT 3.1.)
check-ckpt:
	$(PY) tools/repack.py --check-checkpoint $(CKPT)

pack:
	$(PY) tools/repack.py --pack $(CKPT) --out build/full --expert-quant $(EXPERT_QUANT)

# Shard-by-shard HF packing: header/shape validation first, then one shard at a
# time with resume via build/hf/.pack_progress.json (peak disk ~ core + engram +
# one shard). HF_REPO may also be a local shard directory (used by the tests).
HF_REPO ?= Qwen/Qwen4-35B-A3B
HF_OUT  ?= build/hf
REPO ?= $(HF_REPO)
OUT  ?= $(HF_OUT)
pack-hf:
	$(PY) tools/repack.py --pack-hf $(REPO) --out $(OUT) --expert-quant $(EXPERT_QUANT)

# Metadata-only preflight: prints expert layout, dtypes, PLE scale, skippable shards.
check-hf:
	$(PY) tools/repack.py --check-hf $(REPO)

# Structural full-scale artifacts (sparse holes = zero weights) so the VRAM /
# loader / determinism gates can run without the 113 GB checkpoint.
# `EXPERT_QUANT=q3k` shrinks the host pool to 12.89 GiB (guard 16.27 GB).
synthetic-full:
	$(PY) tools/repack.py --synthetic --scale full --sparse --out build/full --expert-quant $(EXPERT_QUANT)
	$(PY) tools/repack.py --verify --out build/full

probe-vram: bin/qwen4_gp107
	@test -f $(CORE_BIN) || { echo "need $(CORE_BIN) (Option 2 repack)"; exit 2; }
	./bin/qwen4_gp107 --gen $(CORE_BIN) $(IDS) 1000

parity: bin/qwen4_gp107
	@test -f $(CORE_BIN) || { echo "need $(CORE_BIN) (Option 2 repack)"; exit 2; }
	@test -d tests/oracle || { echo "run tools/oracle_dump.py --gen $(PARITY_TOKENS) first"; exit 2; }
	./bin/qwen4_gp107 --gen $(CORE_BIN) $(IDS) $(PARITY_TOKENS) 0 > build/gen.txt 2>/dev/null || true
	python3 tools/parity.py --engine-tokens build/gen.txt --oracle tests/oracle

determinism: bin/qwen4_gp107
	@test -f $(CORE_BIN) || { echo "need $(CORE_BIN) (Option 2 repack)"; exit 2; }
	@mkdir -p build
	./bin/qwen4_gp107 --gen $(CORE_BIN) $(IDS) 64 0 | grep -E '^[0-9,]+$$' > build/det_a.txt
	./bin/qwen4_gp107 --gen $(CORE_BIN) $(IDS) 64 0 | grep -E '^[0-9,]+$$' > build/det_b.txt
	@cmp build/det_a.txt build/det_b.txt && echo "G5.2 determinism PASS (bit-identical)"

# Gate G3.1 (host path): O_DIRECT row addressing on a synthetic sparse image.
test-engram: bin/qwen4_gp107
	./bin/qwen4_gp107 --test-engram build

# Agentic harness (harness/): binary detokenizer + UDS engine.
TOKENIZER_JSON ?= $(HOME)/qwen4/tokenizer.json
HARNESS_SOCKET ?= /tmp/engine.sock

# Prefer the real packed core, then a deliberately small full-dim core, then
# the synthetic build/full artifact (zero weights: the logits gate will refuse).
PREFIX_CORE ?= $(firstword $(wildcard $(HOME)/qwen4/qwen4_core.q4e build/prefix/*.q4e build/tiny*.q4e build/tiny/*.q4e) $(CORE_BIN))
PREFIX_ALLOW_SWAP ?= 0
# 1 = use the existing bin/qwen4_serve without rebuilding (useful while an
# unrelated source file is mid-edit). Default is a normal rebuild.
PREFIX_NO_REBUILD ?= 0

tokenizer-bin:
	@test -f $(TOKENIZER_JSON) || { echo "need $(TOKENIZER_JSON) (set TOKENIZER_JSON=...)"; exit 2; }
	$(PY) tools/export_tokenizer.py $(TOKENIZER_JSON) build/tokenizer.bin

serve-uds: bin/qwen4_serve tokenizer-bin
	@test -f $(CORE_BIN) || { echo "need $(CORE_BIN) (Option 2 repack)"; exit 2; }
	./bin/qwen4_serve --serve-uds $(CORE_BIN) build/tokenizer.bin 6 $(HARNESS_SOCKET)

test-uds: bin/qwen4_gp107 tokenizer-bin
	$(V) test src/uds/
	$(V) test src/prefix/
	cd harness && bun test

ifeq ($(PREFIX_NO_REBUILD),1)
test-prefix: tokenizer-bin
else
test-prefix: bin/qwen4_serve tokenizer-bin
endif
	@test -x bin/qwen4_serve || { echo "need bin/qwen4_serve (or drop PREFIX_NO_REBUILD=1)"; exit 2; }
	@test -f $(PREFIX_CORE) || { echo "need $(PREFIX_CORE) (or set PREFIX_CORE=...)"; exit 2; }
	@echo "prefix gate core=$(PREFIX_CORE) allow_swap=$(PREFIX_ALLOW_SWAP) rebuild=$(if $(filter 1,$(PREFIX_NO_REBUILD)),0,1)"
	@FLAGS=""; if [ "$(PREFIX_ALLOW_SWAP)" = "1" ]; then FLAGS="--allow-swap"; fi; \
	 QWEN4_PREFIX_SELFTEST=1 ./bin/qwen4_serve --serve-uds $(PREFIX_CORE) build/tokenizer.bin 6 $(HARNESS_SOCKET) $$FLAGS

clean:
	rm -rf build bin .pytest_cache
	rm -f src/qwen4_sm61.cubin src/qwen4_sm61.ptx src/avx2_moe.o csrc/avx2_moe.o
	find tools -name __pycache__ -type d -exec rm -rf {} +
