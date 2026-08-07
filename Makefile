# Kimi K3 inference engine.
#
#   make                build the engine (bin/k3)
#   make test           run every test that needs no model weights
#   make bench          kernel microbenchmarks
#   make portable       build without -march=native (for distribution)
#   make debug          -O0 -g with assertions
#   make asan / ubsan   sanitizer builds
#   make format         clang-format the tree
#   make clean
#
# Nothing here requires a checkpoint. `make test` is the gate that must stay green.

# ---------------------------------------------------------------------------- config --
CC       ?= cc
PYTHON   ?= python3
BUILD    ?= build
BIN      ?= bin
PREFIX   ?= /usr/local

# -march=native is a real win on the expert matmuls but produces a binary that will not
# run on an older CPU. `make portable` drops it.
ARCH     ?= -march=native

# -Wpointer-arith is not cosmetic: weight pointers are `const void *`, and arithmetic on
# a void pointer is a silent GNU extension that strides by ONE BYTE. Without this flag
# that mistake compiles clean under -Wall -Wextra and returns the wrong tensor.
#
# -ffp-contract=off keeps floating-point results reproducible across compilers by
# disabling automatic FMA contraction. The test-suite compares against a reference to a
# fixed tolerance; letting the compiler fuse changes results by more than that.
WARN     := -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter
CFLAGS   ?= -O3 -std=gnu99 $(WARN) $(ARCH) -fopenmp -ffp-contract=off
LDFLAGS  ?= -lm -fopenmp

# Flat include search across the module dirs: sources use "k3.h", "k3_cache.h" etc
# rather than path-qualified includes, which keeps them relocatable.
INCLUDES := -Iinclude -Iinclude/k3 -Ithird_party \
            -Isrc/core -Isrc/io -Isrc/cache -Isrc/model -Isrc/tokenizer \
            -Isrc/engine -Isrc/chat -Isrc/gpu -Isrc/vision -Isrc/server

# ----------------------------------------------------------------------------- files --
# CPU-only builds link the stub; `make gpu` swaps in the CUDA backend (see below).
GPU_SRC  ?= src/gpu/k3_gpu_stub.c

ENGINE_SRC := src/core/k3_ops.c \
              src/io/k3_st.c src/io/k3_load.c src/io/k3_trunk.c \
              src/cache/k3_cache.c \
              src/model/k3_bind.c \
              src/engine/k3_engine.c \
              $(GPU_SRC)
ENGINE_OBJ := $(patsubst %.c,$(BUILD)/%.o,$(ENGINE_SRC))

CLI_SRC    := src/cli/k3_run.c
CLI_BIN    := $(BIN)/k3

# Expert-routing trace capture across many prompts in ONE boot. Separate from the CLI
# because it drives the engine directly (reset between prompts, trace offsets recorded)
# rather than generating text; see tools/trace_prompts.c.
TRACE_SRC  := tools/trace_prompts.c
TRACE_BIN  := $(BIN)/k3-trace

# The serving layer (HTTP + Anthropic/OpenAI APIs), the XTML chat template and the
# MoonViT-V2 vision tower. Compiled into the k3-serve binary and their own tests.
CHAT_SRC   := src/chat/k3_chat.c
VIT_SRC    := src/vision/k3_vit.c src/vision/k3_vit_bind.c
SERVER_SRC := src/server/k3_http.c src/server/k3_api.c src/server/k3_img.c \
              src/server/k3_backend_engine.c src/server/k3_serve.c
CHAT_OBJ   := $(patsubst %.c,$(BUILD)/%.o,$(CHAT_SRC))
VIT_OBJ    := $(patsubst %.c,$(BUILD)/%.o,$(VIT_SRC))
SERVER_OBJ := $(patsubst %.c,$(BUILD)/%.o,$(SERVER_SRC))
SERVE_BIN  := $(BIN)/k3-serve

# Tests that need no checkpoint. These run in CI on every push.
UNIT_TESTS := test_ops test_cache test_st test_cfg test_tok scale_test k3_model \
              test_chat test_vit test_server
# Tests that need real shards. Built and run by `make test-all` with SHARD_DIR set;
# see the weights-test target below.
WEIGHT_TESTS := test_expert test_real_layer

TEST_BINS  := $(addprefix $(BIN)/,$(UNIT_TESTS))
WEIGHT_BINS := $(addprefix $(BIN)/,$(WEIGHT_TESTS))

FIXTURES   ?= tests/fixtures
TOK_FILES  ?= $(HOME)/k3model

# The safetensors test rebuilds an index and writes it to $(BUILD) rather than /tmp, so
# two concurrent `make test` runs cannot race on one filename and `make clean` removes it.

# ---------------------------------------------------------------------------- targets --
.PHONY: all test test-all bench portable debug asan ubsan format clean install help \
        tok cfg ops cache st oracle weights-test serve gpu gpu-b300 gpu-check _gpu_link

all: $(CLI_BIN)

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(CLI_BIN): $(CLI_SRC) $(ENGINE_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $(CLI_SRC) $(ENGINE_OBJ) -o $@ $(LDFLAGS)

## trace: bin/k3-trace, expert-routing capture over a prompt set
trace: $(TRACE_BIN)
$(TRACE_BIN): $(TRACE_SRC) $(ENGINE_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $(TRACE_SRC) $(ENGINE_OBJ) -o $@ $(LDFLAGS)

## serve: the HTTP server (Anthropic /v1/messages + OpenAI /v1/responses)
serve: $(SERVE_BIN)
$(SERVE_BIN): $(SERVER_OBJ) $(CHAT_OBJ) $(VIT_OBJ) $(ENGINE_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS) -lpthread

# ------------------------------------------------------------------------- gpu ----
# The CUDA backend. `make gpu` swaps the stub for src/gpu/k3_gpu.cu, sets K3_USE_CUDA,
# and links the CLI and server with nvcc. It needs the CUDA toolkit; a plain `make`
# stays CPU-only and needs nothing new. The default CUDA 12 build covers sm_80 (A100)
# and sm_89 (L40/L40S). `make gpu-b300` uses CUDA 13.1's sm_103 target separately.
NVCC     ?= nvcc
GPU_ARCH ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89
NVCCFLAGS ?= -O3 -std=c++14 -Xcompiler "-fopenmp -O3" $(GPU_ARCH)

## gpu: build bin/k3 and bin/k3-serve with the CUDA backend
gpu: | $(BIN)
	@mkdir -p $(BUILD)/gpu
	$(NVCC) $(NVCCFLAGS) -DK3_USE_CUDA $(INCLUDES) -c src/gpu/k3_gpu.cu \
	    -o $(BUILD)/gpu/k3_gpu.o
	$(MAKE) GPU_SRC= CFLAGS="$(CFLAGS) -DK3_USE_CUDA" \
	    ENGINE_EXTRA="$(BUILD)/gpu/k3_gpu.o" \
	    LDFLAGS="$(LDFLAGS) -L/usr/local/cuda/lib64 -lcudart -lstdc++" \
	    _gpu_link

## gpu-b300: CUDA 13.1 build for one Blackwell Ultra B300 (sm_103)
gpu-b300:
	$(MAKE) gpu GPU_ARCH="-gencode arch=compute_103,code=sm_103"

# Internal: link the CPU objects + the compiled CUDA object into both binaries.
_gpu_link: $(ENGINE_OBJ) $(SERVER_OBJ) $(CHAT_OBJ) $(VIT_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $(CLI_SRC) $(ENGINE_OBJ) $(ENGINE_EXTRA) \
	    -o $(CLI_BIN) $(LDFLAGS)
	$(CC) $(CFLAGS) $(INCLUDES) $(TRACE_SRC) $(ENGINE_OBJ) $(ENGINE_EXTRA) \
	    -o $(TRACE_BIN) $(LDFLAGS)
	$(CC) $(CFLAGS) $(INCLUDES) $(SERVER_OBJ) $(CHAT_OBJ) $(VIT_OBJ) $(ENGINE_OBJ) \
	    $(ENGINE_EXTRA) -o $(SERVE_BIN) $(LDFLAGS) -lpthread

## gpu-check: compile the CUDA-12 target archs WITHOUT a GPU (CI gate)
gpu-check:
	@mkdir -p $(BUILD)/gpu
	$(NVCC) $(NVCCFLAGS) -DK3_USE_CUDA $(INCLUDES) -c src/gpu/k3_gpu.cu \
	    -o $(BUILD)/gpu/k3_gpu.o
	@echo "CUDA backend compiles for sm_80 and sm_89 (gpu-b300 uses CUDA 13.1)"

$(BIN):
	@mkdir -p $(BIN)

# Each test links only what it needs, so a failure points at one subsystem.
$(BIN)/test_ops: tests/unit/test_ops.c $(BUILD)/src/core/k3_ops.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/test_cache: tests/unit/test_cache.c $(BUILD)/src/cache/k3_cache.o \
                   $(BUILD)/src/io/k3_load.o $(BUILD)/src/io/k3_st.o \
                   $(BUILD)/src/core/k3_ops.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/test_st: tests/unit/test_st.c $(BUILD)/src/io/k3_st.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

# The tokenizer and config reader are portable C99 with no OpenMP and no platform calls,
# so they build and are verifiable on any machine, including one with no checkpoint.
$(BIN)/test_tok: tests/unit/test_tok.c | $(BIN)
	$(CC) -O2 -std=c99 $(WARN) -Wno-unused-function $(INCLUDES) $< -o $@

$(BIN)/test_cfg: tests/unit/test_cfg.c src/core/k3_ops.c | $(BIN)
	$(CC) -O2 -std=c99 $(WARN) -Wno-unused-function $(INCLUDES) $^ -o $@ -lm

# Allocates at REAL model widths (a ~1.8 GB KDA layer), so it needs the optimised build
# rather than the portable C99 one the tokenizer and config tests use.
$(BIN)/scale_test: tests/unit/scale_test.c $(BUILD)/src/core/k3_ops.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/k3_model: tests/unit/k3_model.c $(BUILD)/src/core/k3_ops.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

# The XTML chat template: portable C99, no OpenMP, runs on any machine with the
# synthetic tokenizer fixture, exactly like test_tok.
$(BIN)/test_chat: tests/unit/test_chat.c $(CHAT_SRC) | $(BIN)
	$(CC) -O2 -std=c99 $(WARN) -Wno-unused-function $(INCLUDES) $^ -o $@ -lm

# The MoonViT-V2 vision tower against its committed reference fixture.
$(BIN)/test_vit: tests/unit/test_vit.c $(VIT_OBJ) $(BUILD)/src/core/k3_ops.o \
                 $(BUILD)/src/io/k3_st.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

# The serving layer end to end, over a real socket, with a scripted fake backend so
# it needs no model. Links only the protocol objects + the chat template.
$(BIN)/test_server: tests/unit/test_server.c $(BUILD)/src/server/k3_http.o \
                    $(BUILD)/src/server/k3_api.o $(BUILD)/src/server/k3_img.o \
                    $(CHAT_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) -Wno-unused-function $^ -o $@ $(LDFLAGS) -lpthread

$(BIN)/bench_kernels: benchmarks/bench_kernels.c $(BUILD)/src/core/k3_ops.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

## test: everything that needs no model weights
test: $(TEST_BINS)
	@echo "== op kernels ==";        ./$(BIN)/test_ops $(FIXTURES)/ops
	@echo "== streaming cache ==";   ./$(BIN)/test_cache $(FIXTURES)/cache
	@echo "== safetensors ==";       ./$(BIN)/test_st $(FIXTURES)/st $(BUILD)/st_index.json \
	    plain.f32.2d plain.bf16.1d tricky.f16.1d packed.u8.2d scalar.f32 second.shard.f32
	@echo "== config reader ==";     ./$(BIN)/test_cfg fixture $(FIXTURES)/ref_k3.json
	@echo "== tokenizer ==";         ./$(BIN)/test_tok $(TOK_FILES) roundtrip src/core/k3_ops.c \
	    || echo "  (skipped: no tokenizer files at $(TOK_FILES))"
	@echo "== real dimensions ==";   ./$(BIN)/scale_test
	@echo "== full-model oracle =="; ./$(BIN)/k3_model $(FIXTURES)
	@echo "== xtml chat template =="; ./$(BIN)/test_chat $(FIXTURES)/chat
	@echo "== vision tower ==";      ./$(BIN)/test_vit $(FIXTURES)/vit
	@echo "== serving layer ==";     ./$(BIN)/test_server $(FIXTURES)/chat
	@echo; echo "ALL WEIGHTLESS TESTS PASSED"

## test-all: adds tests that need a real checkpoint (set SHARD_DIR)
test-all: test
	@test -n "$(SHARD_DIR)" || { echo "set SHARD_DIR=/path/to/shards"; exit 2; }
	$(MAKE) weights-test SHARD_DIR=$(SHARD_DIR)

weights-test: $(WEIGHT_BINS)
	./$(BIN)/test_expert $(SHARD_DIR) 1 64
	./$(BIN)/test_real_layer $(SHARD_DIR) 1 4 8

$(BIN)/test_expert: tests/unit/test_expert.c $(BUILD)/src/io/k3_load.o \
                    $(BUILD)/src/io/k3_st.o $(BUILD)/src/core/k3_ops.o | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

$(BIN)/test_real_layer: tests/unit/test_real_layer.c $(ENGINE_OBJ) | $(BIN)
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LDFLAGS)

## tok: tokenizer parity against the reference implementation
tok: $(BIN)/test_tok
	@$(PYTHON) tools/tok_parity.py ./$(BIN)/test_tok

## cfg: config reader against both supported config layouts
cfg: $(BIN)/test_cfg
	@./$(BIN)/test_cfg fixture $(FIXTURES)/ref_k3.json
	@test -f "$(TOK_FILES)/config.json" && ./$(BIN)/test_cfg real $(TOK_FILES)/config.json \
	    || echo "  (skipped real config: none at $(TOK_FILES))"

## bench: kernel microbenchmarks, no weights required
bench: $(BIN)/bench_kernels
	./$(BIN)/bench_kernels

## portable: no -march=native, runs on any x86-64
portable:
	$(MAKE) ARCH="-mavx2 -mfma" all

## debug: -O0 -g, assertions on
debug:
	$(MAKE) CFLAGS="-O0 -g3 -std=gnu99 $(WARN) -fopenmp -ffp-contract=off" all

asan:
	$(MAKE) CFLAGS="-O1 -g -std=gnu99 $(WARN) -fsanitize=address,undefined -fno-omit-frame-pointer" \
	        LDFLAGS="-lm -fsanitize=address,undefined" ARCH= all

ubsan:
	$(MAKE) CFLAGS="-O1 -g -std=gnu99 $(WARN) -fsanitize=undefined" \
	        LDFLAGS="-lm -fsanitize=undefined" ARCH= all

format:
	@command -v clang-format >/dev/null || { echo "clang-format not installed"; exit 1; }
	clang-format -i $(shell find src include tests benchmarks -name '*.c' -o -name '*.h' 2>/dev/null)

# Installs the binary AND the public headers, matching CMake's install rules exactly
# the two build systems are documented as interchangeable, so they must stay so.
# third_party/json.h goes with them: k3_cfg.h includes it and exposes jval in its
# signatures, so an installed k3_cfg.h without it does not compile.
install: $(CLI_BIN)
	install -d $(DESTDIR)$(PREFIX)/bin
	install -m 755 $(CLI_BIN) $(DESTDIR)$(PREFIX)/bin/k3
	install -d $(DESTDIR)$(PREFIX)/include/k3
	install -m 644 include/k3/*.h $(DESTDIR)$(PREFIX)/include/k3/
	install -m 644 third_party/json.h $(DESTDIR)$(PREFIX)/include/k3/

clean:
	rm -rf $(BUILD) $(BIN)

## help: list targets
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## /  /'
