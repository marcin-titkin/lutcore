# Copyright (c) 2026 Marcin Titkin
# SPDX-License-Identifier: AGPL-3.0-or-later

CXX ?= g++
# Portable x86-64-v3 (AVX2 + FMA + BMI1/2 + MOVBE) + F16C; override with ARCH_FLAGS="-march=native" if desired.
ARCH_FLAGS := -march=x86-64-v3 -mf16c
MANDATORY_CXXFLAGS := -std=c++20 $(ARCH_FLAGS) -fopenmp
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic -Werror -Wno-unused-parameter

all: lutcore

lutcore: src/main.cpp src/cli_ui.hpp src/bpe_tokenizer.hpp src/gguf_nemotron.hpp src/kernel_veclut_q2.hpp src/nemotron_runtime.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(MANDATORY_CXXFLAGS) -Isrc src/main.cpp -o lutcore $(LDFLAGS)

test_kernels: tests/test_kernels.cpp src/bpe_tokenizer.hpp src/gguf_nemotron.hpp src/kernel_veclut_q2.hpp src/nemotron_runtime.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(MANDATORY_CXXFLAGS) -Isrc tests/test_kernels.cpp -o test_kernels $(LDFLAGS)

test_kernels_asan: tests/test_kernels.cpp src/bpe_tokenizer.hpp src/gguf_nemotron.hpp src/kernel_veclut_q2.hpp src/nemotron_runtime.hpp
	$(CXX) $(CPPFLAGS) -O1 -g -fno-omit-frame-pointer $(MANDATORY_CXXFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Wpedantic -Werror -Wno-unused-parameter -Isrc tests/test_kernels.cpp -o test_kernels_asan $(LDFLAGS)

test: test_kernels
	./test_kernels

test-asan: test_kernels_asan
	./test_kernels_asan

check-isa: lutcore
	@echo "=== ISA CHECK (vpshufb >= 4 / 0 vpextrb) ==="
	@vpshufb_cnt=$$(objdump -d lutcore | grep -c vpshufb || true); \
	vpextrb_cnt=$$(objdump -d lutcore | grep -c vpextrb || true); \
	echo "  vpshufb  count: $$vpshufb_cnt"; \
	echo "  vpextrb  count: $$vpextrb_cnt"; \
	test "$$vpshufb_cnt" -ge 4 || { echo "[FAIL] Expected >= 4 vpshufb instructions"; exit 1; }; \
	test "$$vpextrb_cnt" -eq 0 || { echo "[FAIL] Found forbidden vpextrb instructions"; exit 1; }

clean:
	rm -f lutcore test_kernels test_kernels_asan

.PHONY: all check-isa test test-asan clean
