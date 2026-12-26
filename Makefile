# Copyright (c) 2026 Marcin Titkin
# SPDX-License-Identifier: AGPL-3.0-or-later

CXX ?= g++
# Portable x86-64-v3 (AVX2 + FMA + BMI1/2 + MOVBE) + F16C; override with ARCH_FLAGS="-march=native" if desired.
ARCH_FLAGS ?= -march=x86-64-v3 -mf16c
MANDATORY_CXXFLAGS := -std=c++20 $(ARCH_FLAGS) -fopenmp
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic -Werror -Wno-unused-parameter

HEADERS := $(wildcard src/*.hpp)

all: lutcore

src/web_ui.hpp: src/web_ui.html
	@if grep -qF ')LUTCORE_UI"' src/web_ui.html; then echo "[FAIL] src/web_ui.html contains raw-string delimiter"; exit 1; fi
	@{ \
	  printf '%s\n' \
	    '// Copyright (c) 2026 Marcin Titkin' \
	    '// SPDX-License-Identifier: AGPL-3.0-or-later' \
	    '// AUTO-GENERATED from src/web_ui.html — edit src/web_ui.html and run `make`.' \
	    '#pragma once' \
	    '' \
	    'namespace nem {' \
	    '' \
	    'inline constexpr const char *LUTCORE_WEB_UI_HTML = R"LUTCORE_UI('; \
	  cat src/web_ui.html; \
	  printf '%s\n' ')LUTCORE_UI";' '' '} // namespace nem'; \
	} > src/web_ui.hpp.tmp && mv src/web_ui.hpp.tmp src/web_ui.hpp

lutcore: src/main.cpp src/web_ui.hpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(MANDATORY_CXXFLAGS) -Isrc src/main.cpp -o lutcore $(LDFLAGS)

test_kernels: tests/test_kernels.cpp src/web_ui.hpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(MANDATORY_CXXFLAGS) -Isrc tests/test_kernels.cpp -o test_kernels $(LDFLAGS)

test_kernels_asan: tests/test_kernels.cpp src/web_ui.hpp $(HEADERS)
	$(CXX) $(CPPFLAGS) -O1 -g -fno-omit-frame-pointer $(MANDATORY_CXXFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Wpedantic -Werror -Wno-unused-parameter -Isrc tests/test_kernels.cpp -o test_kernels_asan $(LDFLAGS)

test: test_kernels
	./test_kernels

test-asan: test_kernels_asan
	./test_kernels_asan

test-js:
	node tests/test_web_ui.mjs

check-isa: lutcore
	@echo "=== ISA CHECK (hot inference loops: vpshufb >= 4 / 0 vpextrb) ==="
	@hot_disasm=$$(objdump -dC lutcore | awk '/^[0-9a-f]+ <.*(step_token|step_prefill_batch|gemv_veclut_).*>:$$/{on=1; next} /^[0-9a-f]+ </{on=0} on'); \
	vpshufb_cnt=$$(printf '%s\n' "$$hot_disasm" | grep -c vpshufb || true); \
	vpextrb_cnt=$$(printf '%s\n' "$$hot_disasm" | grep -c vpextrb || true); \
	echo "  vpshufb  count: $$vpshufb_cnt"; \
	echo "  vpextrb  count: $$vpextrb_cnt"; \
	test "$$vpshufb_cnt" -ge 4 || { echo "[FAIL] Expected >= 4 vpshufb instructions in hot loops"; exit 1; }; \
	test "$$vpextrb_cnt" -eq 0 || { echo "[FAIL] Found forbidden vpextrb instructions in hot loops"; exit 1; }

clean:
	rm -f lutcore test_kernels test_kernels_asan

.PHONY: all check-isa test test-asan test-js clean
